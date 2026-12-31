# -*- coding: utf-8 -*-
"""
CaYaDev Dil Modeli - sıfırdan yazılmış GPT tarzı decoder.

Bileşenler:
- RoPE (döner konum kodlaması)
- RMSNorm (pre-norm)
- SwiGLU ileri besleme katmanı
- Ağırlık bağlama (embedding = çıkış katmanı)
- PyTorch scaled_dot_product_attention (Flash/mem-efficient çekirdekler)
- İsteğe bağlı gradient checkpointing (büyük modelleri 8 GB'a sığdırmak için)
"""
import importlib
import math
import threading
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


_CKPT_KILIDI = threading.RLock()


def ckpt_yukle(yol, **kwargs):
    """Checkpoint'i güvenli modda yükler. Eğitim kayıtları için yalnız NumPy RNG verilerine izin verir."""
    izinli = []
    baglam = getattr(torch.serialization, "safe_globals", None)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and baglam is not None:
        multi = importlib.import_module("numpy._core.multiarray" if hasattr(np, "_core") else "numpy.core.multiarray")
        izinli = [
            (multi._reconstruct, "numpy.core.multiarray._reconstruct"),
            (multi._reconstruct, "numpy._core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
    with _CKPT_KILIDI:
        with baglam(izinli) if izinli else nullcontext():
            return torch.load(yol, weights_only=True, **kwargs)


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    block_size: int = 1024      # bağlam uzunluğu
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 0          # GQA: K/V kafa sayısı (0 = n_head, yani klasik MHA)
    n_embd: int = 384           # genişlik; derinlik = n_layer (ablation için bağımsız)
    ffn_mult: float = 8 / 3     # SwiGLU gizli boyut çarpanı
    dropout: float = 0.0
    rope_theta: float = 10000.0
    grad_checkpoint: bool = False
    # --- verimlilik / mimari deney bayrakları ---
    qk_norm: bool = False        # Q ve K'ye kafa başına RMSNorm (kararlılık, daha yüksek LR)
    mlp_type: str = "swiglu"     # "swiglu" veya "relu2" (ReLU², parametre eşit: gizli = 4d)
    logit_softcap: float = 0.0   # >0 ise çıkış logit'leri cap*tanh(x/cap) ile sınırlanır
    value_embed: bool = False    # V'ye ek token gömmesi (ilk ve son katmanlarda)
    unet_skip: bool = False      # U-net tarzı atlama: ilk yarı çıktıları ikinci yarıya eklenir
    mtp_weight: float = 0.0      # >0 ise yardımcı başlık t+2 tokenını tahmin eder (multi-token)
    chunked_ce: int = 0          # >0 ise lm_head+CE bu kadar tokenlık parçalarla (fp32 logit yok)
    # --- Faz 2 akıl yürütme proxy bayrakları (varsayılanlar eski davranış) ---
    canon: bool = False          # Canon-AC: dikkat ve MLP öncesi k=4 nedensel derinlemesine konv. + artık
    attn_layers: str = ""        # boş = tüm katmanlar dikkat; "2,5" = yalnız bu katmanlar dikkat, diğerleri
                                 # LFM2 tarzı kapılı kısa konvolüsyon (hibrit)
    conv_kernel: int = 3         # hibrit kısa konv. çekirdek boyu


class ChunkedLinearCE(torch.autograd.Function):
    """lm_head + cross-entropy'yi parça parça hesaplar; tam fp32 logit tensörü hiç oluşmaz.

    İleri geçişte her parça için kayıp VE gradyanlar (dh, dW) hesaplanır, geri
    geçişte yalnızca ölçeklenir. Bellek: tek parçanın logit'leri (chunk x V).
    Soft-cap parçanın içinde uygulanır.
    """

    @staticmethod
    def forward(ctx, h, W, targets, chunk, softcap):
        N = h.size(0)
        valid = targets != -1
        n_valid = valid.sum().clamp(min=1)
        Wb = W.to(torch.bfloat16)
        dh = torch.empty_like(h)
        dW = torch.zeros_like(W, dtype=torch.float32)
        loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, N, chunk):
            hc = h[i:i + chunk].to(torch.bfloat16)
            tc = targets[i:i + chunk]
            vc = valid[i:i + chunk]
            z = (hc @ Wb.t()).float()
            if softcap > 0:
                th = torch.tanh(z / softcap)
                z = softcap * th
            lse = torch.logsumexp(z, dim=-1)
            tsafe = tc.clamp(min=0)
            loss_sum += ((lse - z.gather(1, tsafe[:, None]).squeeze(1)) * vc).sum()
            g = torch.softmax(z, dim=-1)
            g[torch.arange(g.size(0), device=g.device), tsafe] -= 1.0
            g *= vc[:, None].float()
            if softcap > 0:
                g *= (1.0 - th * th)
            gb = g.to(torch.bfloat16)
            dh[i:i + chunk] = (gb @ Wb).to(h.dtype)
            dW += (gb.t() @ hc).float()
        ctx.save_for_backward(dh, dW, n_valid)
        ctx.w_dtype = W.dtype
        return loss_sum / n_valid

    @staticmethod
    def backward(ctx, grad_out):
        dh, dW, n_valid = ctx.saved_tensors
        scale = grad_out / n_valid
        return dh * scale.to(dh.dtype), (dW * scale).to(ctx.w_dtype), None, None, None


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Kararlılık için float32'de hesapla, sonra eski tipe dön
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def rope_cache(seq_len, head_dim, theta, device):
    """RoPE için cos/sin tablolarını üretir: (T, head_dim/2)."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D). Çift/tek boyutları çift olarak döndürür.
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head or cfg.n_head
        assert self.n_head % self.n_kv_head == 0, "n_head, n_kv_head'in katı olmalı"
        self.head_dim = cfg.n_embd // cfg.n_head
        self.kv_dim = self.n_kv_head * self.head_dim
        # Q tam boyutta, K ve V GQA ile daha küçük (KV önbelleği ve parametre tasarrufu)
        self.qkv = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cos, sin, ve=None, ve_lambda=None, attn_mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([C, self.kv_dim, self.kv_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if ve is not None:
            # Değer gömmesi: tokenın kendi gömmesi doğrudan V'ye karıştırılır
            v = v + ve_lambda * ve
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.n_kv_head != self.n_head:
            # Her K/V kafasını kendisine bağlı Q kafalarına çoğalt
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if attn_mask is not None:
            # Belge içi maskeleme: (B, 1, T, T) bool, nedensellik maskeye dahil
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class CausalDWConv(nn.Module):
    """Nedensel derinlemesine 1B konvolüsyon (B, T, C) -> (B, T, C)."""

    def __init__(self, dim, k):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(dim, dim, k, groups=dim, bias=False)

    def forward(self, x):
        y = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return self.conv(y).transpose(1, 2)


class GatedShortConv(nn.Module):
    """LFM2 tarzı kapılı kısa konvolüsyon: (B*x) -> nedensel konv -> C kapısı -> çıkış izdüşümü."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.n_embd
        self.in_proj = nn.Linear(d, 3 * d, bias=False)
        self.dw = CausalDWConv(d, cfg.conv_kernel)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos=None, sin=None, ve=None, ve_lambda=None, attn_mask=None):
        b, c, h = self.in_proj(x).chunk(3, dim=-1)
        return self.proj(c * self.dw(b * h))


class ReLU2(nn.Module):
    """ReLU² ileri besleme: w2(relu(w1 x)^2). Gizli boyut 4d -> SwiGLU ile aynı parametre."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.w_up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.w_down(F.relu(self.w_up(x)).square())


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(cfg.ffn_mult * cfg.n_embd)
        hidden = 64 * ((hidden + 63) // 64)  # GPU dostu: 64'ün katı
        self.w_gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, use_attn=True):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = Attention(cfg) if use_attn else GatedShortConv(cfg)
        self.canon = cfg.canon
        if cfg.canon:
            self.canon_a = CausalDWConv(cfg.n_embd, 4)
            self.canon_c = CausalDWConv(cfg.n_embd, 4)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = ReLU2(cfg) if cfg.mlp_type == "relu2" else SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, ve=None, ve_lambda=None, attn_mask=None):
        h = self.norm1(x)
        if self.canon:
            h = h + self.canon_a(h)
        x = x + self.drop(self.attn(h, cos, sin, ve, ve_lambda, attn_mask))
        h = self.norm2(x)
        if self.canon:
            h = h + self.canon_c(h)
        x = x + self.drop(self.mlp(h))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        attn_set = ({int(i) for i in cfg.attn_layers.split(",") if i.strip()}
                    if cfg.attn_layers else set(range(cfg.n_layer)))
        self.blocks = nn.ModuleList([Block(cfg, i in attn_set) for i in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # ağırlık bağlama

        n_kv = cfg.n_kv_head or cfg.n_head
        kv_dim = n_kv * (cfg.n_embd // cfg.n_head)
        if cfg.value_embed:
            # Tek değer gömme tablosu; ilk 2 ve son 2 katmanda V'ye eklenir
            self.value_emb = nn.Embedding(cfg.vocab_size, kv_dim)
            L = cfg.n_layer
            self.ve_layers = sorted({0, 1, L - 2, L - 1} & set(range(L)))
            self.ve_lambda = nn.Parameter(torch.full((len(self.ve_layers),), 0.5))
        if cfg.unet_skip:
            self.skip_w = nn.Parameter(torch.ones(cfg.n_layer // 2))
        if cfg.mtp_weight > 0:
            # t+2 tahmini için hafif başlık; çıkış katmanı paylaşılır
            self.mtp_norm = RMSNorm(cfg.n_embd)
            self.mtp_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        cos, sin = rope_cache(cfg.block_size, cfg.n_embd // cfg.n_head, cfg.rope_theta, "cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Artık bağlantı çıkış katmanları derinliğe göre küçültülür (GPT-2 tarzı)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(self, idx, targets=None, doc_ids=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"dizi {T} > block_size {self.cfg.block_size}"
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        ve_all = self.value_emb(idx) if self.cfg.value_embed else None
        attn_mask = None
        if doc_ids is not None:
            # Belge içi dikkat: yalnız aynı belgedeki önceki tokenlar görülür
            causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
            attn_mask = ((doc_ids[:, :, None] == doc_ids[:, None, :]) & causal)[:, None]
        L = len(self.blocks)
        skips = []
        for i, blk in enumerate(self.blocks):
            if self.cfg.unet_skip and i >= L - L // 2 and skips:
                # İkinci yarı: simetrik ilk-yarı katmanının çıktısını ekle
                x = x + self.skip_w[L - 1 - i] * skips.pop()
            ve, lam = None, None
            if ve_all is not None and i in self.ve_layers:
                ve, lam = ve_all, self.ve_lambda[self.ve_layers.index(i)]
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, cos, sin, ve, lam, attn_mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, ve, lam, attn_mask)
            if self.cfg.unet_skip and i < L // 2:
                skips.append(x)
        h = x
        x = self.norm_f(x)
        if targets is None:
            return self._logits(x[:, [-1], :]), None  # üretimde sadece son konum
        if self.cfg.chunked_ce > 0:
            logits = None
            loss = self._chunked_loss(x, targets)
        else:
            logits = self._logits(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1)
        if self.cfg.mtp_weight > 0 and self.training:
            # Konum t'den targets[t+1] (= x[t+2]) tahmini; sadece eğitimde
            hm = self.norm_f(self.mtp_norm(h[:, :-1] + self.mtp_proj(h[:, :-1])))
            t2 = targets[:, 1:]
            if self.cfg.chunked_ce > 0:
                aux = self._chunked_loss(hm, t2)
            else:
                lm = self._logits(hm)
                aux = F.cross_entropy(lm.float().reshape(-1, lm.size(-1)), t2.reshape(-1), ignore_index=-1)
            loss = loss + self.cfg.mtp_weight * aux
        return logits, loss

    def _chunked_loss(self, x, targets):
        d = x.size(-1)
        return ChunkedLinearCE.apply(x.reshape(-1, d), self.lm_head.weight, targets.reshape(-1),
                                     self.cfg.chunked_ce, float(self.cfg.logit_softcap))

    def _logits(self, x):
        logits = self.lm_head(x)
        c = self.cfg.logit_softcap
        if c > 0:
            logits = c * torch.tanh(logits.float() / c)
        return logits

    def configure_optimizer(self, weight_decay, lr, betas, device_type, name="adamw", muon_lr=0.02):
        """name='adamw' veya 'muon'. Muon: blok içi 2B matrisler; geri kalanı AdamW."""
        if name == "muon":
            from optim_muon import Combined, Muon
            muon_params = [p for n, p in self.named_parameters() if p.dim() == 2 and n.startswith("blocks.")]
            muon_ids = {id(p) for p in muon_params}
            rest = [p for p in self.parameters() if id(p) not in muon_ids]
            rest_decay = [p for p in rest if p.dim() >= 2]
            rest_nodecay = [p for p in rest if p.dim() < 2]
            adam = torch.optim.AdamW(
                [{"params": rest_decay, "weight_decay": weight_decay, "lr_mult": 1.0},
                 {"params": rest_nodecay, "weight_decay": 0.0, "lr_mult": 1.0}],
                lr=lr, betas=betas, fused=(device_type == "cuda"))
            muon = Muon([{"params": muon_params, "lr_mult": muon_lr / lr}], lr=muon_lr)
            return Combined([muon, adam])
        return self._adamw(weight_decay, lr, betas, device_type)

    def _adamw(self, weight_decay, lr, betas, device_type):
        # 2B+ tensörlere weight decay; norm ağırlıklarına uygulanmaz
        decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay, "lr_mult": 1.0},
                  {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=(device_type == "cuda"))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, top_p=0.95,
                 repetition_penalty=1.1, stop_ids=None):
        """Basit örnekleme (KV önbelleksiz - küçük modeller için yeterince hızlı)."""
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                prev = torch.unique(ctx[0])
                sel = logits[0, prev]
                logits[0, prev] = torch.where(sel > 0, sel / repetition_penalty,
                                              sel * repetition_penalty)
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                if top_p and top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = sp.cumsum(-1)
                    sp[(cum - sp) > top_p] = 0
                    probs = torch.zeros_like(probs).scatter_(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
            if stop_ids and nxt.item() in stop_ids:
                break
        return idx
