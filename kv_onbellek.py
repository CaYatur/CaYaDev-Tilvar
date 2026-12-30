# -*- coding: utf-8 -*-
"""
KV önbellekli üretim: her yeni tokenda tüm sohbeti baştan hesaplamak yerine önceki katman anahtar/değerlerini saklar.
Sonuç tam hesapla aynıdır (kv_onbellek.py --dogrula ile denenir); uzun cevaplarda birkaç kat hızlıdır.
model.py'ye dokunmaz (eğitim kodu aynen kalır); aynı ağırlıkları kullanır.

    kv = KVOnbellek(model)
    logits = kv.ileri([ilk tokenlar])      # (1, vocab) son konum
    logits = kv.ileri([yeni_token])        # her adımda yalnız yeni token
Pencere (block_size) dolarsa model.generate gibi son block_size tokenla baştan hesaplar.
Desteklenmeyen yapılandırmada (canon, kısa konv. katmanları) kendiliğinden tam hesaba düşer.
"""
import torch
import torch.nn.functional as F

from model import apply_rope


class KVOnbellek:
    def __init__(self, model):
        self.m = model
        c = model.cfg
        self.destek = not c.canon and not c.attn_layers and c.mtp_weight >= 0
        self.bs = c.block_size
        self.sifirla()

    def sifirla(self):
        self.k = [None] * len(self.m.blocks)
        self.v = [None] * len(self.m.blocks)
        self.gecmis = []          # tüm tokenlar (pencere taşarsa yeniden hesap için)
        self.n = 0                # önbellekteki konum sayısı

    @torch.no_grad()
    def ileri(self, yeni):
        """yeni: token listesi. Döner: son konumun logit'i (1, vocab), float32."""
        yeni = list(yeni)
        self.gecmis += yeni
        dev = self.m.tok_emb.weight.device
        if not self.destek or len(self.gecmis) > self.bs:
            # model.generate ile aynı: son block_size token, konumlar 0'dan
            x = torch.tensor([self.gecmis[-self.bs:]], device=dev)
            self.k = [None] * len(self.m.blocks)
            self.n = 0
            if not self.destek:
                return self.m(x)[0][:, -1, :].float()
            self.gecmis = self.gecmis[-self.bs:]
            return self._ileri(x, yeni_mi=False)
        return self._ileri(torch.tensor([yeni], device=dev), yeni_mi=True)

    def _ileri(self, idx, yeni_mi):
        m, c = self.m, self.m.cfg
        B, T = idx.shape
        p0 = self.n if yeni_mi else 0
        cos, sin = m.rope_cos[p0:p0 + T], m.rope_sin[p0:p0 + T]
        x = m.tok_emb(idx)
        ve_all = m.value_emb(idx) if c.value_embed else None
        L = len(m.blocks)
        skips = []
        for i, blk in enumerate(m.blocks):
            if c.unet_skip and i >= L - L // 2 and skips:
                x = x + m.skip_w[L - 1 - i] * skips.pop()
            ve, lam = None, None
            if ve_all is not None and i in m.ve_layers:
                ve, lam = ve_all, m.ve_lambda[m.ve_layers.index(i)]
            h = blk.norm1(x)
            x = x + self._dikkat(blk.attn, i, h, cos, sin, ve, lam, p0)
            x = x + blk.mlp(blk.norm2(x))
            if c.unet_skip and i < L // 2:
                skips.append(x)
        self.n = p0 + T
        return m._logits(m.norm_f(x[:, [-1], :]))[:, -1, :].float()

    def _dikkat(self, a, i, x, cos, sin, ve, lam, p0):
        B, T, C = x.shape
        q, k, v = a.qkv(x).split([C, a.kv_dim, a.kv_dim], dim=2)
        q = q.view(B, T, a.n_head, a.head_dim).transpose(1, 2)
        k = k.view(B, T, a.n_kv_head, a.head_dim).transpose(1, 2)
        if ve is not None:
            v = v + lam * ve
        v = v.view(B, T, a.n_kv_head, a.head_dim).transpose(1, 2)
        if a.qk_norm:
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if p0 and self.k[i] is not None:
            k, v = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
        self.k[i], self.v[i] = k, v
        if a.n_kv_head != a.n_head:
            rep = a.n_head // a.n_kv_head
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        if T == 1:
            y = F.scaled_dot_product_attention(q, k, v)                 # tek sorgu: tüm geçmişi görür
        elif p0 == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:                                                           # önbellek + birden çok yeni token
            S = k.size(2)
            maske = torch.arange(S, device=x.device)[None, :] <= (p0 + torch.arange(T, device=x.device))[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=maske[None, None])
        return a.proj(y.transpose(1, 2).contiguous().view(B, T, C))


def dogrula(ckpt, device="cpu", n=60):
    """Tam hesap ile önbellekli hesabın logit farkını ve açgözlü metin eşliğini ölçer."""
    import time

    from tokenizers import Tokenizer

    from ara_olc import yukle
    m = yukle(ckpt, device)
    tok = Tokenizer.from_file("tokenizer/tilvar_48k.json")
    for istem in ["Türkiye'nin başkenti", "Merhaba, bugün", "<|user|>Kediler hakkında kısa bilgi ver.<|end|>\n<|assistant|>"]:
        ids = tok.encode(istem).ids
        t0 = time.time()
        a = list(ids)
        for _ in range(n):
            a.append(int(m(torch.tensor([a[-m.cfg.block_size:]], device=device))[0][0, -1].argmax()))
        t1 = time.time()
        kv, b, fark = KVOnbellek(m), list(ids), 0.0
        lo = kv.ileri(ids)
        for _ in range(n):
            ref = m(torch.tensor([b[-m.cfg.block_size:]], device=device))[0][0, -1].float()
            fark = max(fark, float((ref - lo[0]).abs().max()))
            b.append(int(lo.argmax()))
            lo = kv.ileri([b[-1]])
        t2 = time.time()
        kv2, c2 = KVOnbellek(m), list(ids)
        lo = kv2.ileri(ids)
        for _ in range(n):
            c2.append(int(lo.argmax()))
            lo = kv2.ileri([c2[-1]])
        t3 = time.time()
        print(f"aynı metin: {a == b == c2} | en büyük logit farkı {fark:.2e} | tam {t1 - t0:.1f} sn, önbellekli {t3 - t2:.1f} sn")


if __name__ == "__main__":
    import os
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    if "--cpu" in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    dogrula(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "checkpoints/base_final/pre_decay.pt")
