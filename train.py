# -*- coding: utf-8 -*-
"""
CaYaDev Dil Modeli - ön-eğitim (pretraining) betiği.

Özellikler: bf16 autocast, gradient accumulation, token tabanlı warmup + cosine LR,
checkpoint kaydetme / kaldığı yerden devam, val loss, periyodik metin örneği,
tokens/sn ve VRAM ölçümü, sequence packing, torch.compile, Muon, dizi uzunluğu ve
batch ısınması, FP8 (torchao), sabit val setinde bits-per-byte ve "hedef kaliteye
ulaşma süresi" ölçümü, GPU sıcaklık koruması.

Kullanım:
    python train.py --config configs/tiny.json
    python train.py --config configs/tiny.json --max_iters 300 --out_dir checkpoints/smoke
    python train.py --config configs/tiny.json --resume      # kaldığı yerden devam
Herhangi bir ayar komut satırından ezilebilir: --micro_batch 8 --lr 3e-4 ...
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig, ckpt_yukle

ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = dict(
    # model
    vocab_size=32768, block_size=1024, n_layer=6, n_head=6, n_kv_head=0, n_embd=384,
    ffn_mult=8 / 3, dropout=0.0, grad_checkpoint=False,
    # eğitim
    micro_batch=16, grad_accum=4, max_iters=10000, warmup_iters=500,
    lr=1e-3, min_lr=1e-4, weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
    # değerlendirme / kayıt
    eval_interval=500, eval_iters=50, log_interval=10, sample_interval=1000,
    ckpt_interval=500, out_dir="checkpoints/tiny", data_dir="data",
    # checkpoint ortalaması (LAWA) için: toplam token'ın bu oranından sonra her kayıtta ağırlık kopyası (0 = kapalı)
    snap_from=0.0, snap_keep=8,
    compile=False, seed=1337,
    # optimizer: "adamw" veya "muon" (Muon: blok içi 2B matrisler, geri kalanı AdamW)
    optimizer="adamw", muon_lr=0.02,
    # tokenizer ve veri karışımı (train_tr.bin + train_en.bin varsa mix_tr oranında TR örneklenir)
    tok_path="tokenizer/cayadev_tok.json", mix_tr=0.5,
    # max_tokens > 0 ise max_iters bundan hesaplanır (ablation'larda sabit token bütçesi)
    max_tokens=0, result_file="", bpb_max_tokens=4_000_000,
    # verimlilik deneyleri (model bayrakları model.py GPTConfig'te)
    qk_norm=False, mlp_type="swiglu", logit_softcap=0.0, value_embed=False, unet_skip=False,
    mtp_weight=0.0, chunked_ce=0,
    # LR şekli: "cosine" veya "wsd" (sabit -> son cooldown_frac oranında doğrusal sıfıra)
    lr_schedule="cosine", cooldown_frac=0.4,
    # dizi uzunluğu ısınması: ilk seq_warmup_frac oranında token için kısa bağlam (256->512->...)
    seq_warmup_frac=0.0, seq_warmup_min=256,
    # batch ısınması: ilk batch_warmup_frac oranında grad_accum 1'den tam değere çıkar
    batch_warmup_frac=0.0,
    # FP8 matmul (torchao, Blackwell/Ada); başarısız olursa bf16'ya düşer
    fp8=False,
    # --- Faz 2 (varsayılanlar eski davranışı korur) ---
    canon=False, attn_layers="", conv_kernel=3,
    # belge içi dikkat maskesi (EOS=eot_id sınırları); kapalıyken klasik nedensel dikkat
    doc_mask=False, eot_id=0,
    # prob dosyası (data/probes.py çıktısı .bin) ve örnek başına seçilme olasılığı
    probe_bin="", probe_frac=0.0,
    # grup karışımı: {"tr": 0.38, "code": 0.1, ...} JSON dosyası; train_<grup>.bin dosyalarından örnekler
    mix_json="",
    # soğutma karışımı: tokens_seen >= max_tokens*(1-cooldown_frac) olunca mix_json yerine bu dosyadaki grup ağırlıkları
    # kullanılır (ör. %2 araç izi). Boşken davranış eskisiyle birebir aynıdır. Karar tokens_seen'e bağlıdır; bu yüzden
    # PAUSE/--resume ile deterministik ve eşiği aşmış bir devamda doğrudan soğutma karışımıyla başlar.
    cooldown_mix_json="",
    # WSD'de soğuma başlamadan önceki checkpoint'i ayrıca sakla (pre_decay.pt)
    keep_pre_decay=True,
    # sabit val alt kümesiyle periyodik bpb (zaman-kaliteye metriği). 0 = kapalı
    bpb_eval_every_tokens=0, bpb_eval_tokens=500_000, val_data_dir="",
    # GPU sıcaklık koruması (nvidia-smi ile). 0 = kapalı
    temp_check_interval=50, temp_limit=85, temp_resume=75,
)

SAMPLE_PROMPTS = ["Türkiye'nin başkenti", "Yapay zekâ", "The history of science", "In mathematics,"]


def gpu_temp():
    """nvidia-smi ile GPU sıcaklığını (°C) okur; okunamazsa None döner."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        return int(float(out.stdout.strip().splitlines()[0]))
    except Exception:
        return None


def thermal_guard(limit, resume_at, log, pause_check=None):
    """Sıcaklık limit üstündeyse GPU soğuyana kadar eğitimi bekletir."""
    t = gpu_temp()
    if t is None or t < limit:
        return t
    print(f"!! GPU {t}°C >= {limit}°C - soğuması bekleniyor (hedef {resume_at}°C)", flush=True)
    log.write(json.dumps({"thermal_pause": t, "time": time.time()}) + "\n")
    while True:
        for _ in range(15):
            if pause_check is not None and pause_check():
                return None   # PAUSE bayrağı: çağıran checkpoint kaydedip çıkar
            time.sleep(1)
        t = gpu_temp()
        if t is None or t <= resume_at:
            print(f"   GPU {t}°C - eğitime devam", flush=True)
            return t


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--resume", action="store_true")
    args, rest = ap.parse_known_args()
    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if not k.startswith("_")})
    # --anahtar deger biçimindeki ezmeler
    i = 0
    while i < len(rest):
        key = rest[i].lstrip("-").replace("-", "_")
        if "=" in key:
            key, val = key.split("=", 1)
            i += 1
        else:
            val = rest[i + 1]
            i += 2
        if key not in cfg:
            sys.exit(f"Bilinmeyen ayar: {key}")
        typ = type(cfg[key])
        cfg[key] = (val.lower() in ("1", "true", "yes")) if typ is bool else typ(val)
    return cfg, args.resume


def gerekli_dosya(yol):
    if not os.path.isfile(yol):
        sys.exit(f"Gerekli dosya bulunamadı: {yol}\n"
                 "Eğitim verileri ve temel checkpoint'ler bu depoya dahil değildir. "
                 "Kendi dosyalarınızı hazırlamak için README.md içindeki 'Training from scratch' bölümüne bakın.")


def main():
    cfg, resume = parse_args()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    out_dir = os.path.join(ROOT, cfg["out_dir"])
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(ROOT, cfg["data_dir"])
    val_dir = os.path.join(ROOT, cfg["val_data_dir"] or cfg["data_dir"])

    def mm(d, name):
        yol = os.path.join(d, name)
        gerekli_dosya(yol)
        return np.memmap(yol, dtype=np.uint16, mode="r")

    # Dil bazlı dosyalar varsa TR/EN karışım oranı eğitim sırasında ayarlanır
    lang_split = os.path.exists(os.path.join(data_dir, "train_tr.bin"))
    group_mix = None
    if cfg["mix_json"]:
        # Grup karışımı: ağırlıklar normalize edilir, yalnız var olan dosyalar kullanılır
        mix_yolu = os.path.join(ROOT, cfg["mix_json"])
        gerekli_dosya(mix_yolu)
        wts = json.load(open(mix_yolu, encoding="utf-8"))
        wts = {g: w for g, w in wts.items() if not g.startswith("_")
               and os.path.exists(os.path.join(data_dir, f"train_{g}.bin")) and w > 0}
        if not wts:
            sys.exit(f"{data_dir}: {mix_yolu} ile eşleşen train_<grup>.bin eğitim verisi bulunamadı. "
                     "README.md içindeki 'Training from scratch' bölümüne bakın.")
        tot_w = sum(wts.values())
        group_mix = ([mm(data_dir, f"train_{g}.bin") for g in wts], np.array([w / tot_w for w in wts.values()]))
        lang_split = False
        train_data = group_mix[0][0]
        n_train = sum(len(d) for d in group_mix[0])
        print("Grup karışımı: " + ", ".join(f"{g} {w/tot_w:.3f}" for g, w in wts.items()), flush=True)
    elif lang_split:
        train_parts = {"tr": mm(data_dir, "train_tr.bin"), "en": mm(data_dir, "train_en.bin")}
        n_train = len(train_parts["tr"]) + len(train_parts["en"])
    else:
        train_data = mm(data_dir, "train.bin")
        n_train = len(train_data)
    cooldown_mix = None
    cd_info = None
    if cfg["cooldown_mix_json"]:
        if group_mix is None:
            sys.exit("cooldown_mix_json için mix_json da verilmeli")

        def load_w(path, strict):
            gerekli_dosya(os.path.join(ROOT, path))
            w = json.load(open(os.path.join(ROOT, path), encoding="utf-8"))
            w = {g: x for g, x in w.items() if not g.startswith("_") and x > 0}
            eksik = [g for g in w if not os.path.exists(os.path.join(data_dir, f"train_{g}.bin"))]
            if strict and eksik:
                sys.exit(f"{path}: eksik veri dosyası: {eksik}")
            return {g: x for g, x in w.items() if g not in eksik}
        pre_w = load_w(cfg["mix_json"], False)
        cd_w = load_w(cfg["cooldown_mix_json"], True)
        tw = sum(cd_w.values())
        cooldown_mix = ([mm(data_dir, f"train_{g}.bin") for g in cd_w], np.array([x / tw for x in cd_w.values()]))
        pw = sum(pre_w.values())
        cd_info = ({g: (len(mm(data_dir, f"train_{g}.bin")), x / pw) for g, x in pre_w.items()},
                   {g: (len(mm(data_dir, f"train_{g}.bin")), x / tw) for g, x in cd_w.items()})
    # grup karışımı seçimi: soğutma eşiğine kadar group_mix, sonra cooldown_mix (eşik her adımın başında tokens_seen'e bakılarak belirlenir)
    active = {"mix": group_mix, "cd": False}
    probe_data = mm(os.path.dirname(os.path.join(ROOT, cfg["probe_bin"])),
                    os.path.basename(cfg["probe_bin"])) if cfg["probe_bin"] and cfg["probe_frac"] > 0 else None
    val_data = mm(val_dir, "val.bin")
    meta_path = os.path.join(val_dir, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    gerekli_dosya(os.path.join(ROOT, cfg["tok_path"]))
    tok = Tokenizer.from_file(os.path.join(ROOT, cfg["tok_path"]))
    if tok.get_vocab_size() > cfg["vocab_size"]:
        sys.exit(f"vocab_size ({cfg['vocab_size']}) tokenizer'dan ({tok.get_vocab_size()}) küçük!")
    T_full, B_full = cfg["block_size"], cfg["micro_batch"]
    tokens_per_step = B_full * T_full * cfg["grad_accum"]
    total_tokens = cfg["max_tokens"] if cfg["max_tokens"] > 0 else cfg["max_iters"] * tokens_per_step
    warmup_tokens = cfg["warmup_iters"] * tokens_per_step
    print(f"Veri: train {n_train/1e6:.1f}M, val {len(val_data)/1e6:.2f}M token | "
          f"tam adım {tokens_per_step:,} token | toplam {total_tokens/1e6:,.0f}M token "
          f"(~{total_tokens/n_train:.2f} epoch)"
          + (f" | TR oranı {cfg['mix_tr']:.2f}" if lang_split else ""), flush=True)

    cd_start = total_tokens * (1 - cfg["cooldown_frac"])
    if cd_info is not None:
        pre_i, cd_i = cd_info
        print(f"Soğutma karışımı {cd_start/1e6:,.0f}M token'dan itibaren; grup epoch tablosu (toplam):", flush=True)
        for g in sorted(set(pre_i) | set(cd_i), key=lambda g: -(pre_i.get(g, (0, 0))[1] + cd_i.get(g, (0, 0))[1])):
            n_g = (pre_i.get(g) or cd_i.get(g))[0]
            ep = (cd_start * pre_i.get(g, (0, 0))[1] + (total_tokens - cd_start) * cd_i.get(g, (0, 0))[1]) / max(n_g, 1)
            print(f"   {g:8s} {n_g/1e6:8.1f}M token | ön {pre_i.get(g, (0, 0))[1]*100:6.2f}% -> soğutma {cd_i.get(g, (0, 0))[1]*100:6.2f}% | {ep:.2f} epoch", flush=True)

    def get_batch(split, B, T):
        if split == "train" and group_mix is not None:
            gm = active["mix"]
            srcs = [gm[0][i] for i in np.random.choice(len(gm[0]), size=B, p=gm[1])]
        elif split == "train" and lang_split:
            # Her örnek için dil seç (mix_tr olasılıkla TR), sonra o dilden rastgele pencere
            srcs = [train_parts["tr"] if np.random.rand() < cfg["mix_tr"] else train_parts["en"]
                    for _ in range(B)]
        else:
            data = train_data if split == "train" else val_data
            srcs = [data] * B
        if split == "train" and probe_data is not None:
            # Prob verisi (~%1'er) her örnek için probe_frac olasılıkla seçilir
            srcs = [probe_data if np.random.rand() < cfg["probe_frac"] else d for d in srcs]
        xs, ys = [], []
        for d in srcs:
            i = np.random.randint(0, len(d) - T - 1, dtype=np.int64)  # Windows: varsayılan int32, 2^31 üstü bin taşar
            xs.append(torch.from_numpy(d[i:i + T].astype(np.int64)))
            ys.append(torch.from_numpy(d[i + 1:i + 1 + T].astype(np.int64)))
        x, y = torch.stack(xs), torch.stack(ys)
        if cfg["doc_mask"]:
            # EOS tokenı kendi belgesine ait kalır; sonraki token yeni belge başlatır
            e = (x == cfg["eot_id"]).long()
            d = (e.cumsum(1) - e)
            if device == "cuda":
                return (x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True),
                        d.to(device, non_blocking=True))
            return x.to(device), y.to(device), d.to(device)
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    mcfg = GPTConfig(**{k: cfg[k] for k in GPTConfig.__dataclass_fields__ if k in cfg})
    model = GPT(mcfg).to(device)
    print(f"Model: {model.num_params()/1e6:.1f}M parametre "
          f"({model.num_params(non_embedding=True)/1e6:.1f}M embedding hariç)", flush=True)

    fp8_ok = False
    if cfg["fp8"]:
        try:
            from torchao.float8 import convert_to_float8_training
            # Boyutları 16'nın katı olmayan ve çıkış katmanı FP8'e çevrilmez
            convert_to_float8_training(
                model, module_filter_fn=lambda m, n: isinstance(m, torch.nn.Linear)
                and n.startswith("blocks.") and m.in_features % 16 == 0 and m.out_features % 16 == 0)
            fp8_ok = True
            print("FP8 (torchao) etkin", flush=True)
        except Exception as e:
            print(f"FP8 kullanılamadı, bf16 ile devam: {e}", flush=True)

    optim = model.configure_optimizer(cfg["weight_decay"], cfg["lr"],
                                      (cfg["beta1"], cfg["beta2"]), device,
                                      name=cfg["optimizer"], muon_lr=cfg["muon_lr"])

    step, tokens_seen, best_val = 0, 0, float("inf")
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    if resume and os.path.exists(ckpt_path):
        ck = ckpt_yukle(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        step, best_val = ck["step"], ck.get("best_val", best_val)
        tokens_seen = ck.get("tokens_seen", step * tokens_per_step)
        if "rng" in ck:
            # Tam devam: rastgele pencere örnekleyicisinin (veri imleci) ve torch RNG durumları
            np.random.set_state(ck["rng"]["numpy"])
            torch.set_rng_state(ck["rng"]["torch"].cpu())
            if device == "cuda" and ck["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
            print("RNG/veri imleci durumu geri yüklendi", flush=True)
        print(f"Devam ediliyor: adım {step}, {tokens_seen/1e6:.0f}M token, en iyi val {best_val:.4f}")
        # Yüklenen checkpoint sözlüğü (GPU'daki ağırlık kopyası) artık gereksiz: belleği serbest bırak
        del ck
        if device == "cuda":
            torch.cuda.empty_cache()

    raw_model = model
    if cfg["compile"]:
        # dynamic=False: dizi uzunluğu ısınmasındaki her şekil ayrı derlenir (dinamik
        # şekil derlemesi Windows/inductor'da hata verdi); yeniden derleme sınırı artırıldı
        torch._dynamo.config.cache_size_limit = 32
        model = torch.compile(model, dynamic=False)

    def lr_at(tk):
        if tk < warmup_tokens:
            return cfg["lr"] * (tk + 1) / warmup_tokens
        if cfg["lr_schedule"] == "wsd":
            start = total_tokens * (1 - cfg["cooldown_frac"])
            if tk < start:
                return cfg["lr"]
            return cfg["lr"] * max(0.0, (total_tokens - tk) / max(1, total_tokens - start))
        p = min(1.0, (tk - warmup_tokens) / max(1, total_tokens - warmup_tokens))
        return cfg["min_lr"] + 0.5 * (1 + math.cos(math.pi * p)) * (cfg["lr"] - cfg["min_lr"])

    def shape_at(tk):
        """Dizi uzunluğu ve grad_accum ısınması. Adım başına token B*T sabit tutulur."""
        T = T_full
        f = cfg["seq_warmup_frac"]
        if f > 0 and tk < f * total_tokens:
            # Isınma süresi boyunca min'den tam uzunluğa 2'nin katlarıyla çık
            n_stage = max(1, int(math.log2(T_full // cfg["seq_warmup_min"])) + 1)
            stage = int(tk / (f * total_tokens) * n_stage)
            T = min(T_full, cfg["seq_warmup_min"] * 2 ** stage)
        B = B_full * T_full // T
        accum = cfg["grad_accum"]
        g = cfg["batch_warmup_frac"]
        if g > 0 and tk < g * total_tokens:
            accum = max(1, int(round(cfg["grad_accum"] * (tk / (g * total_tokens)))))
            accum = min(accum, cfg["grad_accum"])
        return B, T, accum

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(cfg["eval_iters"])
            for k in range(cfg["eval_iters"]):
                x, y, *dm = get_batch(split, B_full, T_full)
                with ctx:
                    _, loss = model(x, y, *dm)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    bpt = meta.get("val_bytes", 0) / max(meta.get("val_tokens", 1), 1)  # bayt/token

    @torch.no_grad()
    def eval_bpb(max_tok):
        """Sabit (val.bin başından) pencerelerde bits-per-byte. Deterministik."""
        model.eval()
        n = min(len(val_data) - 1, max_tok)
        n_win = max(1, n // T_full)
        tot, cnt = 0.0, 0
        for w0 in range(0, n_win, B_full):
            idx = range(w0, min(w0 + B_full, n_win))
            x = torch.stack([torch.from_numpy(val_data[i * T_full:(i + 1) * T_full].astype(np.int64)) for i in idx]).to(device)
            y = torch.stack([torch.from_numpy(val_data[i * T_full + 1:(i + 1) * T_full + 1].astype(np.int64)) for i in idx]).to(device)
            with ctx:
                _, loss = model(x, y)
            tot += loss.item() * x.numel()
            cnt += x.numel()
        model.train()
        nats = tot / cnt
        return nats, (nats / math.log(2) / bpt) if bpt > 0 else float("nan")

    def sample():
        raw_model.eval()
        for p in SAMPLE_PROMPTS:
            ids = torch.tensor([tok.encode(p).ids], device=device)
            with ctx:
                out = raw_model.generate(ids, 60, temperature=0.8, top_k=50, stop_ids={0})
            print(f"  >> {tok.decode(out[0].tolist())!r}")
        raw_model.train()

    def save(tag="ckpt"):
        # Önce geçici dosyaya yaz, sonra yerine taşı: kayıt sırasında çökme eski checkpoint'i bozmaz
        path = os.path.join(out_dir, f"{tag}.pt")
        torch.save({"model": raw_model.state_dict(), "optim": optim.state_dict(), "step": step,
                    "tokens_seen": tokens_seen, "best_val": best_val, "config": cfg,
                    "model_config": mcfg.__dict__,
                    # örnekleme rastgele pencere olduğundan veri imleci = numpy RNG durumu
                    "rng": {"numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}},
                   path + ".tmp")
        os.replace(path + ".tmp", path)

    pause_flag = os.path.join(out_dir, "PAUSE")

    def paused_exit(where):
        """PAUSE bayrağı varsa tam checkpoint kaydedip süreci temiz kapatır (GPU serbest kalır)."""
        if not os.path.exists(pause_flag):
            return
        save("ckpt")
        log_f.write(json.dumps({"paused": True, "where": where, "step": step,
                                "tokens": tokens_seen, "time": time.time()}) + "\n")
        log_f.flush()
        print(f"DURAKLATILDI ({where}): adım {step}, {tokens_seen/1e6:.1f}M token. "
              f"Checkpoint: {os.path.join(out_dir, 'ckpt.pt')}. Devam için PAUSE kaldırılıp --resume.", flush=True)
        log_f.close()
        sys.exit(0)

    pre_decay_saved = os.path.exists(os.path.join(out_dir, "pre_decay.pt"))
    log_f = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    curve = []                 # (eğitim duvar süresi sn, token, bpb)
    train_time = 0.0           # yalnızca eğitim süresi (değerlendirme/bekleme hariç)
    next_bpb = cfg["bpb_eval_every_tokens"] if cfg["bpb_eval_every_tokens"] > 0 else float("inf")
    while next_bpb <= tokens_seen:   # --resume: geçmiş eşikler için her adımda ölçüm yapma
        next_bpb += cfg["bpb_eval_every_tokens"]
    t_last, tok_count, temp = time.time(), 0, None
    t_step = time.time()
    paused_exit("başlangıç")
    while tokens_seen < total_tokens:
        paused_exit("adım öncesi")
        if cooldown_mix is not None and not active["cd"] and tokens_seen >= cd_start:
            active["mix"], active["cd"] = cooldown_mix, True
            print(f"== SOĞUTMA KARIŞIMI etkin: adım {step}, {tokens_seen/1e6:.1f}M token", flush=True)
            log_f.write(json.dumps({"cooldown_mix": True, "step": step, "tokens": tokens_seen, "time": time.time()}) + "\n")
            log_f.flush()
        if cfg["temp_check_interval"] > 0 and step % cfg["temp_check_interval"] == 0:
            t_pause = time.time()
            temp = thermal_guard(cfg["temp_limit"], cfg["temp_resume"], log_f,
                                 pause_check=lambda: os.path.exists(pause_flag))
            if os.path.exists(pause_flag):
                paused_exit("sıcaklık beklemesi")
            dt_p = time.time() - t_pause
            t_last += dt_p
            t_step += dt_p
        B, T, accum = shape_at(tokens_seen)
        lr = lr_at(tokens_seen)
        for g in optim.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)

        for _ in range(accum):
            x, y, *dm = get_batch("train", B, T)
            with ctx:
                _, loss = model(x, y, *dm)
                loss = loss / accum
            loss.backward()
        gnorm = 0.0
        if cfg["grad_clip"] > 0:
            gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg["grad_clip"]).item()
        optim.step()
        optim.zero_grad(set_to_none=True)
        step += 1
        step_tokens = B * T * accum
        tokens_seen += step_tokens
        tok_count += step_tokens
        if device == "cuda":
            torch.cuda.synchronize()
        now = time.time()
        train_time += now - t_step
        t_step = now

        if step % cfg["log_interval"] == 0:
            dt = time.time() - t_last
            tps = tok_count / dt
            mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
            l = loss.item() * accum
            eta_h = (total_tokens - tokens_seen) / tps / 3600
            print(f"adım {step:6d} | {tokens_seen/1e6:7.1f}M tok | loss {l:.4f} | lr {lr:.2e} | "
                  f"gnorm {gnorm:.2f} | T {T} x{accum} | {tps:,.0f} tok/sn | VRAM {mem:.2f} GB | "
                  f"GPU {temp}°C | kalan ~{eta_h:.1f} sa", flush=True)
            log_f.write(json.dumps({"step": step, "tokens": tokens_seen, "loss": l, "lr": lr,
                                    "tok_s": tps, "vram_gb": mem, "gpu_temp": temp,
                                    "seq_len": T, "accum": accum, "time": time.time(),
                                    **({"cd": 1} if active["cd"] else {})}) + "\n")
            log_f.flush()
            t_last, tok_count = time.time(), 0

        if tokens_seen >= next_bpb:
            _, bpb_now = eval_bpb(cfg["bpb_eval_tokens"])
            curve.append((train_time, tokens_seen, bpb_now))
            log_f.write(json.dumps({"step": step, "tokens": tokens_seen, "train_time": train_time,
                                    "bpb_sub": bpb_now}) + "\n")
            next_bpb += cfg["bpb_eval_every_tokens"]
            t_last, tok_count, t_step = time.time(), 0, time.time()

        done = tokens_seen >= total_tokens
        if step % cfg["eval_interval"] == 0 or done:
            ev = evaluate()
            print(f"== değerlendirme adım {step}: train {ev['train']:.4f} | val {ev['val']:.4f}", flush=True)
            log_f.write(json.dumps({"step": step, "eval": ev}) + "\n")
            if ev["val"] < best_val:
                best_val = ev["val"]
                save("best")
            t_last, tok_count, t_step = time.time(), 0, time.time()

        if step % cfg["sample_interval"] == 0 or done:
            sample()
            t_last, tok_count, t_step = time.time(), 0, time.time()

        if (cfg["keep_pre_decay"] and cfg["lr_schedule"] == "wsd" and not pre_decay_saved
                and tokens_seen >= total_tokens * (1 - cfg["cooldown_frac"])):
            # Soğuma öncesi ağırlıklar: sonradan farklı soğuma/veri karışımı denemek için
            save("pre_decay")
            pre_decay_saved = True
            t_step = time.time()
        if step % cfg["ckpt_interval"] == 0 or done:
            save("ckpt")
            if cfg["snap_from"] and tokens_seen >= total_tokens * cfg["snap_from"]:
                # Yalnız ağırlıklar (optimizer yok): sonra ortala.py ile ortalanır
                torch.save({"model": raw_model.state_dict(), "model_config": mcfg.__dict__, "config": cfg,
                            "step": step, "tokens_seen": tokens_seen}, os.path.join(out_dir, f"snap_{step}.pt"))
                eski = sorted(glob.glob(os.path.join(out_dir, "snap_*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
                for p in eski[:-cfg["snap_keep"]]:
                    os.remove(p)
            t_step = time.time()

    print(f"Eğitim bitti. En iyi val loss: {best_val:.4f} | eğitim süresi {train_time/60:.1f} dk")

    nats, bpb = eval_bpb(cfg["bpb_max_tokens"])
    _, bpb_sub = eval_bpb(cfg["bpb_eval_tokens"])
    curve.append((train_time, tokens_seen, bpb_sub))
    print(f"SONUÇ: val {nats:.4f} nats/token | bpb {bpb:.4f}", flush=True)
    # Dekontamine, dil bazlı val setleri (data/decontaminate.py) varsa: TR, EN ve bayt ağırlıklı toplam bpb
    clean = {}
    mc = os.path.join(val_dir, "meta_clean.json")
    if os.path.exists(mc) and tok.get_vocab_size() == 32768:
        mstat = json.load(open(mc, encoding="utf-8"))
        bits_total, bytes_total = 0.0, 0
        for lang in ("tr", "en"):
            vd = mm(val_dir, f"val_clean_{lang}.bin")
            n_win = max(1, (len(vd) - 1) // T_full)
            tot, cnt = 0.0, 0
            model.eval()
            with torch.no_grad():
                for w0 in range(0, n_win, B_full):
                    idx = range(w0, min(w0 + B_full, n_win))
                    x = torch.stack([torch.from_numpy(vd[i * T_full:(i + 1) * T_full].astype(np.int64)) for i in idx]).to(device)
                    y = torch.stack([torch.from_numpy(vd[i * T_full + 1:(i + 1) * T_full + 1].astype(np.int64)) for i in idx]).to(device)
                    with ctx:
                        _, l = model(x, y)
                    tot += l.item() * x.numel()
                    cnt += x.numel()
            # Kapsanan token oranına göre bayt sayısını ölçekle
            bytes_cov = mstat[lang]["bytes"] * cnt / max(mstat[lang]["tokens"], 1)
            bits = tot / math.log(2)
            clean[f"bpb_{lang}"] = bits / bytes_cov
            bits_total += bits
            bytes_total += bytes_cov
        clean["bpb_clean_total"] = bits_total / bytes_total
        print(f"TEMİZ VAL: TR {clean['bpb_tr']:.4f} | EN {clean['bpb_en']:.4f} | "
              f"bayt ağırlıklı {clean['bpb_clean_total']:.4f}", flush=True)
    if cfg["result_file"]:
        logs = [json.loads(l) for l in open(os.path.join(out_dir, "log.jsonl"), encoding="utf-8") if '"tok_s"' in l]
        tail = logs[len(logs) // 2:] or logs  # ısınma sonrası ortalama hız
        res = {"val_nats": nats, "bpb": bpb, "params_M": raw_model.num_params() / 1e6,
               "tok_s": sum(l["tok_s"] for l in tail) / max(len(tail), 1),
               "vram_gb": max((l["vram_gb"] for l in logs), default=0),
               "max_temp": max((l.get("gpu_temp") or 0 for l in logs), default=0),
               "tokens": tokens_seen, "train_time_s": train_time, "curve": curve,
               "fp8_active": fp8_ok, **clean, "config": cfg}
        with open(os.path.join(ROOT, cfg["result_file"]), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
