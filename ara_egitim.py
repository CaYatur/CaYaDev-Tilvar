# -*- coding: utf-8 -*-
"""
Ara eğitimin başlangıç checkpoint'ini kurar: biten base'in ağırlıkları + sıfır optimizer + sıfır sayaç -> checkpoints/ara/ckpt.pt
    python ara_egitim.py                                   (yalnız ana eğitim bittikten sonra)
    python train.py --config configs/ara.json --resume     (ara eğitim; yarıda kalırsa aynı komut kaldığı yerden sürer)
Base dosyasına yazmaz. checkpoints/ara/ckpt.pt varsa dokunmaz.
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from model import GPT, GPTConfig  # noqa: E402


def buyut(sd, mcd, yeni):
    """Derinlik büyütme (LLaMA Pro / SOLAR fikri), işlevi birebir koruyarak: L katmanın ortasına k+k yeni blok.
    Yeni bloklar komşusunun kopyası, çıkış izdüşümleri (attn.proj, mlp.w_down) sıfır -> başta birim dönüşüm.
    U-Net atlamaları: ilk yarının son k bloğu ve ikinci yarının ilk k bloğu yeni; yeni atlama ağırlıkları 0, eskiler aynı sırayla.
    Değer gömmesi ilk 2 ve son 2 katmanda kalır (yeni katmanlar ortada)."""
    import re
    L = mcd["n_layer"]
    k, h = (yeni - L) // 2, L // 2
    if yeni <= L or (yeni - L) % 2 or L % 2:
        sys.exit("--katman: base'ten büyük, farkı çift olmalı")
    sira = list(range(h)) + [h - 1] * k + [h] * k + list(range(h, L))        # yeni i -> kopyalanan eski blok
    yeni_mi = [False] * h + [True] * (2 * k) + [False] * (L - h)
    out = {n: v for n, v in sd.items() if not n.startswith("blocks.")}
    for i, (j, y) in enumerate(zip(sira, yeni_mi)):
        for n, v in sd.items():
            m = re.match(rf"blocks\.{j}\.(.+)", n)
            if m:
                v = v.clone()
                if y and m[1] in ("attn.proj.weight", "mlp.w_down.weight"):
                    v.zero_()
                out[f"blocks.{i}.{m[1]}"] = v
    if "skip_w" in sd:
        out["skip_w"] = torch.cat([sd["skip_w"], torch.zeros(k, dtype=sd["skip_w"].dtype)])
    return out, {**mcd, "n_layer": yeni}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/base_final/ckpt.pt")
    ap.add_argument("--config", default="configs/ara.json")
    ap.add_argument("--erken", action="store_true", help="base bitmemiş olsa da kur (yalnız deneme)")
    ap.add_argument("--katman", type=int, default=0, help="derinlik büyütme: ör. 12 (8 katmanlı base'e ortaya 4 katman eklenir)")
    ap.add_argument("--uzun", action="store_true", help="uzun bağlam aşaması: block_size ve rope_theta config'ten alınır (ağırlıklar aynı)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    cfg = json.load(open(os.path.join(ROOT, a.config), encoding="utf-8"))
    out = os.path.join(ROOT, cfg["out_dir"])
    if os.path.abspath(out) == os.path.abspath(os.path.dirname(os.path.join(ROOT, a.base))):
        sys.exit("Ara eğitim klasörü base klasörüyle aynı olamaz.")
    hedef = os.path.join(out, "ckpt.pt")
    if os.path.exists(hedef):
        sys.exit(f"{hedef} zaten var; dokunulmadı.")
    if cfg.get("seq_warmup_frac") or cfg.get("batch_warmup_frac") or cfg.get("cooldown_mix_json"):
        sys.exit("configs/ara.json: ısınma oranları 0, cooldown_mix_json boş olmalı.")

    # Karışım tablosu: her yeni grup en az bir kez görülmeli
    w = {g: x for g, x in json.load(open(os.path.join(ROOT, cfg["mix_json"]), encoding="utf-8")).items() if g[0] != "_"}
    for g, x in w.items():
        p = os.path.join(ROOT, cfg["data_dir"], f"train_{g}.bin")
        if not os.path.exists(p):
            sys.exit("Eksik veri: " + p)
        n = os.path.getsize(p) / 2
        print(f"  {g:8s} %{100 * x / sum(w.values()):5.2f} | {n / 1e6:7.1f}M token | {cfg['max_tokens'] * x / sum(w.values()) / n:.2f} kez")

    ck = torch.load(os.path.join(ROOT, a.base), map_location="cpu", mmap=True, weights_only=False)
    seen, want = ck.get("tokens_seen", 0), ck.get("config", {}).get("max_tokens", 0)
    if seen < want and not a.erken and "ortalama" not in ck:      # ortala.py çıktısı: son anlık kopyalar, bitmiş sayılır
        sys.exit(f"Base bitmemiş: {seen / 1e6:.0f}M / {want / 1e6:.0f}M token.")
    mcd = dict(ck["model_config"])
    if a.uzun:      # RoPE önbelleği kalıcı değil: yeni block_size/rope_theta ile yeniden kurulur, ağırlıklar birebir yüklenir
        mcd.update(block_size=cfg["block_size"], rope_theta=cfg["rope_theta"])
    mc = GPTConfig(**mcd)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    if a.katman:
        sd, mcd = buyut(sd, mcd, a.katman)
        mc = GPTConfig(**mcd)
    for k in ("n_layer", "n_embd", "n_head", "block_size", "vocab_size"):
        if cfg[k] != getattr(mc, k):
            sys.exit(f"configs/ara.json {k}={cfg[k]} ama base'de {getattr(mc, k)}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = GPT(mc)
    m.load_state_dict(sd)
    m.to(device)
    opt = m.configure_optimizer(cfg.get("weight_decay", 0.1), cfg["lr"], (cfg.get("beta1", 0.9), cfg["beta2"]), device,
                                name=cfg["optimizer"], muon_lr=cfg["muon_lr"])
    np.random.seed(20261216)      # base'in veri penceresi sırasını tekrar etmesin
    torch.manual_seed(20261216)
    os.makedirs(out, exist_ok=True)
    torch.save({"model": m.state_dict(), "optim": opt.state_dict(), "step": 0, "tokens_seen": 0, "best_val": float("inf"),
                "config": cfg, "model_config": dict(mc.__dict__), "base": a.base, "base_tokens": seen,
                "rng": {"numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}}, hedef + ".tmp")
    os.replace(hedef + ".tmp", hedef)
    print(f"Hazır: {hedef} (base {seen / 1e6:.0f}M token)")


if __name__ == "__main__":
    main()
