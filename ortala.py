# -*- coding: utf-8 -*-
"""
Checkpoint ortalaması (LAWA): eğitimin sonundaki anlık kopyaların (snap_*.pt) ağırlıklarını eşit ağırlıkla ortalar.
Kaynak: Sanyal ve ark. 2023 (arXiv 2306.03241); yüksek öğrenme oranlı eğitimlerde kayıp ve genellemeyi iyileştirir.

    python ortala.py --dizin checkpoints/ara --son 8          # -> checkpoints/ara/ortalama.pt
    python ortala.py --dizin checkpoints/ara --son 8 --sec    # ortalama ile ckpt.pt'yi doğrulama kaybıyla karşılaştırır,
                                                               #    iyisini checkpoints/ara/secilen.pt olarak yazar
Çıktı dosyası ckpt.pt ile aynı anahtarları taşır (optimizer hariç): model, model_config, config, step, tokens_seen.
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))


def ortala(yollar):
    top, ilk = None, None
    for y in yollar:
        from model import ckpt_yukle
        ck = ckpt_yukle(y, map_location="cpu")
        sd = {k.replace("_orig_mod.", ""): v.float() for k, v in ck["model"].items()}
        if top is None:
            top, ilk = {k: v.clone() for k, v in sd.items()}, ck
        else:
            for k in top:
                top[k] += sd[k]
    ilk["model"] = {k: (v / len(yollar)) for k, v in top.items()}
    ilk.pop("optim", None)
    ilk["ortalama"] = [os.path.basename(y) for y in yollar]
    return ilk


@torch.no_grad()
def val_kaybi(ck, n=64, device="cuda" if torch.cuda.is_available() else "cpu"):
    from model import GPT, GPTConfig
    m = GPT(GPTConfig(**ck["model_config"]))
    m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()})
    m = m.to(device).eval()
    d = np.memmap(os.path.join(ROOT, "data/tilvar_v48k/val.bin"), dtype=np.uint16, mode="r")
    T, rng, top = m.cfg.block_size, np.random.default_rng(0), 0.0
    for _ in range(n):
        i = int(rng.integers(0, len(d) - T - 1))
        a = torch.from_numpy(d[i:i + T + 1].astype(np.int64))[None].to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            top += float(m(a[:, :-1], a[:, 1:])[1])
    return top / n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dizin", required=True)
    ap.add_argument("--son", type=int, default=8)
    ap.add_argument("--sec", action="store_true")
    a = ap.parse_args()
    d = os.path.join(ROOT, a.dizin)
    snaps = sorted(glob.glob(os.path.join(d, "snap_*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))[-a.son:]
    if len(snaps) < 2:
        sys.exit(f"ortalanacak yeterli anlık kopya yok: {len(snaps)}")
    ck = ortala(snaps)
    torch.save(ck, os.path.join(d, "ortalama.pt"))
    print("ortalama:", [os.path.basename(s) for s in snaps], flush=True)
    if a.sec:
        from model import ckpt_yukle
        son = ckpt_yukle(os.path.join(d, "ckpt.pt"), map_location="cpu")
        k_son, k_ort = val_kaybi(son), val_kaybi(ck)
        iyi = "ortalama.pt" if k_ort < k_son else "ckpt.pt"
        shutil.copy2(os.path.join(d, iyi), os.path.join(d, "secilen.pt"))
        sonuc = {"son_kayip": round(k_son, 4), "ortalama_kayip": round(k_ort, 4), "secilen": iyi, "snaps": ck["ortalama"]}
        json.dump(sonuc, open(os.path.join(d, "ortalama_sonuc.json"), "w"), indent=1)
        print(json.dumps(sonuc, ensure_ascii=False))


if __name__ == "__main__":
    main()
