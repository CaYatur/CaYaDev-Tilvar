# -*- coding: utf-8 -*-
"""
CaYaDev Dil Modeli - korpusu token id'lerine çevirip uint16 .bin dosyalarına yazar.

Her belgenin sonuna <|endoftext|> (id 0) eklenir. Belgelerin binde 5'i
(hash ile, deterministik) doğrulama (val) setine ayrılır; böylece her
tokenizer varyantı AYNI val belgeleriyle ölçülür.

Eğitim verisi dile göre ayrı yazılır (train_tr.bin, train_en.bin); train.py
TR/EN karışım oranını (--mix_tr) eğitim sırasında ayarlar.

Faz 2: --groups ile kaynaklar MIX_PLAN gruplarına göre train_<grup>.bin'e yazılır
(tr, en, lit_tr, lit_en, code, math, rel, par, legal, synth); train.py --mix_json ile ağırlıklandırır.
Birden fazla ham klasör: --raw_dir data/raw --raw_dir data/raw_ext.

Kullanım:
    python data/tokenize_corpus.py --groups --raw_dir data/raw --raw_dir data/raw_ext --out_dir data/v2
    python data/tokenize_corpus.py
    python data/tokenize_corpus.py --tok tokenizer/ablation/tok_24k.json --out_dir data/v24k
Çıktı: <out_dir>/train_tr.bin, train_en.bin, val.bin, meta.json
"""
import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
EOT = 0
VAL_PER_MILLE = 5   # binde 5 -> val
BATCH = 2000        # tokenizer'a tek seferde verilen belge sayısı


# Dosya adı önekinden karışım grubuna (MIX_PLAN.md). Sıra önemli: en uzun önek önce.
PREFIX_GROUP = [("trek_", "tr_ek"), ("parek_", "par_ek"), ("lit_tr", "lit_tr"), ("lit_en", "lit_en"), ("legal_", "legal"), ("code_", "code"),
                ("math_synth", "synth"), ("math_", "math"), ("rel_", "rel"), ("par_", "par"),
                ("tr_", "tr"), ("en_", "en")]
GROUPS = sorted({g for _, g in PREFIX_GROUP})
SKIP = ("rel_quran_ayat", "misc_", "tr_finepdfs_ext")  # yapılandırılmış kopya (RAG için), karışım dışı ve HAM PDF (temiz sürümü tr_finepdfs_clean kullanılır)


def group_of(name):
    for pre, g in PREFIX_GROUP:
        if name.startswith(pre):
            return g
    raise SystemExit(f"Grup bulunamadı: {name}")


def is_val(text: str) -> bool:
    h = hashlib.md5(text[:500].encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % 1000 < VAL_PER_MILLE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="tokenizer/cayadev_tok.json")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--raw_dir", action="append", default=None, help="ör. data/raw_hq; birden çok verilebilir")
    ap.add_argument("--groups", action="store_true", help="MIX_PLAN gruplarına göre train_<grup>.bin")
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    tok = Tokenizer.from_file(os.path.join(ROOT, args.tok))
    assert tok.get_vocab_size() < 65535, "uint16 için vocab 65535'ten küçük olmalı"
    raw_dirs = args.raw_dir or ["data/raw"]
    files = sorted(p for d in raw_dirs for p in glob.glob(os.path.join(ROOT, d, "*.jsonl"))
                   if not os.path.basename(p).startswith(SKIP))
    names = (["train_" + g for g in GROUPS] if args.groups else ["train_tr", "train_en"]) + ["val"]
    outs = {s: open(os.path.join(out_dir, f"{s}.bin.part"), "wb") for s in names}
    meta = {"tokenizer": args.tok, "vocab_size": tok.get_vocab_size(), "eot_id": EOT,
            "sources": {}, "val_bytes": 0}
    t0 = time.time()

    def flush(buf, split):
        enc = tok.encode_batch(buf, add_special_tokens=False)
        n = 0
        for e in enc:
            arr = np.array(e.ids + [EOT], dtype=np.uint16)
            arr.tofile(outs[split])
            n += len(arr)
        return n

    for path in files:
        name = os.path.basename(path).replace(".jsonl", "")
        lang = name.split("_")[0]  # tr_wiki -> tr
        if args.groups:
            tsplit = f"train_{group_of(name)}"
        elif lang in ("tr", "en"):
            tsplit = f"train_{lang}"
        else:
            # Eski iki dilli düzen: Türkçe edebiyat/mevzuat TR'ye, diğerleri EN tarafına
            tsplit = "train_tr" if group_of(name) in ("lit_tr", "legal") else "train_en"
        counts = {"train": 0, "val": 0, "docs": 0, "train_bytes": 0}
        bufs = {tsplit: [], "val": []}
        with open(path, encoding="utf-8") as f:
            for line in f:
                text = json.loads(line)["text"]
                split = "val" if is_val(text) else tsplit
                if split == "val":
                    # EOT tokenı 0 bayt sayılır; bpb = toplam bilgi / toplam metin baytı
                    meta["val_bytes"] += len(text.encode("utf-8"))
                else:
                    counts["train_bytes"] += len(text.encode("utf-8"))
                bufs[split].append(text)
                counts["docs"] += 1
                if len(bufs[split]) >= BATCH:
                    counts["val" if split == "val" else "train"] += flush(bufs[split], split)
                    bufs[split] = []
                if counts["docs"] % 200000 == 0:
                    print(f"  {name}: {counts['docs']:,} belge, {counts['train']/1e6:.1f}M token "
                          f"({time.time()-t0:.0f} sn)", flush=True)
        for split in (tsplit, "val"):
            if bufs[split]:
                counts["val" if split == "val" else "train"] += flush(bufs[split], split)
        counts["group"] = tsplit[6:]
        meta["sources"][name] = counts
        print(f"{name}: {counts['docs']:,} belge | train {counts['train']/1e6:.1f}M | "
              f"val {counts['val']/1e6:.2f}M token", flush=True)

    for s, fh in outs.items():
        fh.close()
        os.replace(os.path.join(out_dir, f"{s}.bin.part"), os.path.join(out_dir, f"{s}.bin"))
    src = meta["sources"].items()
    meta["train_tokens_tr"] = sum(v["train"] for k, v in src if k.startswith("tr_"))
    meta["train_tokens_en"] = sum(v["train"] for k, v in src if k.startswith("en_"))
    meta["train_tokens"] = sum(v["train"] for v in meta["sources"].values())
    meta["group_tokens"] = {}
    for v in meta["sources"].values():
        meta["group_tokens"][v["group"]] = meta["group_tokens"].get(v["group"], 0) + v["train"]
    meta["val_tokens"] = sum(v["val"] for v in meta["sources"].values())
    meta["docs"] = sum(v["docs"] for v in meta["sources"].values())
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    print(f"\nToplam train {meta['train_tokens']/1e6:.1f}M (TR {meta['train_tokens_tr']/1e6:.1f}M / "
          f"EN {meta['train_tokens_en']/1e6:.1f}M), val {meta['val_tokens']/1e6:.2f}M token, "
          f"val {meta['val_bytes']/1e6:.1f} MB ({time.time()-t0:.0f} sn)")


if __name__ == "__main__":
    main()
