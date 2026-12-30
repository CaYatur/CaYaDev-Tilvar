# -*- coding: utf-8 -*-
"""
CaYaDev Dil Modeli - veri hazırlama.

İki dilli (TR + EN), kalite filtreli ve tekilleştirilmiş bir ön-eğitim korpusu
indirir. Kaynaklar Hugging Face üzerinden *streaming* ile okunur; yani tüm veri
seti diske inmez, sadece bütçe kadar belge alınır.

Çıktı: data/raw/<kaynak>.jsonl  (her satır {"text": ..., "src": ...})
        data/raw/stats.json       (belge / bayt sayıları)

Kullanım:
    python data/prepare.py                 # varsayılan bütçe (~3 GB metin)
    python data/prepare.py --scale 0.1     # hızlı deneme için %10'u
    python data/prepare.py --only tr_wiki  # sadece bir kaynak
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import unicodedata

from datasets import load_dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "raw")

# Kaynak listesi. budget_mb = bu kaynaktan alınacak (temizlenmiş) UTF-8 metin miktarı.
# TR ve EN toplamları kabaca eşit tutuldu (~%50 / %50 token hedefi).
# Not: Türkçe karakterler (ş, ğ, ı ...) UTF-8'de 2 bayt olduğundan TR tarafı
# bayt bazında biraz daha büyük tutuldu.
SOURCES = {
    "tr_wiki": dict(path="wikimedia/wikipedia", name="20231101.tr", split="train",
                    lang="tr", budget_mb=700, min_chars=300),
    "tr_fineweb2": dict(path="HuggingFaceFW/fineweb-2", name="tur_Latn", split="train",
                        lang="tr", budget_mb=900, min_chars=400),
    "en_fineweb_edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train",
                           lang="en", budget_mb=1000, min_chars=400, min_edu_score=3),
    "en_wiki": dict(path="wikimedia/wikipedia", name="20231101.en", split="train",
                    lang="en", budget_mb=450, min_chars=300),
}

_ws = re.compile(r"[ \t\u00a0]+")
_many_nl = re.compile(r"\n{3,}")
# Vikipedi dökümlerinde kalan "Kaynakça", "References" vb. son bölümleri kes
_wiki_tail = re.compile(
    r"\n(Kaynakça|Kaynaklar|Dış bağlantılar|Ayrıca bakınız|Notlar|"
    r"References|External links|See also|Further reading|Notes)\s*\n.*",
    re.S,
)


def clean(text: str, is_wiki: bool) -> str:
    """Basit normalizasyon: NFC, boşluk sadeleştirme, gürültülü satırları atma."""
    text = unicodedata.normalize("NFC", text)
    if is_wiki:
        text = _wiki_tail.sub("", text)
    out = []
    for line in text.split("\n"):
        line = _ws.sub(" ", line).strip()
        if not line:
            out.append("")
            continue
        # Harf oranı çok düşük satırlar (tablo artığı, menü, sayı listesi) atılır
        letters = sum(ch.isalpha() for ch in line)
        if len(line) > 20 and letters / len(line) < 0.5:
            continue
        out.append(line)
    text = "\n".join(out)
    text = _many_nl.sub("\n\n", text).strip()
    return text


def quality_ok(text: str, min_chars: int) -> bool:
    """Belge düzeyi kalite filtresi."""
    if len(text) < min_chars:
        return False
    words = text.split()
    if len(words) < 50:
        return False
    mean_len = sum(len(w) for w in words) / len(words)
    if mean_len < 3 or mean_len > 12:
        return False
    # Çok fazla tekrar eden satır = şablon/spam sayfası
    lines = [l for l in text.split("\n") if l]
    if lines and len(set(lines)) / len(lines) < 0.7:
        return False
    if text.count("{") + text.count("}") > len(text) * 0.01:  # kod/JSON artığı
        return False
    return True


def doc_key(text: str) -> bytes:
    """Tekilleştirme anahtarı: küçük harf + boşluksuz ilk 2000 karakterin hash'i."""
    norm = re.sub(r"\s+", "", text[:2000].lower())
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=12).digest()


def run_source(key, cfg, scale, seen):
    budget = int(cfg["budget_mb"] * scale * 1024 * 1024)
    out_path = os.path.join(RAW_DIR, f"{key}.jsonl")
    tmp_path = out_path + ".part"
    is_wiki = "wikipedia" in cfg["path"]
    print(f"\n==> {key}: {cfg['path']} [{cfg['name']}]  bütçe={budget/1e6:.0f} MB", flush=True)

    ds = load_dataset(cfg["path"], name=cfg["name"], split=cfg["split"], streaming=True)
    # İlk shard'lara yığılmamak için hafif karıştırma (shard sırası da karışır)
    ds = ds.shuffle(seed=1337, buffer_size=10_000)

    n_seen = n_kept = n_dup = 0
    size = 0
    t0 = time.time()
    with open(tmp_path, "w", encoding="utf-8") as f:
        for ex in ds:
            n_seen += 1
            if "min_edu_score" in cfg and ex.get("int_score", 5) < cfg["min_edu_score"]:
                continue
            text = ex.get("text") or ""
            if is_wiki and ex.get("title"):
                text = ex["title"] + "\n\n" + text
            text = clean(text, is_wiki)
            if not quality_ok(text, cfg["min_chars"]):
                continue
            k = doc_key(text)
            if k in seen:
                n_dup += 1
                continue
            seen.add(k)
            f.write(json.dumps({"text": text, "src": key}, ensure_ascii=False) + "\n")
            size += len(text.encode("utf-8"))
            n_kept += 1
            if n_kept % 20000 == 0:
                rate = size / 1e6 / (time.time() - t0 + 1e-9)
                print(f"  {key}: {n_kept:,} belge, {size/1e6:,.0f}/{budget/1e6:,.0f} MB "
                      f"(taranan {n_seen:,}, tekrar {n_dup:,}, {rate:.1f} MB/s)", flush=True)
            if size >= budget:
                break
    os.replace(tmp_path, out_path)
    print(f"  {key} bitti: {n_kept:,} belge, {size/1e6:,.0f} MB, {time.time()-t0:.0f} sn", flush=True)
    return dict(docs=n_kept, bytes=size, scanned=n_seen, duplicates=n_dup, lang=cfg["lang"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="tüm bütçeleri bu oranla çarp")
    ap.add_argument("--only", nargs="*", default=None, help="sadece bu kaynak(lar)")
    args = ap.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    total_mb = sum(c["budget_mb"] for k, c in SOURCES.items()
                   if not args.only or k in args.only) * args.scale
    free_gb = shutil.disk_usage(RAW_DIR).free / 1e9
    # jsonl + HF önbelleği + token .bin dosyaları için kabaca 3 kat pay bırak
    need_gb = total_mb * 3 / 1024
    print(f"Planlanan metin: ~{total_mb/1024:.2f} GB | gereken boş alan ~{need_gb:.1f} GB | "
          f"mevcut boş alan {free_gb:.1f} GB")
    if free_gb < need_gb:
        sys.exit("Yeterli disk alanı yok, --scale ile bütçeyi küçült.")

    stats_path = os.path.join(RAW_DIR, "stats.json")
    stats = json.load(open(stats_path, encoding="utf-8")) if os.path.exists(stats_path) else {}
    seen = set()  # kaynaklar arası tekilleştirme (aynı oturumda)
    for key, cfg in SOURCES.items():
        if args.only and key not in args.only:
            continue
        stats[key] = run_source(key, cfg, args.scale, seen)
        json.dump(stats, open(stats_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    tr = sum(s["bytes"] for s in stats.values() if s["lang"] == "tr")
    en = sum(s["bytes"] for s in stats.values() if s["lang"] == "en")
    print(f"\nToplam: TR {tr/1e6:,.0f} MB | EN {en/1e6:,.0f} MB | "
          f"belge {sum(s['docs'] for s in stats.values()):,}")


if __name__ == "__main__":
    main()
