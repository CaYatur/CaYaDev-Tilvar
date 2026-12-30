# -*- coding: utf-8 -*-
"""
CaYaDev Dil Modeli - kendi BPE tokenizer'ımızı eğitir.

- Byte-level BPE: her bayt temel alfabede olduğu için bilinmeyen karakter
  olmaz (byte fallback). Emoji, Çince vb. her metin kodlanabilir.
- Türkçe dostu: NFC normalizasyonu yapılır, küçük harfe ÇEVRİLMEZ
  (Türkçedeki I/ı ve İ/i dönüşümü bozulmasın diye).
- Rakamlar tek tek bölünür (aritmetik öğrenmeyi kolaylaştırır).
- Sohbet şablonu ve araç çağrıları için özel tokenlar ayrılır.

Kullanım:
    python tokenizer/train_tokenizer.py --vocab 32768 --sample_mb 600
Çıktı: tokenizer/cayadev_tok.json
"""
import argparse
import glob
import hashlib
import json
import os
import random

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
RAW_DIRS = [RAW_DIR, os.path.join(ROOT, "data", "raw_ext")]
# Tokenizer örnekleminden hariç (yapılandırılmış kopya / karışım dışı dosyalar)
SKIP = ("rel_quran_ayat", "misc_")
OUT_PATH = os.path.join(ROOT, "tokenizer", "cayadev_tok.json")

# Özel tokenlar - SIRASI SABİT, id'ler 0'dan başlar. Yeni token eklemek için
# "reserved" olanlardan birini yeniden adlandırın; sırayı değiştirmeyin.
SPECIAL_TOKENS = [
    "<|endoftext|>",   # 0  belge sonu / dolgu
    "<|bos|>",         # 1
    "<|system|>",      # 2  sohbet şablonu
    "<|user|>",        # 3
    "<|assistant|>",   # 4
    "<|end|>",         # 5  bir mesajın sonu
    "<|tool_call|>",   # 6  model -> araç çağrısı (JSON) başı
    "<|tool_result|>", # 7  araç -> model sonucu başı
    "<|tools|>",       # 8  kullanılabilir araç tanımları başı
    "<|think|>",       # 9  akıl yürütme bloğu başı
    "<|/think|>",      # 10 akıl yürütme bloğu sonu
    "<|search|>",      # 11 arama/geri getirme sonucu bloğu başı
    "<|image|>",       # 12 görüntü yer tutucusu
    "<|image_start|>", # 13
    "<|image_end|>",   # 14
    # --- Tilvar 1.0 (Faz 2) donmuş ekler: id'ler 15+ ---
    "<|/tool_call|>",  # 15 araç çağrısı sonu (dilbilgisi kısıtlı JSON aralığını kapatır)
    "<|/tool_result|>",# 16 araç sonucu sonu
    "<|/tools|>",      # 17 araç tanımları sonu
    "<|/search|>",     # 18 arama sonucu bloğu sonu
    "<|pause|>",       # 19 duraklama/hesap tokenı (deney: çağrı öncesi)
    "<|cite|>",        # 20 atıf işareti başı: <|cite|>kaynak_id<|/cite|>
    "<|/cite|>",       # 21 atıf işareti sonu
    "<|no_tool|>",     # 22 "hiçbir araç bunu karşılayamaz" (çekimser kalma)
    "<|ask|>",         # 23 kullanıcıya netleştirme sorusu
    "<|source|>",      # 24 kaynak/pasaj başı (id + metin)
    "<|/source|>",     # 25 kaynak/pasaj sonu
] + [f"<|reserved_{i}|>" for i in range(32)]  # 26..57 yedek (yeniden adlandırılarak kullanılır)


def is_val(text: str) -> bool:
    """data/tokenize_corpus.py ile AYNI kural: val belgeleri tokenizer eğitimine girmez."""
    h = hashlib.md5(text[:500].encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % 1000 < 5


def iter_sample(sample_mb: int, seed: int = 0):
    """Her kaynaktan orantılı ama TR/EN dengeli bir örneklem döndürür."""
    files = sorted(p for d in RAW_DIRS for p in glob.glob(os.path.join(d, "*.jsonl"))
                   if not os.path.basename(p).startswith(SKIP))
    if not files:
        raise SystemExit("data/raw/*.jsonl bulunamadı. Önce data/prepare.py çalıştırın.")
    per_file = sample_mb * 1024 * 1024 // len(files)
    rng = random.Random(seed)
    for path in files:
        size = os.path.getsize(path)
        keep_p = min(1.0, per_file / max(size, 1))
        taken = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if rng.random() > keep_p:
                    continue
                text = json.loads(line)["text"]
                if is_val(text):
                    continue
                taken += len(text.encode("utf-8"))
                yield text
                if taken >= per_file:
                    break
        print(f"  {os.path.basename(path)}: {taken/1e6:.0f} MB örneklendi", flush=True)


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None, fuse_unk=False, byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--sample_mb", type=int, default=600, help="eğitim için kullanılacak metin")
    ap.add_argument("--out", default=OUT_PATH, help="çıktı yolu (ablation için farklı vocab'lar)")
    args = ap.parse_args()

    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    print(f"Tokenizer eğitiliyor: vocab={args.vocab}, örneklem={args.sample_mb} MB")
    tok.train_from_iterator(iter_sample(args.sample_mb), trainer=trainer)
    tok.save(args.out)
    print(f"Kaydedildi: {args.out} (vocab={tok.get_vocab_size()})")
    # Özel token id'leri tüm vocab boyutlarında aynı olmalı
    for i, t in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(t) == i, f"{t} id {tok.token_to_id(t)} != {i}"

    # Kısa kontrol
    for s in ["Merhaba! Bugün İstanbul'da hava çok güzel, ışıl ışıl.",
              "The quick brown fox jumps over the lazy dog in 2026.",
              "<|user|>Hava nasıl?<|end|><|assistant|>",
              '<|assistant|><|tool_call|>{"name": "hava", "arguments": {"sehir": "Ankara"}}<|/tool_call|>'
              '<|tool_result|>{"derece": 7}<|/tool_result|>Ankara 7 derece.<|cite|>1<|/cite|><|end|>']:
        enc = tok.encode(s)
        print(f"\n{s}\n  {len(enc.ids)} token: {enc.tokens}")
        assert tok.decode(enc.ids, skip_special_tokens=False) == s, "decode uyuşmazlığı!"


if __name__ == "__main__":
    main()
