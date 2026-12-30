# -*- coding: utf-8 -*-
"""
Tilvar sohbet biçimi: tek doğru serileştirme (eğitim ve çıkarım aynı kodu kullanır).

Ön eğitimin araç izleriyle (data/gen_tool_traces.py) birebir aynıdır:
    <|bos|><|system|>...<|end|>
    <|tools|>[...]<|/tools|>
    <|user|>...<|end|>
    <|assistant|><|tool_call|>{...}<|/tool_call|>          (çağrıdan sonra <|end|> YOK)
    <|tool_result|>...<|/tool_result|>
    <|assistant|>...<|end|>
    <|assistant|><|think|>kısa adımlar<|/think|>cevap<|end|>   (düşünme modu açıkken)
Turlar arasında bir satır sonu vardır. /think ve /no_think işareti YOKTUR.

Düşünme modu: AÇIK = istem <|assistant|><|think|> ile biter (render(..., dusun=True)); model adımları yazar ya da boş
geçip <|/think|> ile kapatır. KAPALI = istem <|assistant|> ile biter ve <|think|> tokenı üretimde yasaklanır.
Geçmiş turların düşünceleri isteme geri konmaz.
"""
import json
import unicodedata

IDS = {"<|endoftext|>": 0, "<|bos|>": 1, "<|system|>": 2, "<|user|>": 3, "<|assistant|>": 4, "<|end|>": 5,
       "<|tool_call|>": 6, "<|tool_result|>": 7, "<|tools|>": 8, "<|think|>": 9, "<|/think|>": 10, "<|search|>": 11,
       "<|/tool_call|>": 15, "<|/tool_result|>": 16, "<|/tools|>": 17, "<|/search|>": 18, "<|cite|>": 20,
       "<|/cite|>": 21, "<|no_tool|>": 22, "<|ask|>": 23, "<|source|>": 24, "<|/source|>": 25}
ASSISTANT, END, CALL_END = 4, 5, 15
THINK, THINK_END = 9, 10
STOP_IDS = {0, END, CALL_END}


def check_tokenizer(tok):
    """Özel tokenlar tek id olmalı ve encode kendiliğinden token eklememeli."""
    for t, i in IDS.items():
        got = tok.encode(t).ids
        if got != [i]:
            raise SystemExit(f"Tokenizer uyumsuz: {t} -> {got}, beklenen [{i}]")


def clean(s):
    """Metindeki sahte özel işaretleri etkisizleştirir (sohbet sunucusuyla aynı kural)."""
    return unicodedata.normalize("NFC", str(s)).replace("<|", "‹|").replace("|>", "|›").strip()


def render(messages, system=None, tools=None, generate=False, dusun=False):
    """messages: [{role: user|assistant, content}]. generate=True: sonuna asistan başlığı ekler.
    Son asistan mesajında "think" anahtarı varsa (boş metin de olur) cevaptan önce düşünme bölümü yazılır."""
    parts = []
    if system:
        parts.append("<|system|>" + clean(system) + "<|end|>")
    if tools:
        parts.append("<|tools|>" + json.dumps(tools, ensure_ascii=False) + "<|/tools|>")
    for i, m in enumerate(messages):
        if m["role"] not in ("user", "assistant"):
            raise ValueError("bilinmeyen rol: " + str(m["role"]))
        dusunce = ""
        if m["role"] == "assistant" and i == len(messages) - 1 and m.get("think") is not None:
            dusunce = "<|think|>" + clean(m["think"]) + "<|/think|>"
        parts.append(f"<|{m['role']}|>" + dusunce + clean(m["content"]) + "<|end|>")
    if generate:
        parts.append("<|assistant|>" + ("<|think|>" if dusun else ""))
    return "<|bos|>" + "\n".join(parts)


def loss_mask(ids):
    """1 = model bu tokenı tahmin etmeyi öğrenir. Yalnız asistan içeriği ve kapanış tokenı (<|end|> / <|/tool_call|>).
    <|think|> tokenı öğretilmez: onu model değil, kullanıcının seçtiği mod koyar."""
    mask, on = [], False
    for t in ids:
        mask.append(1 if on and t != THINK else 0)
        if t == ASSISTANT:
            on = True
        elif on and t in (END, CALL_END):
            on = False
    return mask
