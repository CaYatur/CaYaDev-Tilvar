# -*- coding: utf-8 -*-
r"""
Tilvar v1 sohbet sunucusu ve arayüzü (test_arayuz.py temel alınarak v1 için düzenlendi).

Çalıştırma:
    .venv\Scripts\python.exe tilvar_sunucu.py
    ya da scripts\tilvar_arayuz.bat (sunucu hazır olunca tarayıcıyı açar)
Sonra tarayıcıda aç: http://127.0.0.1:7860

Varsayılanlar: checkpoints/v1_aday/tilvar_v1.pt, Sohbet modu, CUDA varsa GPU + bfloat16 autocast (yoksa CPU).
Üretim önayarları:
    dengeli (varsayılan): sıcaklık 0 (açgözlü), tekrar cezası 1.10, no_repeat_ngram 4, en fazla 320 token
    yaratici: sıcaklık 0.3, top-p 0.9, top-k 40, tekrar cezası 1.10, no_repeat_ngram 4 (bilgi uydurabilir)
Tekrar cezası ve n-gram yasağı yalnızca üretilen cevap tokenlarına uygulanır (isteme ve düşünme bölümüne değil).

Uç noktalar:
    GET  /                      arayüz
    GET  /api/bilgi             model bilgisi ve önayarlar
    POST /api/uret              metin tamamlama (NDJSON akış)
    POST /api/sohbet            sohbet (NDJSON akış)
    GET  /v1/models             OpenAI uyumlu model listesi
    POST /v1/chat/completions   OpenAI uyumlu sohbet (stream=true ile SSE)

Seçenekler:
    --ckpt checkpoints/v1_aday/tilvar_v1.pt   yüklenecek checkpoint dosyası
    --ckpt_dir KLASOR                         (isteğe bağlı) klasör; --ckpt o klasördeki dosya adı olur
    --device auto                             auto | cuda | cpu
    --guvenli_kopya                           eğitim sürerken yazılan klasörler için: dosyayı temp'e kopyalayıp okur
    --port 7860

Yalnız 127.0.0.1'den erişilir; ağa açılmaz. Ek paket gerekmez (torch + tokenizers yeterli).
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from model import GPT, GPTConfig, ckpt_yukle  # noqa: E402
from kv_onbellek import KVOnbellek  # noqa: E402
import araclar  # noqa: E402
import getirme  # noqa: E402
from sft_format import CALL_END, STOP_IDS, THINK, THINK_END, clean, render  # noqa: E402

CKPT_ADLARI = ["ckpt.pt", "best.pt", "pre_decay.pt"]
DUSUNME_SINIRI = 200  # düşünme bölümü bu kadar tokenda kapanmazsa zorla kapatılır
VARSAYILAN_CKPT = "checkpoints/v1_aday/tilvar_v1.pt"
VARSAYILAN_SISTEM = "Sen CaYaDev Tilvar'sın."
MODEL_ADI = "tilvar-v1"
# v1 seçim çalışmasındaki (decode_grid.py) ayarlarla aynı
ONAYARLAR = {
    "dengeli": {"temp": 0.0, "top_k": 0, "top_p": 1.0, "rep": 1.10, "ngram": 4, "max_tok": 320},
    "yaratici": {"temp": 0.3, "top_k": 40, "top_p": 0.9, "rep": 1.10, "ngram": 4, "max_tok": 320},
}


def yasak_ngram_tokenlari(out, n):
    """no_repeat_ngram: üretilmiş cevapta son (n-1) tokenla başlayan n-gramları tekrarlayacak tokenlar."""
    if n <= 0 or len(out) < n - 1:
        return set()
    onek = tuple(out[-(n - 1):]) if n > 1 else ()
    return {out[i + n - 1] for i in range(len(out) - n + 1) if tuple(out[i:i + n - 1]) == onek}


def gorunur(s):
    """Modelin özel işaretlerini okunur hale getirir: <|cite|>2<|/cite|> -> [2]; diğerleri silinir."""
    s = re.sub(r"<\|cite\|>(.*?)<\|/cite\|>", r" [\1]", s)
    s = re.sub(r"<\|cite\|>[^<]*$", "", s)        # yarım atıf: tamamlanınca görünür
    return re.sub(r"<\|[a-z_/]+\|>", "", s)


class Durum:
    def __init__(self, args):
        self.args = args
        self.ckpt_yolu = args.ckpt_yolu            # yüklenecek dosyanın tam yolu
        self.ckpt_dir = os.path.dirname(self.ckpt_yolu)
        self.device = args.device
        # GPU'da seçim çalışmasındaki gibi bfloat16 autocast; CPU'da float32
        self.amp = self.device == "cuda"
        self.model = None
        self.motor = getattr(args, "motor", "pytorch")
        self.dis_motor = None   # onnx ya da llamacpp
        self.tok = None
        self.tok_path = None
        self.bilgi = {}
        self.yuklu_ad = None
        self.yuklu_mtime = 0.0
        self.kilit = threading.Lock()

    def dosyalar(self):
        """Açılışta yüklenen dosya + aynı klasördeki bilinen checkpoint adları."""
        out, gorulen = [], set()
        adaylar = [os.path.basename(self.ckpt_yolu)] + CKPT_ADLARI
        for ad in adaylar:
            p = os.path.join(self.ckpt_dir, ad)
            if ad not in gorulen and os.path.exists(p):
                gorulen.add(ad)
                st = os.stat(p)
                out.append({"ad": ad, "mtime": st.st_mtime, "boyut_mb": round(st.st_size / 1e6, 1)})
        return out

    def _guvenli_oku(self, yol):
        """Eğitim dosyayı yazarken okumamak için: boyut/zaman sabitlenene kadar bekle, kopyala, yükle."""
        for deneme in range(6):
            try:
                st1 = os.stat(yol)
                if time.time() - st1.st_mtime < 5:
                    time.sleep(5)
                    continue
                fd, gecici = tempfile.mkstemp(suffix=".pt")
                os.close(fd)
                try:
                    shutil.copyfile(yol, gecici)
                    st2 = os.stat(yol)
                    if st2.st_mtime != st1.st_mtime or st2.st_size != st1.st_size:
                        time.sleep(3)
                        continue
                    ck = ckpt_yukle(gecici, map_location="cpu")
                    return ck, st1.st_mtime
                finally:
                    try:
                        os.remove(gecici)
                    except OSError:
                        pass
            except Exception as e:  # yarım yazılmış dosya vb.
                print(f"[uyarı] checkpoint okunamadı ({e}); tekrar deneniyor", flush=True)
                time.sleep(4)
        raise RuntimeError("Checkpoint birkaç denemede okunamadı (eğitim tam o anda yazıyor olabilir).")

    def _dogrudan_oku(self, yol):
        """Sabit (eğitimi bitmiş) dosyayı kopyalamadan okur; bellek eşlemeli yükleme daha hızlıdır."""
        try:
            ck = ckpt_yukle(yol, map_location="cpu", mmap=True)
        except Exception:
            ck = ckpt_yukle(yol, map_location="cpu")
        return ck, os.stat(yol).st_mtime

    def yukle(self, ad):
        yol = os.path.join(self.ckpt_dir, ad)
        if self.motor == "pytorch" and not os.path.exists(yol):
            raise FileNotFoundError(f"{yol} bulunamadı")
        t0 = time.time()
        if self.motor != "pytorch":
            return self._dis_yukle(t0)
        ck, mtime = self._guvenli_oku(yol) if self.args.guvenli_kopya else self._dogrudan_oku(yol)
        cfg_dict = dict(ck["model_config"])
        cfg_dict["grad_checkpoint"] = False
        izinli = set(GPTConfig.__dataclass_fields__)
        model = GPT(GPTConfig(**{k: v for k, v in cfg_dict.items() if k in izinli}))
        sd = ck["model"]
        # torch.compile ile kaydedilmişse anahtarların başında "_orig_mod." olur
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
        model.load_state_dict(sd)
        model.to(self.device).eval()

        tok_yolu = None
        for aday in [ck.get("tok_path"), (ck.get("config") or {}).get("tok_path"),
                     self.args.tok, "tokenizer/tilvar_48k.json"]:
            if aday and os.path.exists(os.path.join(ROOT, aday)):
                tok_yolu = os.path.join(ROOT, aday)
                break
        if tok_yolu is None:
            raise FileNotFoundError("Tokenizer bulunamadı; --tok ile yolunu ver.")
        if tok_yolu != self.tok_path:
            self.tok = Tokenizer.from_file(tok_yolu)
            self.tok_path = tok_yolu

        self.model = model
        self.yuklu_ad = ad
        self.yuklu_mtime = mtime
        adim = ck.get("step") or ck.get("iter_num")
        tokens = ck.get("tokens_seen") or ck.get("tokens")
        self.bilgi = {
            "ad": ad,
            "yol": os.path.relpath(yol, ROOT).replace("\\", "/"),
            "model": MODEL_ADI,
            "adim": adim,
            "token": tokens,
            "kayit_zamani": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)),
            "parametre_m": round(model.num_params() / 1e6, 1),
            "tokenizer": os.path.relpath(tok_yolu, ROOT).replace("\\", "/"),
            "aygit": self.device,
            "hassasiyet": "bfloat16 autocast" if self.amp else "float32",
            "yukleme_sn": round(time.time() - t0, 2),
            "varsayilan_mod": "sohbet",
            "varsayilan_sistem": VARSAYILAN_SISTEM,
            "onayarlar": ONAYARLAR,
        }
        del ck
        print(f"[yüklendi] {ad} adım {adim} ({self.bilgi['kayit_zamani']}) · {self.device} · "
              f"{self.bilgi['hassasiyet']} · {self.bilgi['yukleme_sn']} sn", flush=True)

    def _dis_yukle(self, t0):
        """ONNX Runtime ya da llama.cpp motoru: checkpoint okunmaz, ağırlıklar motorun kendi dosyasındadır."""
        if self.motor == "onnx":
            import onnx_motor
            yol = self.args.onnx if os.path.isabs(self.args.onnx) else os.path.join(ROOT, self.args.onnx)
            if self.dis_motor is None:
                self.dis_motor = onnx_motor.OnnxMotor(yol, self.args.threads)
            hassas = "float32 (ONNX Runtime)"
        else:
            import llama_motor
            yol = self.args.gguf if os.path.isabs(self.args.gguf) else os.path.join(ROOT, self.args.gguf)
            dll = self.args.llama_dll if os.path.isabs(self.args.llama_dll) else os.path.join(ROOT, self.args.llama_dll)
            if self.dis_motor is None:
                self.dis_motor = llama_motor.LlamaMotor(yol, dll, self.args.threads)
            hassas = "llama.cpp (" + os.path.basename(yol) + ")"
        if not os.path.exists(yol):
            raise FileNotFoundError(yol + " bulunamadı")
        tok_yolu = self.args.tok if os.path.isabs(self.args.tok) else os.path.join(ROOT, self.args.tok)
        if not os.path.exists(tok_yolu):
            raise FileNotFoundError("Tokenizer bulunamadı; --tok ile yolunu ver.")
        self.tok = Tokenizer.from_file(tok_yolu)
        self.tok_path = tok_yolu

        class _Cfg:
            block_size = self.dis_motor.block_size

        class _Model:
            cfg = _Cfg()

        self.model = _Model()          # yalnız cfg.block_size için; ağırlıklar dış motorda
        self.yuklu_ad = os.path.basename(yol)
        self.yuklu_mtime = os.stat(yol).st_mtime
        self.bilgi = {
            "ad": self.yuklu_ad,
            "yol": yol.replace("\\", "/"),
            "model": MODEL_ADI,
            "adim": None,
            "token": None,
            "kayit_zamani": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.yuklu_mtime)),
            "parametre_m": 182.9,
            "tokenizer": os.path.relpath(tok_yolu, ROOT).replace("\\", "/"),
            "aygit": "cpu",
            "hassasiyet": hassas,
            "motor": self.motor,
            "yukleme_sn": round(time.time() - t0, 2),
            "varsayilan_mod": "sohbet",
            "varsayilan_sistem": VARSAYILAN_SISTEM,
            "onayarlar": ONAYARLAR,
        }
        print(f"[yüklendi] {self.yuklu_ad} · cpu · {hassas} · {self.bilgi['yukleme_sn']} sn", flush=True)

    def gerekirse_yenile(self):
        """Seçili dosya yenilendiyse otomatik yeniden yükle."""
        if not self.yuklu_ad or self.motor != "pytorch":
            return
        yol = os.path.join(self.ckpt_dir, self.yuklu_ad)
        if os.path.exists(yol) and os.stat(yol).st_mtime > self.yuklu_mtime + 1:
            self.yukle(self.yuklu_ad)

    def _onbellek(self):
        """Seçili motora göre boş KV önbelleği (hepsi aynı ileri(ids) arayüzünü verir)."""
        if self.dis_motor is not None:
            return self.dis_motor.yeni_onbellek()
        return KVOnbellek(self.model)

    def _ileri(self, kv, ids):
        """KV önbellekten son konumun logitleri (1, vocab), float32."""
        if self.amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = kv.ileri(ids)
        else:
            lo = kv.ileri(ids)
        return lo.float()

    @staticmethod
    def _ornekle(lo, temp, top_k, top_p):
        """decode_grid.py ile aynı örnekleme: sıcaklık, top-k, top-p, sonra multinomial."""
        if temp <= 0:
            return int(lo.argmax())
        lo = lo / temp
        if top_k and top_k > 0:
            v, _ = torch.topk(lo, min(top_k, lo.size(-1)))
            lo[lo < v[-1]] = -float("inf")
        probs = F.softmax(lo, dim=-1)
        if top_p and top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cum = sp.cumsum(-1)
            sp[(cum - sp) > top_p] = 0
            if sp.sum() <= 0:
                sp[0] = 1.0
            probs = torch.zeros_like(probs).scatter_(-1, si, sp)
            probs = probs / probs.sum()
        return int(torch.multinomial(probs, 1).item())

    @torch.no_grad()
    def ham_uret(self, istem, max_tok, temp, top_k, top_p, rep, ngram=0, tohum=None):
        """Hazır istemden üretir; özel tokenlar metinde kalır. Araç çalıştırılmaz.
        Üretim kuralları sohbet() ile aynıdır (düşünme işareti yasağı, yalnız cevaba tekrar cezası ve n-gram)."""
        tok = self.tok
        ids = tok.encode(istem).ids or [1]
        bs = self.model.cfg.block_size
        if len(ids) >= bs:
            ids = ids[-(bs - 1):]
        max_tok = max(1, min(max_tok, bs - len(ids)))
        yield "istem", str(len(ids))
        if tohum is not None:
            torch.manual_seed(tohum)
        dusunuyor = THINK in ids and ids[::-1].index(THINK) < (ids[::-1].index(THINK_END) if THINK_END in ids else 10 ** 9)
        kv = self._onbellek()
        logits = self._ileri(kv, ids)
        kisim, onceki, uretilen = [], "", 0
        while uretilen < max_tok:
            lo = logits[0].clone()
            lo[THINK] = -float("inf")
            if not dusunuyor:
                lo[THINK_END] = -float("inf")
            if not dusunuyor and kisim and 6 not in kisim:
                if rep != 1.0:
                    prev = torch.tensor(sorted(set(kisim)), device=lo.device)
                    sel = lo[prev]
                    lo[prev] = torch.where(sel > 0, sel / rep, sel * rep)
                if ngram and ngram > 0:
                    yasak = yasak_ngram_tokenlari(kisim, ngram)
                    if yasak:
                        lo[torch.tensor(sorted(yasak), device=lo.device)] = -float("inf")
            if dusunuyor and len(kisim) >= DUSUNME_SINIRI:
                t = THINK_END
            else:
                t = self._ornekle(lo, temp, top_k, top_p)
            if t in STOP_IDS:
                if t == CALL_END:
                    # araç çağrısının kapanışı çağırana gider (sohbet sunucusu çağrıyı buradan tanır)
                    yield "parca", tok.decode([t], skip_special_tokens=False)
                break
            uretilen += 1
            if t == THINK_END:
                kisim, dusunuyor = [], False
                yield "parca", tok.decode([t], skip_special_tokens=False)
                onceki = ""
                logits = self._ileri(kv, [t])
                continue
            kisim.append(t)
            metin = tok.decode(kisim, skip_special_tokens=False)
            if not metin.endswith("\ufffd"):
                yeni, onceki = metin[len(onceki):], metin
                if yeni:
                    yield "parca", yeni
            logits = self._ileri(kv, [t])
        yield "sayim", str(uretilen)

    @torch.no_grad()
    def uret(self, prompt, max_tok, temp, top_k, top_p, rep):
        """Token token üretir; her adımda yeni eklenen metni verir."""
        model, tok = self.model, self.tok
        ids = tok.encode(prompt).ids
        if not ids:
            ids = [0]
        idx = torch.tensor([ids], device=self.device)
        onceki = tok.decode(ids)
        bs = model.cfg.block_size
        kv = self._onbellek()
        logits = self._ileri(kv, ids)
        for adim in range(max_tok):
            ctx = idx[:, -bs:]
            if adim:
                logits = self._ileri(kv, [int(idx[0, -1])])
            if rep != 1.0:
                prev = torch.unique(ctx[0])
                sel = logits[0, prev]
                logits[0, prev] = torch.where(sel > 0, sel / rep, sel * rep)
            if temp <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temp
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
            if nxt.item() == 0:  # belge sonu
                break
            metin = tok.decode(idx[0].tolist())
            # Yarım UTF-8 baytı varsa ("�") bir sonraki tokenı bekle
            if metin.endswith("\ufffd"):
                continue
            if metin.startswith(onceki):
                yeni = metin[len(onceki):]
            else:
                yeni = metin  # nadiren: çözümleme geri dönük değişti
            onceki = metin
            if yeni:
                yield yeni

    def sohbet_istemi(self, mesajlar, sistem, dusun, yer, arac_tanimi=None, devam=False):
        """Sohbeti SFT biçimine çevirir; pencereye sığmazsa en eski soru-cevap turunu düşürür.
        Mesajlarda "ham" alanı varsa içerik temizlenmeden yazılır (araç çağrısı / araç sonucu turları için).
        devam=True: son mesaj araç sonucudur, istem yine <|assistant|> ile biter."""
        ms = [dict(m) for m in mesajlar]
        if not ms or (ms[-1]["role"] != "user" and not (devam and ms[-1].get("ham"))):
            raise ValueError("son mesaj kullanıcıdan olmalı")

        def kur(ms):
            if not any("ham" in m for m in ms):
                return self.tok.encode(render([{"role": m["role"], "content": str(m["content"])} for m in ms],
                                              sistem or None, arac_tanimi or None, generate=True, dusun=dusun)).ids
            parts = []
            if sistem:
                parts.append("<|system|>" + clean(sistem) + "<|end|>")
            if arac_tanimi:
                parts.append("<|tools|>" + json.dumps(arac_tanimi, ensure_ascii=False) + "<|/tools|>")
            for m in ms:
                if m.get("ham"):
                    parts.append(m["ham"])
                else:
                    parts.append(f"<|{m['role']}|>" + clean(str(m["content"])) + "<|end|>")
            parts.append("<|assistant|>" + ("<|think|>" if dusun else ""))
            return self.tok.encode("<|bos|>" + "\n".join(parts)).ids

        while True:
            ids = kur(ms)
            if len(ids) + yer <= self.model.cfg.block_size:
                return ids
            if len(ms) < 3:
                raise ValueError("mesaj çok uzun")
            ms = ms[2:] if ms[0]["role"] == "user" else ms[1:]
            while len(ms) >= 3 and ms[0]["role"] != "user":
                ms = ms[1:]

    @torch.no_grad()
    def sohbet(self, mesajlar, sistem, dusun, max_tok, temp, top_k, top_p, rep, arac=False, ngram=0,
               istemci_araclari=None, devam=False, tohum=None, istemci_tanimlari=None):
        """(tür, metin) çiftleri verir; tür "dusunce", "parca", "arac" ya da "istemci_arac".
        Kapalı modda <|think|> üretimi yasaktır.
        arac=True: model bir aracı çağırınca (<|/tool_call|>) çağrı çalıştırılır, sonuç eklenir ve model devam eder.
        istemci_araclari: istemcinin tanımladığı araç adları; model bunlardan birini (ya da bilinmeyen bir aracı)
        çağırırsa çalıştırılmaz, "istemci_arac" olarak döndürülür ve üretim durur.
        Üretim kuralları v1 seçim çalışmasındaki decode_grid.py ile aynıdır."""
        tok = self.tok
        istemci_araclari = set(istemci_araclari or ())
        istemci_araclari_tanim = list(istemci_tanimlari or [])
        max_tok = min(max_tok, self.model.cfg.block_size // 2)
        tanim = None
        if arac or istemci_araclari:
            tanim = araclar.ozellikler() if arac else []
            for t in (istemci_araclari_tanim or []):
                tanim.append(t)
        arac_var = bool(arac or istemci_araclari)
        ek = (DUSUNME_SINIRI if dusun else 0) + (700 if arac_var else 0)
        try:
            idx = self.sohbet_istemi(mesajlar, sistem, dusun, max_tok + ek, tanim, devam)
        except ValueError:
            # araç tanımı (~550 token) + düşünme + araç sonucu payı + istenen cevap 2048'e sığmıyor: cevap payını küçült
            idx = self.sohbet_istemi(mesajlar, sistem, dusun, min(max_tok, 300) + ek, tanim, devam)
        max_tok = max(1, min(max_tok, self.model.cfg.block_size - len(idx) - ek))
        yield "istem", str(len(idx))
        idx = torch.tensor([idx], device=self.device)
        if tohum is not None:
            torch.manual_seed(tohum)
        kisim, onceki, dusunuyor, kalan, cagri = [], "", dusun, max_tok, 0
        uretilen = 0
        kv = self._onbellek()
        logits = self._ileri(kv, idx[0].tolist())
        beslenen = idx.size(1)
        while kalan > 0:
            if idx.size(1) > beslenen:
                logits = self._ileri(kv, idx[0, beslenen:].tolist())
                beslenen = idx.size(1)
            lo = logits[0].clone()
            lo[THINK] = -float("inf")
            if not dusunuyor:
                lo[THINK_END] = -float("inf")
            if not dusunuyor and kisim and 6 not in kisim:
                # yalnız üretilen cevaba; isteme ve düşünme bölümüne (rakamlar haklı olarak tekrarlanır) dokunulmaz
                if rep != 1.0:
                    prev = torch.tensor(sorted(set(kisim)), device=self.device)
                    sel = lo[prev]
                    lo[prev] = torch.where(sel > 0, sel / rep, sel * rep)
                if ngram and ngram > 0:
                    yasak = yasak_ngram_tokenlari(kisim, ngram)
                    if yasak:
                        lo[torch.tensor(sorted(yasak), device=self.device)] = -float("inf")
            if dusunuyor and len(kisim) >= DUSUNME_SINIRI:
                t = THINK_END
            else:
                t = self._ornekle(lo, temp, top_k, top_p)
            if t == CALL_END and arac_var and cagri < 3 and 6 in kisim:
                # Araç çağrısı: çalıştır, sonucu ekle, model aynı cevabı sürdürsün
                metin = tok.decode(kisim[kisim.index(6) + 1:], skip_special_tokens=False)
                try:
                    c = json.loads(metin)
                    if not isinstance(c, dict):
                        raise ValueError("çağrı nesne değil")
                except ValueError as e:
                    c = {"ham": metin}
                ad = c.get("name")
                if istemci_araclari and (ad in istemci_araclari or not araclar.bilinen(ad)):
                    yield "istemci_arac", json.dumps({"cagri": c, "uretilen": uretilen}, ensure_ascii=False)
                    return
                if not arac:
                    sonuc = json.dumps({"error": "unknown tool: " + str(ad)}, ensure_ascii=False)
                else:
                    try:
                        sonuc = araclar.calistir(ad, c.get("arguments") or {})
                    except Exception as e:  # araç hatası sohbeti düşürmesin
                        sonuc = json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)
                cagri += 1
                yield "arac", json.dumps({"cagri": c, "sonuc": sonuc[:1500]}, ensure_ascii=False)
                ek_ids = tok.encode("<|/tool_call|>\n<|tool_result|>" + sonuc + "<|/tool_result|>\n<|assistant|>").ids
                if idx.size(1) + len(ek_ids) + 50 > self.model.cfg.block_size:
                    yield "parca", "[Araç sonucu pencereye sığmadı.]"
                    break
                idx = torch.cat([idx, torch.tensor([ek_ids], device=self.device)], dim=1)
                logits = self._ileri(kv, ek_ids)
                beslenen = idx.size(1)
                kisim, onceki = [], ""
                continue
            if t in STOP_IDS:
                break
            idx = torch.cat([idx, torch.tensor([[t]], device=self.device)], dim=1)
            uretilen += 1
            if t == THINK_END:
                kisim, onceki, dusunuyor = [], "", False
                continue
            kisim.append(t)
            kalan -= not dusunuyor
            if 6 in kisim:                       # çağrı yazılıyor: bitince gösterilir
                continue
            metin = gorunur(tok.decode(kisim, skip_special_tokens=False))
            if metin.endswith("\ufffd"):
                continue
            yeni, onceki = metin[len(onceki):], metin
            if yeni:
                yield ("dusunce" if dusunuyor else "parca"), yeni
        yield "sayim", str(uretilen)


SAYFA = r"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tilvar</title>
<style>
/* cayadev.com ile aynı dil: koyu zemin, ince çizgiler, tek kırmızı vurgu, eğik kesimli ana buton */
:root{--bg:#0d0d0f;--yan:#111114;--kart:#151518;--alan:#18181c;--cizgi:#232328;--cizgi2:#3a3a42;--yazi:#ececee;--metin:#dcdce0;--soluk:#a1a1aa;--soluk2:#85858f;--kirmizi:#dc2626;--kirmizi2:#ef4444;--yan-w:264px;--ayar-w:320px}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--metin);font:15px/1.6 'Segoe UI',system-ui,-apple-system,sans-serif;overflow:hidden}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer}
:where(a,button,input,select,textarea,summary):focus-visible{outline:2px solid #fff;outline-offset:2px}
.gizli{display:none!important}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
svg{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round;flex:none}

.uygulama{display:flex;height:100dvh}

/* ---- sol kenar: sohbet listesi ---- */
.yan{width:var(--yan-w);flex:none;background:var(--yan);border-right:1px solid var(--cizgi);display:flex;flex-direction:column;min-height:0}
.yan-ust{display:flex;align-items:center;justify-content:space-between;padding:16px 16px 12px}
.marka{font-weight:700;font-size:17px;color:#fff;letter-spacing:-.01em;display:flex;align-items:baseline;gap:7px}
.marka small{font-weight:500;font-size:12px;color:var(--soluk2)}
.marka i{font-style:normal;color:var(--kirmizi)}
.yeni-btn{margin:0 12px 10px;display:flex;align-items:center;gap:8px;padding:9px 12px;background:transparent;border:1px solid var(--cizgi2);border-radius:4px;color:#fff;font-size:14px;text-align:left}
.yeni-btn:hover{border-color:#fff}
.yeni-btn svg{width:16px;height:16px}
.liste{flex:1;overflow-y:auto;padding:4px 8px;min-height:0}
.liste-baslik{font-size:12px;color:var(--soluk2);padding:6px 8px 4px}
.sohbet-oge{display:flex;align-items:center;border-radius:4px;position:relative}
.sohbet-oge:hover{background:#18181c}
.sohbet-oge.aktif{background:#1c1c21}
.sohbet-oge.aktif::before{content:"";position:absolute;left:0;top:7px;bottom:7px;width:2px;background:var(--kirmizi)}
.sohbet-ad{flex:1;min-width:0;background:none;border:0;text-align:left;padding:8px 6px 8px 12px;color:var(--metin);font-size:14px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sohbet-oge.aktif .sohbet-ad{color:#fff}
.oge-arac{display:flex;opacity:0;padding-right:4px}
.sohbet-oge:hover .oge-arac,.sohbet-oge:focus-within .oge-arac,.sohbet-oge.aktif .oge-arac{opacity:1}
.oge-arac button{background:none;border:0;color:var(--soluk);padding:5px;border-radius:3px;display:flex}
.oge-arac button:hover{color:#fff;background:#26262c}
.oge-arac svg{width:15px;height:15px}
.ad-duzenle{flex:1;min-width:0;margin:3px 6px;background:var(--bg);border:1px solid var(--cizgi2);border-radius:3px;padding:4px 6px;font-size:14px}
.yan .yan-kapat{display:none}
.yan-alt{border-top:1px solid var(--cizgi);padding:10px 16px;font-size:12px;color:var(--soluk2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* ---- ana alan ---- */
.ana{flex:1;display:flex;flex-direction:column;min-width:0;min-height:0}
.ust{height:54px;flex:none;display:flex;align-items:center;gap:10px;padding:0 18px;border-bottom:1px solid var(--cizgi)}
.ust-baslik{flex:1;min-width:0;font-size:14px;color:var(--yazi);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ikon-btn{background:none;border:0;color:var(--soluk);padding:7px;border-radius:4px;display:inline-flex;align-items:center;gap:6px}
.ikon-btn:hover{color:#fff;background:#1a1a1e}
#menuBtn{display:none}
.onayar-kucuk{display:flex;align-items:center;gap:6px;font-size:13px;color:var(--soluk)}
.onayar-kucuk select{background:transparent;border:1px solid var(--cizgi);border-radius:4px;padding:4px 8px;font-size:13px;color:var(--metin)}
.onayar-kucuk select:hover{border-color:var(--cizgi2)}
select option{background:#151518}
.ayar-btn{font-size:13px}
.ayar-btn[aria-expanded=true]{color:#fff;background:#1a1a1e}

.akis{flex:1;overflow-y:auto;min-height:0;scroll-behavior:auto}
.akis-ic{max-width:780px;margin:0 auto;padding:28px 24px 16px}

/* boş durum */
.bos{min-height:calc(100dvh - 54px - 150px);display:flex;flex-direction:column;justify-content:center;padding-bottom:24px}
.bos h2{font-size:28px;line-height:1.2;margin:0 0 8px;color:#fff;letter-spacing:-.02em;font-weight:700}
.bos h2 i{font-style:normal;color:var(--kirmizi)}
.bos p{margin:0 0 26px;color:var(--soluk)}
.ornekler{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.ornekler button{text-align:left;background:transparent;border:1px solid var(--cizgi);border-radius:6px;padding:12px 14px;color:var(--metin);font-size:14px;line-height:1.45}
.ornekler button:hover{border-color:var(--cizgi2);background:#121215;color:#fff}
.ornekler button small{display:block;color:var(--soluk2);font-size:12px;margin-bottom:2px}

/* mesajlar */
.mesaj{margin:0 0 22px}
.mesaj.user{display:flex;flex-direction:column;align-items:flex-end}
.mesaj.user .govde{background:var(--alan);border:1px solid var(--cizgi);border-radius:10px 10px 2px 10px;padding:9px 14px;max-width:82%;white-space:pre-wrap;overflow-wrap:anywhere;color:var(--yazi)}
.mesaj.assistant .kim{font-size:12.5px;font-weight:600;color:var(--soluk);margin-bottom:4px;display:flex;align-items:center;gap:6px}
.mesaj.assistant .kim::before{content:"";width:7px;height:7px;background:var(--kirmizi);display:inline-block}
.mesaj.assistant .govde{overflow-wrap:anywhere}
.mesaj.assistant.akiyor .govde::after{content:"";display:inline-block;width:7px;height:15px;background:var(--soluk);margin-left:3px;vertical-align:-2px}
.eylemler{display:flex;gap:2px;margin-top:4px;min-height:26px}
.mesaj.user .eylemler{justify-content:flex-end}
.eylem{background:none;border:0;color:var(--soluk2);font-size:12.5px;padding:3px 7px;border-radius:3px;display:inline-flex;align-items:center;gap:5px}
.eylem:hover{color:#fff;background:#1a1a1e}
.eylem svg{width:14px;height:14px}
@media (hover:hover){.mesaj .eylemler{opacity:0}.mesaj:hover .eylemler,.mesaj:focus-within .eylemler,.mesaj.son .eylemler{opacity:1}}

/* markdown */
.md>:first-child{margin-top:0}.md>:last-child{margin-bottom:0}
.md p{margin:0 0 10px}
.md ul,.md ol{margin:0 0 10px;padding-left:24px}
.md li{margin:2px 0}
.md strong{color:#fff;font-weight:600}
.md code{font-family:Consolas,'Cascadia Code',ui-monospace,monospace;font-size:.9em;background:#1c1c21;border:1px solid var(--cizgi);border-radius:3px;padding:1px 5px}
.md pre{margin:0 0 12px;background:#0a0a0c;border:1px solid var(--cizgi);border-radius:6px;padding:12px 14px;overflow-x:auto}
.md pre code{background:none;border:0;padding:0;font-size:13px;line-height:1.55}
.md h3,.md h4{margin:14px 0 6px;color:#fff;font-size:16px}
.md blockquote{margin:0 0 10px;padding-left:12px;border-left:2px solid var(--cizgi2);color:var(--soluk)}
sup.atif{color:var(--kirmizi2);font-size:11px;font-weight:600;margin:0 1px}

details.dusunce{margin:0 0 8px;font-size:13px;color:var(--soluk)}
details.dusunce summary{cursor:pointer;color:var(--soluk)}
details.dusunce .dusunce-metin{white-space:pre-wrap;margin-top:6px;padding:6px 0 6px 12px;border-left:2px solid var(--cizgi2)}
.araclar{display:flex;flex-direction:column;gap:4px;margin:0 0 8px}
details.arac{font-size:13px;color:var(--soluk)}
details.arac summary{cursor:pointer;list-style:none;display:inline-flex;align-items:baseline;gap:6px;font-family:Consolas,'Cascadia Code',ui-monospace,monospace;font-size:12.5px}
details.arac summary::-webkit-details-marker{display:none}
details.arac summary::before{content:"";width:6px;height:6px;border:1px solid var(--soluk2);display:inline-block;flex:none;position:relative;top:-1px}
details.arac summary .arac-ad{color:var(--metin)}
details.arac .arac-sonuc{white-space:pre-wrap;margin:6px 0 2px 12px;padding-left:12px;border-left:2px solid var(--cizgi2);font-size:12.5px;max-height:220px;overflow:auto}
.kaynak{margin:2px 0}
.getirme-kaynak{margin:6px 0 0;font-size:12px;color:var(--soluk2);line-height:1.5}
.getirme-kaynak a{color:var(--soluk);text-decoration:none}
.getirme-kaynak a:hover{text-decoration:underline}
.kaynak b{color:var(--metin);font-weight:600}
.hata-satir{color:#f87171;font-size:13px;margin-top:4px}

/* tamamlama modu */
.tamamlama{white-space:pre-wrap;overflow-wrap:anywhere;font-size:15.5px;line-height:1.7}
.tamamlama .istem{color:var(--soluk)}
.mod-not{font-size:13px;color:var(--soluk);margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid var(--cizgi)}

/* ---- yazma alanı ---- */
.yazma{flex:none;padding:8px 24px 14px}
.yazma-ic{max-width:780px;margin:0 auto}
.duzenle-not{display:flex;justify-content:space-between;align-items:center;font-size:12.5px;color:var(--soluk);padding:0 4px 6px}
.duzenle-not button{background:none;border:0;color:var(--soluk);font-size:12.5px;text-decoration:underline}
.kutu{display:flex;align-items:flex-end;gap:8px;background:var(--kart);border:1px solid var(--cizgi2);border-radius:8px;padding:7px 7px 7px 14px}
.kutu:focus-within{border-color:#5a5a64}
#istem{flex:1;min-width:0;background:none;border:0;outline:none;resize:none;padding:7px 0;line-height:1.5;max-height:200px;overflow-y:auto;color:var(--yazi)}
#istem:focus-visible{outline:none}
#istem::placeholder{color:var(--soluk2)}
.gonder{flex:none;height:36px;min-width:84px;padding:0 22px 0 16px;border:0;background:var(--kirmizi);color:#fff;font-weight:600;font-size:14px;clip-path:polygon(0 0,100% 0,calc(100% - 10px) 100%,0 100%)}
.gonder:hover{background:var(--kirmizi2)}
.gonder:disabled{opacity:.45;cursor:default}
.durdur{flex:none;height:36px;padding:0 14px;background:transparent;border:1px solid var(--cizgi2);border-radius:4px;color:#fff;font-size:14px;display:inline-flex;align-items:center;gap:7px}
.durdur:hover{border-color:#fff}
.durdur svg{width:12px;height:12px;fill:currentColor;stroke:none}
.alt-not{display:flex;justify-content:space-between;gap:12px;font-size:12px;color:var(--soluk2);padding:6px 4px 0;min-height:22px}
#durum{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* ---- ayarlar paneli ---- */
.ayar{width:0;flex:none;overflow:hidden;background:var(--yan);border-left:1px solid transparent;transition:width .16s ease}
.ayar.acik{width:var(--ayar-w);border-left-color:var(--cizgi)}
.ayar-ic{width:var(--ayar-w);height:100%;display:flex;flex-direction:column}
.ayar-ust{height:54px;flex:none;display:flex;align-items:center;justify-content:space-between;padding:0 10px 0 18px;border-bottom:1px solid var(--cizgi);color:#fff;font-weight:600;font-size:15px}
.ayar-govde{flex:1;overflow-y:auto;padding:6px 18px 24px}
.ayar-bolum{padding:14px 0;border-bottom:1px solid var(--cizgi)}
.ayar-bolum:last-child{border-bottom:0}
.ayar-bolum h3{margin:0 0 10px;font-size:12px;font-weight:600;color:var(--soluk2);letter-spacing:.02em}
.alan{display:flex;flex-direction:column;gap:5px;font-size:13px;color:var(--soluk);margin-bottom:10px}
.alan:last-child{margin-bottom:0}
.alan input,.alan select,.alan textarea{background:var(--bg);border:1px solid var(--cizgi);border-radius:4px;padding:7px 9px;color:var(--yazi);font-size:14px;width:100%}
.alan input:focus,.alan select:focus,.alan textarea:focus{border-color:var(--cizgi2)}
.alan textarea{resize:vertical;min-height:76px;line-height:1.5}
.izgara{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.izgara .alan{margin-bottom:0}
label.kutu-secim{display:flex;align-items:flex-start;gap:10px;font-size:14px;color:var(--metin);margin-bottom:10px;cursor:pointer}
label.kutu-secim:last-child{margin-bottom:0}
label.kutu-secim input{margin:4px 0 0;accent-color:var(--kirmizi);width:15px;height:15px;flex:none}
label.kutu-secim small{display:block;color:var(--soluk2);font-size:12px}
.ipucu{font-size:12px;color:var(--soluk2);margin:8px 0 0}
.sifirla{background:none;border:1px solid var(--cizgi2);border-radius:4px;color:var(--metin);font-size:13px;padding:6px 10px;margin-top:12px}
.sifirla:hover{border-color:#fff;color:#fff}
#bilgi{font-size:12px;color:var(--soluk2);word-break:break-word;line-height:1.5}
.perde{display:none}

/* ---- telefon ---- */
@media (max-width:860px){
 .yan{position:fixed;inset:0 auto 0 0;z-index:30;transform:translateX(-100%);transition:transform .16s ease;width:min(84vw,300px)}
 body.yan-acik .yan{transform:none}
 .ayar{position:fixed;inset:0 0 0 auto;z-index:30;border-left:1px solid var(--cizgi)}
 .ayar.acik{width:min(92vw,340px)}
 .ayar-ic{width:min(92vw,340px)}
 .perde{display:block;position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:20}
 .perde.gizli{display:none}
 #menuBtn{display:inline-flex}
 .yan .yan-kapat{display:inline-flex}
 .ust{padding:0 8px}
 .akis-ic{padding:20px 16px 12px}
 .yazma{padding:6px 12px 10px}
 .ornekler{grid-template-columns:1fr}
 .bos h2{font-size:24px}
 .klavye-not{display:none}
 .mesaj.user .govde{max-width:90%}
 .oge-arac{opacity:1}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style></head><body>
<div class="uygulama">
 <aside class="yan" id="yan" aria-label="Sohbetler">
  <div class="yan-ust"><div class="marka">Tilvar<small>v1</small><i>.</i></div><button class="ikon-btn yan-kapat" id="yanKapat" aria-label="Sohbet listesini kapat"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg></button></div>
  <button class="yeni-btn" id="yeni"><svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>Yeni sohbet</button>
  <nav class="liste" id="liste" aria-label="Sohbet listesi"></nav>
  <div class="yan-alt" id="yanAlt">Yerel model · yalnızca bu bilgisayar</div>
 </aside>

 <main class="ana">
  <header class="ust">
   <button class="ikon-btn" id="menuBtn" aria-label="Sohbetleri aç" aria-controls="yan"><svg viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></svg></button>
   <div class="ust-baslik" id="baslik">Yeni sohbet</div>
   <label class="onayar-kucuk"><span class="klavye-not">Önayar</span><select id="onayar" title="Dengeli: açgözlü üretim, en doğru cevaplar. Yaratıcı: daha çeşitli ama bilgi uydurabilir." aria-label="Önayar"><option value="dengeli" selected>Dengeli</option><option value="yaratici">Yaratıcı</option><option value="ozel">Özel</option></select></label>
   <button class="ikon-btn ayar-btn" id="ayarBtn" aria-expanded="false" aria-controls="ayar"><svg viewBox="0 0 24 24"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/></svg><span class="klavye-not">Ayarlar</span></button>
  </header>

  <div class="akis" id="akis"><div class="akis-ic" id="cikti"></div></div>

  <div class="yazma">
   <div class="yazma-ic">
    <div class="duzenle-not gizli" id="duzenleNot"><span>Mesajı düzenliyorsun; gönderince sonraki cevaplar yenilenir.</span><button id="duzenleVazgec" type="button">Vazgeç</button></div>
    <div class="kutu">
     <textarea id="istem" rows="1" placeholder="Tilvar'a bir şey sor… " aria-label="Mesaj"></textarea>
     <button class="gonder" id="uret">Gönder</button>
     <button class="durdur gizli" id="dur" disabled><svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12"/></svg>Durdur</button>
    </div>
    <div class="alt-not"><span class="klavye-not">Enter gönderir · Shift+Enter yeni satır</span><span id="durum" role="status"></span></div>
   </div>
  </div>
 </main>

 <aside class="ayar" id="ayar" aria-label="Ayarlar">
  <div class="ayar-ic">
   <div class="ayar-ust"><span>Ayarlar</span><button class="ikon-btn" id="ayarKapat" aria-label="Ayarları kapat"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg></button></div>
   <div class="ayar-govde">
    <div class="ayar-bolum">
     <h3>SOHBET</h3>
     <label class="alan">Mod<select id="mod"><option value="sohbet" selected>Sohbet</option><option value="metin">Metin tamamlama</option></select></label>
     <label class="kutu-secim" id="aracKutu" title="Hesap, tarih, birim ve çevrimdışı Vikipedi araması"><input id="arac" type="checkbox" checked><span>Araçlar<small>Hesap, tarih, birim ve belge araması</small></span></label>
      <label class="kutu-secim" id="araKutu" title="Bilgi sorularında yerel Vikipedi'den ilgili pasajlar bulunup cevaba eklenir"><input id="ara" type="checkbox" checked><span>Bilgi sorularında önce ara<small>İlgili belge bulunursa cevap ona göre verilir</small></span></label>
     <label class="kutu-secim" id="dusunKutu"><input id="dusun" type="checkbox"><span>Düşün<small>Cevaptan önce düşünme adımları üretir</small></span></label>
    </div>
    <div class="ayar-bolum" id="ekler">
     <h3>BAĞLAM</h3>
     <label class="alan">Sistem istemi (deneysel)<textarea id="sistem" rows="2">Sen CaYaDev Tilvar'sın.</textarea><span class="ipucu">Deneysel: model bu talimata henüz tam uymayabilir.</span></label>
     <label class="alan">Hakkımda notlar<textarea id="notlar" placeholder="Ör. Adım Ali. Kedimin adı Pamuk. İzmir'de yaşıyorum."></textarea><span class="ipucu">Sohbet boyunca hatırlanır.</span></label>
     <label class="alan">Belge<textarea id="belge" placeholder="Metni buraya yapıştır"></textarea><span class="ipucu">Sorular bu metne göre cevaplanır (~1000 kelimeye kadar).</span></label>
    </div>
    <div class="ayar-bolum">
     <h3>ÜRETİM</h3>
     <div class="izgara">
      <label class="alan">Token<input id="tok" type="number" value="320" min="1" max="2000"></label>
      <label class="alan">Sıcaklık<input id="temp" type="number" value="0" step="0.05" min="0" max="2"></label>
      <label class="alan">top-k<input id="topk" type="number" value="0" min="0" max="1000"></label>
      <label class="alan">top-p<input id="topp" type="number" value="1" step="0.01" min="0" max="1"></label>
      <label class="alan">Tekrar cezası<input id="rep" type="number" value="1.1" step="0.05" min="1" max="2"></label>
      <label class="alan" title="Aynı n tokenlık dizinin tekrar üretilmesini yasaklar (0 = kapalı)">N-gram yasağı<input id="ngram" type="number" value="4" min="0" max="10"></label>
     </div>
     <p class="ipucu" id="onayarNot">Yaratıcı önayar daha çeşitli yazar ama bilgi ve hesap hataları yapabilir.</p>
     <button class="sifirla" id="sifirla" type="button">Dengeli ayarlara dön</button>
    </div>
    <div class="ayar-bolum">
     <h3>MODEL</h3>
     <label class="alan">Checkpoint<select id="ckpt"></select></label>
     <div id="bilgi">yükleniyor…</div>
    </div>
   </div>
  </div>
 </aside>
</div>
<div class="perde gizli" id="perde"></div>
<script>
const $=id=>document.getElementById(id);
let ctrl=null;

/* ---------- model bilgisi ---------- */
async function bilgi(){try{const r=await fetch('/api/bilgi');const j=await r.json();
 const b=j.bilgi||{};$('bilgi').textContent=b.ad?`${b.yol||b.ad} · adım ${b.adim??'?'}${b.token?` · ${(b.token/1e9).toFixed(3)} milyar token`:''} · kayıt ${b.kayit_zamani} · ${b.parametre_m} M parametre · ${b.aygit}${b.hassasiyet?` (${b.hassasiyet})`:''}`:(j.hata||'checkpoint yok');
 if(b.parametre_m)$('yanAlt').textContent=`Yerel model · ${b.parametre_m} M parametre · ${b.aygit||''}`;
 const s=$('ckpt'),secili=s.value||b.ad;s.innerHTML='';(j.dosyalar||[]).forEach(d=>{const o=document.createElement('option');o.value=d.ad;o.textContent=d.ad;if(d.ad===secili)o.selected=true;s.appendChild(o)});}catch(e){$('bilgi').textContent='Sunucuya ulaşılamadı'}}

/* ---------- kayıt: sohbetler ve ayarlar ---------- */
const ANAHTAR='tilvar_v1_sohbetler',ESKI='tilvar_v1_durum',AYAR_ANAHTAR='tilvar_v1_ayarlar';
const yeniId=()=>Date.now().toString(36)+Math.random().toString(36).slice(2,7);
let veri={aktif:null,sohbetler:[]};
let ayar={sistem:"Sen CaYaDev Tilvar'sın.",notlar:'',belge:'',onayar:'dengeli',ayar:null,arac:true,ara:true,dusun:false,mod:'sohbet'};
function oku(k){try{return JSON.parse(localStorage.getItem(k)||'null')}catch(e){return null}}
function yukle(){
 const v=oku(ANAHTAR);
 if(v&&Array.isArray(v.sohbetler)){veri=v}
 else{ // eski tek sohbetli kaydı taşı
  const e=oku(ESKI);
  if(e&&Array.isArray(e.gecmis)&&e.gecmis.length){const s={id:yeniId(),baslik:'',mesajlar:e.gecmis,zaman:Date.now()};veri.sohbetler.push(s);veri.aktif=s.id}
  if(e){for(const k of ['sistem','notlar','belge','onayar'])if(typeof e[k]==='string'&&e[k])ayar[k]=e[k];if(e.ayar)ayar.ayar=e.ayar;if(e.dusun)ayar.dusun=true}
 }
 const a=oku(AYAR_ANAHTAR);if(a&&typeof a==='object')Object.assign(ayar,a);
 if(!veri.sohbetler.some(s=>s.id===veri.aktif)){if(veri.sohbetler.length)veri.aktif=veri.sohbetler[0].id;else yeniSohbet(false)}
}
function sakla(){try{localStorage.setItem(ANAHTAR,JSON.stringify(veri))}catch(e){}}
function ayarSakla(){try{localStorage.setItem(AYAR_ANAHTAR,JSON.stringify(ayar))}catch(e){}}
const aktif=()=>veri.sohbetler.find(s=>s.id===veri.aktif);
const gecmis=()=>{const s=aktif();return s?s.mesajlar:[]};
function yeniSohbet(kaydet=true){const s={id:yeniId(),baslik:'',mesajlar:[],zaman:Date.now()};veri.sohbetler.unshift(s);veri.aktif=s.id;if(kaydet)sakla();return s}
function baslikUret(s){if(s.baslik)return s.baslik;const u=s.mesajlar.find(m=>m.role==='user');if(!u)return 'Yeni sohbet';const t=u.content.trim().replace(/\s+/g,' ');return t.length>42?t.slice(0,42)+'…':t}

/* ---------- önayarlar ---------- */
const ON={dengeli:{temp:0,top_k:0,top_p:1,rep:1.1,ngram:4,max_tok:320},yaratici:{temp:0.3,top_k:40,top_p:0.9,rep:1.1,ngram:4,max_tok:320}};
function onayarUygula(ad){const o=ON[ad];if(!o)return;$('temp').value=o.temp;$('topk').value=o.top_k;$('topp').value=o.top_p;$('rep').value=o.rep;$('ngram').value=o.ngram;$('tok').value=o.max_tok;notGoster()}
function notGoster(){$('onayarNot').classList.toggle('gizli',$('onayar').value!=='yaratici')}
function ayarlariTopla(){ayar.sistem=$('sistem').value;ayar.notlar=$('notlar').value;ayar.belge=$('belge').value;ayar.onayar=$('onayar').value;
 ayar.ayar={tok:$('tok').value,temp:$('temp').value,topk:$('topk').value,topp:$('topp').value,rep:$('rep').value,ngram:$('ngram').value};
 ayar.arac=$('arac').checked;ayar.ara=$('ara').checked;ayar.dusun=$('dusun').checked;ayar.mod=$('mod').value;ayarSakla()}
function ayarlariYerlestir(){
 $('sistem').value=ayar.sistem||"Sen CaYaDev Tilvar'sın.";$('notlar').value=ayar.notlar||'';$('belge').value=ayar.belge||'';
 $('onayar').value=['dengeli','yaratici','ozel'].includes(ayar.onayar)?ayar.onayar:'dengeli';
 if(ayar.ayar){const a=ayar.ayar;for(const [k,id] of [['tok','tok'],['temp','temp'],['topk','topk'],['topp','topp'],['rep','rep'],['ngram','ngram']])if(a[k]!==undefined&&a[k]!==null&&a[k]!=='')$(id).value=a[k]}
 else onayarUygula($('onayar').value);
 $('arac').checked=ayar.arac!==false;$('ara').checked=ayar.ara!==false;$('dusun').checked=!!ayar.dusun;
 $('mod').value=ayar.mod==='metin'?'metin':'sohbet';notGoster()}

/* ---------- markdown (güvenli: önce kaçış, sonra biçim) ---------- */
function kacis(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;')}
function satirIci(s){
 const kodlar=[];
 s=s.replace(/`([^`\n]+)`/g,(m,k)=>{kodlar.push(k);return '\u0000'+(kodlar.length-1)+'\u0000'});
 s=s.replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>');
 s=s.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g,'$1<em>$2</em>');
 s=s.replace(/(^|\s)\[(\d{1,2})\]/g,'$1<sup class="atif">[$2]</sup>');
 return s.replace(/\u0000(\d+)\u0000/g,(m,i)=>'<code>'+kodlar[+i]+'</code>');
}
function md(metin){
 const satirlar=kacis(metin||'').replace(/\r/g,'').split('\n');
 let h='',p=[],liste=null,kod=null;
 const pBitir=()=>{if(p.length){h+='<p>'+p.map(satirIci).join('<br>')+'</p>';p=[]}};
 const lBitir=()=>{if(liste){h+='</'+liste+'>';liste=null}};
 for(const s of satirlar){
  if(kod!==null){if(/^\s*```/.test(s)){h+='<pre><code>'+kod.join('\n')+'</code></pre>';kod=null}else kod.push(s);continue}
  if(/^\s*```/.test(s)){pBitir();lBitir();kod=[];continue}
  const b=s.match(/^\s*[-*•]\s+(.*)$/),n=s.match(/^\s*\d+[.)]\s+(.*)$/);
  if(b||n){pBitir();const t=b?'ul':'ol';if(liste!==t){lBitir();h+='<'+t+'>';liste=t}h+='<li>'+satirIci((b||n)[1])+'</li>';continue}
  lBitir();
  if(!s.trim()){pBitir();continue}
  const hd=s.match(/^\s*#{1,4}\s+(.*)$/);if(hd){pBitir();h+='<h3>'+satirIci(hd[1])+'</h3>';continue}
  const q=s.match(/^\s*&gt;\s?(.*)$/);if(q){pBitir();h+='<blockquote>'+satirIci(q[1])+'</blockquote>';continue}
  p.push(s);
 }
 if(kod!==null)h+='<pre><code>'+kod.join('\n')+'</code></pre>';
 pBitir();lBitir();return h;
}

/* ---------- araç satırları ---------- */
const ARAC_ADI={calc:'hesap',hesapla:'hesap',date_diff:'tarih farkı',weekday:'haftanın günü',date_add:'tarih ekle',unit_convert:'birim çevir',search_docs:'belge arama'};
function aracOzeti(a){
 const c=a.cagri||{},ad=c.name||'?';
 let arg=c.arguments;if(typeof arg==='string'){try{arg=JSON.parse(arg)}catch(e){}}
 const argMetin=arg&&typeof arg==='object'?Object.values(arg).map(v=>typeof v==='string'?v:JSON.stringify(v)).join(', '):(arg??'');
 let sonuc=String(a.sonuc??''),sonucMetin='',kaynaklar=[];
 if(sonuc.includes('<|source|>')){
  const re=/<\|source\|>\s*(\[\d+\])\s*([^\n]*?)(?:\s·\s([^\n]*))?\n([\s\S]*?)<\|\/source\|>/g;let m;
  while((m=re.exec(sonuc)))kaynaklar.push({no:m[1],baslik:m[2],adres:m[3]||'',metin:m[4].trim()});
  sonucMetin=kaynaklar.length?kaynaklar.length+' kaynak':'sonuç yok';
 }else{
  try{const j=JSON.parse(sonuc);if(j&&typeof j==='object'){const v=j.result??j.days??j.weekday??j.date??j.error;sonucMetin=v!==undefined?String(v):Object.entries(j).map(([k,x])=>k+': '+x).join(', ')}else sonucMetin=String(j)}
  catch(e){sonucMetin=sonuc.replace(/<\|[^|]*\|>/g,'').trim()}
 }
 if(sonucMetin.length>90)sonucMetin=sonucMetin.slice(0,90)+'…';
 return {ad:ARAC_ADI[ad]||ad,arg:String(argMetin),sonuc:sonucMetin,kaynaklar,ham:sonuc};
}
function aracSatiri(a){
 const o=aracOzeti(a),d=document.createElement('details');d.className='arac';
 const s=document.createElement('summary');
 const ad=document.createElement('span');ad.className='arac-ad';ad.textContent=o.ad;
 const geri=document.createElement('span');geri.textContent=': '+o.arg+(o.sonuc?' = '+o.sonuc:'');
 if(o.ad!=='hesap')geri.textContent=': '+o.arg+(o.sonuc?' → '+o.sonuc:'');
 s.append(ad,geri);d.appendChild(s);
 const p=document.createElement('div');p.className='arac-sonuc';
 if(o.kaynaklar.length){for(const k of o.kaynaklar){const r=document.createElement('div');r.className='kaynak';const b=document.createElement('b');b.textContent=k.no+' '+k.baslik;r.append(b,document.createTextNode((k.adres?' · '+k.adres:'')+'\n'+k.metin));p.appendChild(r)}}
 else p.textContent=o.ham.replace(/<\|\/?(search|source)\|>/g,'');
 d.appendChild(p);return d;
}

/* ---------- çizim ---------- */
const sohbetMi=()=>$('mod').value==='sohbet';
let duzenlenen=null; // düzenlenen kullanıcı mesajının sırası
const IKON={kopya:'<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="1.5"/><path d="M5 15V5.5A1.5 1.5 0 0 1 6.5 4H15"/></svg>',
 yenile:'<svg viewBox="0 0 24 24"><path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/></svg>',
 kalem:'<svg viewBox="0 0 24 24"><path d="M4 20h4l10.5-10.5a2.1 2.1 0 0 0-3-3L5 17v3z"/></svg>'};
function eylem(ad,ikon,fn){const b=document.createElement('button');b.className='eylem';b.type='button';b.innerHTML=ikon;b.appendChild(document.createTextNode(ad));b.onclick=fn;return b}
async function kopyala(metin,b){try{await navigator.clipboard.writeText(metin)}catch(e){const t=document.createElement('textarea');t.value=metin;document.body.appendChild(t);t.select();try{document.execCommand('copy')}catch(_){}t.remove()}
 const eski=b.lastChild.data;b.lastChild.data='Kopyalandı';setTimeout(()=>{b.lastChild.data=eski},1400)}

function bosDurum(){
 const d=document.createElement('div');d.className='bos';
 const h=document.createElement('h2');h.innerHTML='Merhaba, ben Tilvar<i>.</i>';
 const p=document.createElement('p');p.textContent='CaYaDev\'in Türkçe dil modeli. Bu bilgisayarda, internetsiz çalışır.';
 const g=document.createElement('div');g.className='ornekler';
 const ornekler=[['Tanışalım','Merhaba, kendini kısaca tanıtır mısın?'],['Hesap','(1250 - 375) / 7 kaç eder?'],['Bilgi','Fotosentez nedir? Kısaca anlat.'],['Yazı','Sonbahar hakkında iki cümle yazar mısın?']];
 for(const [k,t] of ornekler){const b=document.createElement('button');b.type='button';const s=document.createElement('small');s.textContent=k;b.append(s,document.createTextNode(t));b.onclick=()=>{if(ctrl)return;$('istem').value=t;uret()};g.appendChild(b)}
 d.append(h,p,g);return d;
}
function altaKaydir(zorla=false){const a=$('akis');if(zorla||a.scrollHeight-a.scrollTop-a.clientHeight<160)a.scrollTop=a.scrollHeight}

function kaynakSatiri(ks){
 const k=document.createElement('div');k.className='getirme-kaynak';k.appendChild(document.createTextNode('Kaynak: '));
 ks.forEach((x,j)=>{if(j)k.appendChild(document.createTextNode(', '));if(x.url){const a=document.createElement('a');a.href=x.url;a.target='_blank';a.rel='noopener';a.textContent=x.baslik;k.appendChild(a)}else k.appendChild(document.createTextNode(x.baslik))});
 return k}
function mesajCiz(m,i,ms){
 const d=document.createElement('div');d.className='mesaj '+m.role;d.dataset.sira=i;
 const son=i===ms.length-1;if(son)d.classList.add('son');
 if(m.role==='user'){
  const g=document.createElement('div');g.className='govde';g.textContent=m.content;d.appendChild(g);
  const sonKullanici=ms.map(x=>x.role).lastIndexOf('user')===i;
  if(sonKullanici){const e=document.createElement('div');e.className='eylemler';e.appendChild(eylem('Düzenle',IKON.kalem,()=>duzenleBaslat(i)));d.appendChild(e)}
 }else{
  const k=document.createElement('div');k.className='kim';k.textContent='Tilvar';d.appendChild(k);
  if(m.dusunce){const t=document.createElement('details');t.className='dusunce';const s=document.createElement('summary');s.textContent='Düşünme adımları';const x=document.createElement('div');x.className='dusunce-metin';x.textContent=m.dusunce;t.append(s,x);d.appendChild(t)}
  if(m.araclar&&m.araclar.length){const w=document.createElement('div');w.className='araclar';m.araclar.forEach(a=>w.appendChild(aracSatiri(a)));d.appendChild(w)}
  const g=document.createElement('div');g.className='govde md';g.innerHTML=md(m.content);d.appendChild(g);
  if(!m.content&&m.dusunce){const b=document.createElement('div');b.className='hata-satir';b.style.color='var(--soluk2)';b.textContent='Model görünür bir cevap yazmadı; yalnızca düşünme adımı üretti.';d.appendChild(b)}
  if(m.kaynaklar&&m.kaynaklar.length)d.appendChild(kaynakSatiri(m.kaynaklar));
  if(m.hata){const h=document.createElement('div');h.className='hata-satir';h.textContent=m.hata;d.appendChild(h)}
  if(m.durduruldu){const h=document.createElement('div');h.className='hata-satir';h.style.color='var(--soluk2)';h.textContent='Durduruldu';d.appendChild(h)}
  const e=document.createElement('div');e.className='eylemler';
  e.appendChild(eylem('Kopyala',IKON.kopya,ev=>kopyala(m.content,ev.currentTarget)));
  const sonAsistan=ms.map(x=>x.role).lastIndexOf('assistant')===i;
  if(sonAsistan&&ms.slice(0,i).some(x=>x.role==='user'))e.appendChild(eylem('Yeniden üret',IKON.yenile,yenidenUret));
  d.appendChild(e);
 }
 return d;
}
function gecmisiCiz(){
 const c=$('cikti');c.innerHTML='';
 if(!sohbetMi()){tamamlamaCiz();return}
 const ms=gecmis();
 if(!ms.length){c.appendChild(bosDurum());$('baslik').textContent=baslikUret(aktif()||{mesajlar:[]});listeCiz();return}
 ms.forEach((m,i)=>c.appendChild(mesajCiz(m,i,ms)));
 $('baslik').textContent=baslikUret(aktif());listeCiz();altaKaydir(true);
}
let tamamlamaSon=null;
function tamamlamaCiz(){
 const c=$('cikti');c.innerHTML='';
 const n=document.createElement('div');n.className='mod-not';n.textContent='Metin tamamlama modu: Tilvar yazdığın metnin devamını üretir.';c.appendChild(n);
 const t=document.createElement('div');t.className='tamamlama';t.id='tamamlamaCikti';c.appendChild(t);
 if(tamamlamaSon){const s=document.createElement('span');s.className='istem';s.textContent=tamamlamaSon.istem;t.append(s,document.createTextNode(tamamlamaSon.cevap))}
 $('baslik').textContent='Metin tamamlama';
}
function listeCiz(){
 const l=$('liste');l.innerHTML='';
 const dolu=veri.sohbetler.filter(s=>s.mesajlar.length||s.id===veri.aktif).sort((a,b)=>b.zaman-a.zaman);
 if(dolu.length){const b=document.createElement('div');b.className='liste-baslik';b.textContent='Sohbetler';l.appendChild(b)}
 for(const s of dolu){
  const o=document.createElement('div');o.className='sohbet-oge'+(s.id===veri.aktif?' aktif':'');
  const ad=document.createElement('button');ad.className='sohbet-ad';ad.type='button';ad.textContent=baslikUret(s);ad.title=baslikUret(s);ad.onclick=()=>sohbetSec(s.id);
  const ar=document.createElement('div');ar.className='oge-arac';
  const ya=document.createElement('button');ya.type='button';ya.title='Yeniden adlandır';ya.setAttribute('aria-label','Sohbeti yeniden adlandır');ya.innerHTML=IKON.kalem;ya.onclick=()=>adlandir(s,o,ad);
  const si=document.createElement('button');si.type='button';si.title='Sil';si.setAttribute('aria-label','Sohbeti sil');si.innerHTML='<svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>';
  si.onclick=()=>sohbetSil(s,si);
  ar.append(ya,si);o.append(ad,ar);l.appendChild(o);
 }
}
function adlandir(s,o,ad){
 const inp=document.createElement('input');inp.className='ad-duzenle';inp.value=baslikUret(s);inp.setAttribute('aria-label','Sohbet adı');
 o.replaceChild(inp,ad);inp.focus();inp.select();let bitti=false;
 const bitir=kaydet=>{if(bitti)return;bitti=true;if(kaydet){s.baslik=inp.value.trim();sakla()}listeCiz();if(s.id===veri.aktif)$('baslik').textContent=baslikUret(s);$('istem').focus()};
 inp.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();bitir(true)}else if(e.key==='Escape'){e.preventDefault();bitir(false)}};
 inp.onblur=()=>bitir(true);
}
function sohbetSil(s,btn){
 if(btn.dataset.onay!=='1'){btn.dataset.onay='1';btn.style.color='#f87171';btn.title='Silmek için tekrar tıkla';setTimeout(()=>{btn.dataset.onay='';btn.style.color='';btn.title='Sil'},2500);return}
 if(s.id===veri.aktif&&ctrl)durdur();
 veri.sohbetler=veri.sohbetler.filter(x=>x.id!==s.id);
 if(veri.aktif===s.id){const kalan=[...veri.sohbetler].sort((a,b)=>b.zaman-a.zaman);veri.aktif=kalan.length?kalan[0].id:yeniSohbet(false).id}
 sakla();gecmisiCiz();
}
function sohbetSec(id){if(ctrl)durdur();duzenleBitir();veri.aktif=id;sakla();gecmisiCiz();yanKapat();$('istem').focus()}

/* ---------- üretim sırasında canlı balon ---------- */
function canliBalon(){
 const c=$('cikti');if(c.querySelector('.bos'))c.innerHTML='';
 const d=document.createElement('div');d.className='mesaj assistant akiyor son';
 const k=document.createElement('div');k.className='kim';k.textContent='Tilvar';
 const ar=document.createElement('div');ar.className='araclar';
 const g=document.createElement('div');g.className='govde md';
 d.append(k,ar,g);c.appendChild(d);
 let det=null,dm=null,metin='',dusunce='',sonCizim=0,bekleyen=null;
 const ciz=()=>{g.innerHTML=md(metin);sonCizim=performance.now();bekleyen=null;altaKaydir()};
 return {d,metin:()=>metin,dusunceMetni:()=>dusunce,araclar:[],kaynaklar:[],
  parca(p){metin+=p;const f=performance.now()-sonCizim;if(f>60)ciz();else if(!bekleyen)bekleyen=setTimeout(ciz,60-f)},
  dusunce(p){if(!det){det=document.createElement('details');det.className='dusunce';det.open=true;const s=document.createElement('summary');s.textContent='Düşünüyor…';dm=document.createElement('div');dm.className='dusunce-metin';det.append(s,dm);d.insertBefore(det,ar)}dusunce+=p;dm.textContent=dusunce;altaKaydir()},
  kapat(){if(det){det.open=false;det.firstChild.textContent='Düşünme adımları'}},
  arac(a){this.araclar.push(a);ar.appendChild(aracSatiri(a));altaKaydir()},
  kaynak(ks){this.kaynaklar=ks||[]},
   bitir(){if(bekleyen)clearTimeout(bekleyen);d.classList.remove('akiyor');if(this.kaynaklar.length)d.appendChild(kaynakSatiri(this.kaynaklar))}}
}
function kullaniciCiz(metin){const c=$('cikti');if(c.querySelector('.bos'))c.innerHTML='';const d=document.createElement('div');d.className='mesaj user';const g=document.createElement('div');g.className='govde';g.textContent=metin;d.appendChild(g);c.appendChild(d);altaKaydir(true)}

/* ---------- gönderme ---------- */
function mesgul(m){$('uret').classList.toggle('gizli',m);$('dur').classList.toggle('gizli',!m);$('dur').disabled=!m;$('uret').disabled=m}
function durumYaz(t){$('durum').textContent=t}
const apiMesaj=ms=>ms.filter(m=>m.role==='user'||m.role==='assistant').map(m=>({role:m.role,content:m.content}));

async function yanitUret(s,ms,yeniden=false){
 // Yeniden üret: dengeli (temp 0) her seferinde aynı cevabı verir; bu yüzden yaratıcı örnekleme + rastgele tohum kullanılır.
 const yt=+$('temp').value,ye=yeniden&&yt<=0,ornek=ye?{temp:0.3,top_k:40,top_p:0.9}:{temp:yt,top_k:+$('topk').value,top_p:+$('topp').value};
 // ms: modele gidecek geçmiş (son eleman kullanıcı mesajı). s: sohbet.
 const c=canliBalon();durumYaz('hazırlanıyor…');
 ctrl=new AbortController();const benim=ctrl,t0=performance.now();let n=0,hata='',durduruldu=false;
 try{const r=await fetch('/api/sohbet',{method:'POST',signal:ctrl.signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({
   mesajlar:apiMesaj(ms),dusun:$('dusun').checked,arac:$('arac').checked,tilvar_ara:$('ara').checked,belge:$('belge').value,notlar:$('notlar').value,sistem:$('sistem').value,ngram:+$('ngram').value,ckpt:$('ckpt').value,max_tok:+$('tok').value,temp:ornek.temp,top_k:ornek.top_k,top_p:ornek.top_p,rep:+$('rep').value,...(yeniden?{tohum:Math.floor(Math.random()*2147483647)}:{})})});
  const rd=r.body.getReader(),dec=new TextDecoder();let tampon='';
  for(;;){const {value,done}=await rd.read();if(done)break;tampon+=dec.decode(value,{stream:true});let i;
   while((i=tampon.indexOf('\n'))>=0){const satir=tampon.slice(0,i);tampon=tampon.slice(i+1);if(!satir)continue;const m=JSON.parse(satir);
    if(m.dusunce)c.dusunce(m.dusunce);if(m.arac)c.arac(JSON.parse(m.arac));if(m.kaynaklar)c.kaynak(m.kaynaklar);if(m.parca){if(!c.metin())c.kapat();c.parca(m.parca)}
    if(m.dusunce||m.parca){n++;durumYaz(`yazıyor… ${((performance.now()-t0)/1000).toFixed(1)} sn`)}
    if(m.hata)hata=m.hata;}}
 }catch(e){if(e.name==='AbortError')durduruldu=true;else hata=String(e.message||e)}
 c.kapat();c.bitir();
 if(ctrl===benim)ctrl=null;
 const cevap={role:'assistant',content:c.metin()};
 if(c.dusunceMetni())cevap.dusunce=c.dusunceMetni();
 if(c.araclar.length)cevap.araclar=c.araclar;
  if(c.kaynaklar.length)cevap.kaynaklar=c.kaynaklar;
 if(durduruldu)cevap.durduruldu=true;
 if(hata)cevap.hata='Hata: '+hata;
 s.mesajlar=[...ms,...((cevap.content||cevap.araclar||cevap.hata||cevap.dusunce||cevap.kaynaklar)?[cevap]:[])];s.zaman=Date.now();sakla();
 durumYaz(hata?'Hata: '+hata:durduruldu?'durduruldu':`${((performance.now()-t0)/1000).toFixed(1)} sn`);
 mesgul(false);gecmisiCiz();bilgi();$('istem').focus();
}
async function gonder(){
 const ist=$('istem').value.trim();if(!ist||ctrl)return;
 const s=aktif();let ms;
 if(duzenlenen!==null){ms=[...s.mesajlar.slice(0,duzenlenen),{role:'user',content:ist}];duzenleBitir()}
 else ms=[...s.mesajlar,{role:'user',content:ist}];
 s.mesajlar=ms;s.zaman=Date.now();sakla();
 $('istem').value='';boyutla();mesgul(true);gecmisiCiz();
 await yanitUret(s,ms);
}
async function yenidenUret(){
 if(ctrl||!sohbetMi())return;
 const s=aktif(),ms=s.mesajlar,k=ms.map(x=>x.role).lastIndexOf('user');if(k<0)return;
 const once=ms.slice(0,k+1);s.mesajlar=once;sakla();mesgul(true);gecmisiCiz();
 await yanitUret(s,once,true);
}
function duzenleBaslat(i){
 if(ctrl)return;const m=gecmis()[i];if(!m)return;
 duzenlenen=i;$('istem').value=m.content;boyutla();$('duzenleNot').classList.remove('gizli');$('istem').focus();
}
function duzenleBitir(){duzenlenen=null;$('duzenleNot').classList.add('gizli')}
function durdur(){if(ctrl)ctrl.abort()}

async function tamamlama(){
 const ist=$('istem').value;if(ctrl)return;
 mesgul(true);tamamlamaSon={istem:ist,cevap:''};tamamlamaCiz();
 const t=$('tamamlamaCikti'),sp=document.createElement('span');sp.className='istem';sp.textContent=ist;t.appendChild(sp);
 const ek=document.createTextNode('');t.appendChild(ek);durumYaz('hazırlanıyor…');
 ctrl=new AbortController();const t0=performance.now();
 try{const r=await fetch('/api/uret',{method:'POST',signal:ctrl.signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({
   istem:ist,ckpt:$('ckpt').value,max_tok:+$('tok').value,temp:+$('temp').value,top_k:+$('topk').value,top_p:+$('topp').value,rep:+$('rep').value})});
  const rd=r.body.getReader(),dec=new TextDecoder();let tampon='';
  for(;;){const {value,done}=await rd.read();if(done)break;tampon+=dec.decode(value,{stream:true});let i;
   while((i=tampon.indexOf('\n'))>=0){const satir=tampon.slice(0,i);tampon=tampon.slice(i+1);if(!satir)continue;const m=JSON.parse(satir);
    if(m.parca){ek.data+=m.parca;tamamlamaSon.cevap+=m.parca;durumYaz(`yazıyor… ${((performance.now()-t0)/1000).toFixed(1)} sn`);altaKaydir()}
    if(m.hata)durumYaz('Hata: '+m.hata);if(m.bitti&&!$('durum').textContent.startsWith('Hata'))durumYaz(`${((performance.now()-t0)/1000).toFixed(1)} sn`);}}
 }catch(e){if(e.name==='AbortError')durumYaz('durduruldu');else durumYaz('Hata: '+e)}
 mesgul(false);ctrl=null;bilgi();
}
function uret(){if(sohbetMi())return gonder();return tamamlama()}

/* ---------- yazma alanı ---------- */
function boyutla(){const t=$('istem');t.style.height='auto';t.style.height=Math.min(t.scrollHeight,200)+'px'}
$('istem').addEventListener('input',boyutla);
$('istem').addEventListener('keydown',e=>{
 if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!ctrl)uret()}
 else if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();if(!ctrl)uret()}
 else if(e.key==='Escape'&&duzenlenen!==null){duzenleBitir();$('istem').value='';boyutla()}
});

/* ---------- paneller ---------- */
const mobil=()=>matchMedia('(max-width:860px)').matches;
function perdeGuncelle(){const acik=document.body.classList.contains('yan-acik')||(mobil()&&$('ayar').classList.contains('acik'));$('perde').classList.toggle('gizli',!acik)}
function yanAc(){document.body.classList.add('yan-acik');perdeGuncelle()}
function yanKapat(){document.body.classList.remove('yan-acik');perdeGuncelle()}
function ayarAc(a){$('ayar').classList.toggle('acik',a);$('ayarBtn').setAttribute('aria-expanded',String(a));if(a&&mobil())yanKapat();perdeGuncelle()}
$('menuBtn').onclick=()=>{document.body.classList.contains('yan-acik')?yanKapat():yanAc()};
$('yanKapat').onclick=yanKapat;
$('ayarBtn').onclick=()=>ayarAc(!$('ayar').classList.contains('acik'));
$('ayarKapat').onclick=()=>{ayarAc(false);$('istem').focus()};
$('perde').onclick=()=>{yanKapat();if(mobil())ayarAc(false)};
document.addEventListener('keydown',e=>{if(e.key==='Escape'){yanKapat();if($('ayar').classList.contains('acik'))ayarAc(false)}});
if(mobil())$('yanKapat').classList.remove('gizli');

/* ---------- olaylar ---------- */
$('uret').onclick=uret;
$('dur').onclick=durdur;
$('yeni').onclick=()=>{
 if(ctrl)durdur();duzenleBitir();
 const s=aktif();
 if(sohbetMi()&&s&&!s.mesajlar.length){yanKapat();$('istem').focus();return}
 // boş kalmış eski sohbetleri listeden düşür
 veri.sohbetler=veri.sohbetler.filter(x=>x.mesajlar.length);
 yeniSohbet();$('istem').value='';boyutla();durumYaz('');gecmisiCiz();yanKapat();$('istem').focus();
};
$('duzenleVazgec').onclick=()=>{duzenleBitir();$('istem').value='';boyutla();$('istem').focus()};
function modGoster(){const s=sohbetMi();$('dusunKutu').classList.toggle('gizli',!s);$('aracKutu').classList.toggle('gizli',!s);$('ekler').classList.toggle('gizli',!s);
 $('uret').textContent=s?'Gönder':'Üret';$('istem').placeholder=s?"Tilvar'a bir şey sor…":'Devam ettirilecek metni yaz…'}
$('mod').onchange=()=>{if(ctrl)durdur();modGoster();ayarlariTopla();durumYaz('');gecmisiCiz()};
$('onayar').onchange=()=>{onayarUygula($('onayar').value);ayarlariTopla()};
for(const id of ['tok','temp','topk','topp','rep','ngram'])$(id).addEventListener('input',()=>{$('onayar').value='ozel';notGoster();ayarlariTopla()});
for(const id of ['sistem','notlar','belge'])$(id).addEventListener('input',ayarlariTopla);
for(const id of ['ara'])$(id).addEventListener('change',ayarlariTopla);
$('arac').onchange=ayarlariTopla;$('dusun').onchange=ayarlariTopla;
$('sifirla').onclick=()=>{$('onayar').value='dengeli';onayarUygula('dengeli');ayarlariTopla()};

/* ---------- başlangıç ---------- */
yukle();ayarlariYerlestir();modGoster();gecmisiCiz();boyutla();
bilgi();setInterval(bilgi,60000);
if(!mobil())$('istem').focus();
</script></body></html>
"""


def _icerik(c):
    """OpenAI mesaj içeriği metin ya da parça listesi olabilir."""
    if c is None:
        return ""
    if isinstance(c, list):
        return "".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type", "text") == "text")
    return str(c)


def ara_acik(q):
    """tilvar_ara parametresi: varsayılan açık; false/0/"false" ile kapatılır."""
    v = q.get("tilvar_ara", True)
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "0", "off", "hayir", "hayır", "kapali", "kapalı")
    return v is not False and v != 0


def once_ara(ms, q, belge_var=False):
    """Bilgi sorusunda yerel belgelerden pasaj getirip son kullanıcı mesajına eğitimdeki belge biçimiyle ekler.
    Kullanıcı belge verdiyse, mod kapalıysa ya da uygun pasaj yoksa mesajlara dokunmaz. Döner: kaynak listesi ya da None."""
    if belge_var or not ara_acik(q) or not ms or ms[-1].get("role") != "user":
        return None
    try:
        sonuc = getirme.getir(ms, getattr(durum_tok, "tok", None))
    except Exception as e:  # getirme hatası sohbeti düşürmesin
        print(f"[uyarı] belge getirme başarısız: {e}", flush=True)
        return None
    if not sonuc:
        return None
    ms[-1] = dict(ms[-1])
    ms[-1]["content"] = getirme.belge_ekle(str(ms[-1].get("content") or ""), sonuc["belge"])
    return sonuc["kaynaklar"]


durum_tok = None


def ayarlari_sec(q, openai=False):
    """Önayar + istekte verilen alanlar -> üretim ayarları. Verilmeyen alan önayardan gelir."""
    ad = str(q.get("preset") or q.get("onayar") or "dengeli").lower().replace("yaratıcı", "yaratici")
    o = ONAYARLAR.get(ad, ONAYARLAR["dengeli"])
    al = (lambda a, b: q[a] if q.get(a) is not None else q.get(b)) if openai else (lambda a, b: q.get(b))
    def sayi(v, vars_, tip):
        try:
            return tip(v) if v is not None else vars_
        except (TypeError, ValueError):
            return vars_
    temp = sayi(al("temperature", "temp"), o["temp"], float)
    top_k = sayi(al("top_k", "top_k"), o["top_k"], int)
    top_p = sayi(al("top_p", "top_p"), o["top_p"], float)
    rp = q.get("repetition_penalty") if q.get("repetition_penalty") is not None else q.get("repeat_penalty")
    rep = sayi(rp if rp is not None else q.get("rep"), o["rep"], float)
    ng = q.get("no_repeat_ngram_size") if q.get("no_repeat_ngram_size") is not None else q.get("ngram")
    ngram = max(0, sayi(ng, o["ngram"], int))
    mt = q.get("max_tokens") if q.get("max_tokens") is not None else q.get("max_completion_tokens")
    if mt is None:
        mt = q.get("max_tok")
    max_tok = max(1, min(sayi(mt, o["max_tok"], int), 2000))
    return dict(temp=max(0.0, temp), top_k=max(0, top_k), top_p=top_p, rep=max(1.0, rep), ngram=ngram, max_tok=max_tok)


def openai_mesajlari(mesajlar):
    """OpenAI mesajlarını Tilvar sohbet biçimine çevirir.
    Döner: (sistem, tilvar mesajları, son mesaj araç sonucu mu)."""
    sistemler, ms = [], []
    for m in mesajlar or []:
        if not isinstance(m, dict):
            continue
        rol = m.get("role")
        if rol in ("system", "developer"):
            t = _icerik(m.get("content")).strip()
            if t:
                sistemler.append(t)
        elif rol == "user":
            ms.append({"role": "user", "content": _icerik(m.get("content"))})
        elif rol == "assistant":
            tc = m.get("tool_calls") or []
            if tc:
                for i, c in enumerate(tc):
                    f = c.get("function") or {}
                    args = f.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            pass
                    cagri = json.dumps({"name": f.get("name"), "arguments": args if args is not None else {}}, ensure_ascii=False)
                    # çağrıdan sonra <|end|> yok; sonuç <|tool_result|> ile gelir
                    ms.append({"role": "assistant", "ham": "<|assistant|><|tool_call|>" + cagri + "<|/tool_call|>"})
            else:
                ms.append({"role": "assistant", "content": _icerik(m.get("content"))})
        elif rol == "tool":
            ms.append({"role": "tool", "ham": "<|tool_result|>" + _icerik(m.get("content")) + "<|/tool_result|>"})
    sistem = "\n".join(sistemler) if sistemler else VARSAYILAN_SISTEM
    devam = bool(ms) and ms[-1].get("role") == "tool"
    return sistem, ms, devam


def istemci_arac_tanimlari(tools):
    """OpenAI tools listesi -> (Tilvar <|tools|> tanımları, adlar)."""
    tanim, adlar = [], []
    for t in tools or []:
        f = t.get("function") if isinstance(t, dict) and t.get("type", "function") == "function" else t
        if not isinstance(f, dict) or not f.get("name"):
            continue
        tanim.append({"name": f["name"], "description": f.get("description", ""),
                      "parameters": f.get("parameters") or {"type": "object", "properties": {}}})
        adlar.append(f["name"])
    return tanim, adlar


def sunucu(durum: Durum):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, kod=200):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(kod)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _openai_hata(self, mesaj, kod=400, tur="invalid_request_error"):
            self._json({"error": {"message": mesaj, "type": tur, "param": None, "code": kod}}, kod)

        def _izin(self):
            # TILVAR_SIFRE ortam değişkeni verilmişse (dışarı tünelle açıldığında) tarayıcı kullanıcı/şifre ister.
            # OpenAI istemcileri için "Authorization: Bearer <şifre>" de kabul edilir.
            sifre = os.environ.get("TILVAR_SIFRE")
            if not sifre:
                return True
            import base64
            import hmac
            beklenen = "Basic " + base64.b64encode(f"tilvar:{sifre}".encode()).decode()
            gelen = self.headers.get("Authorization", "")
            if hmac.compare_digest(gelen, beklenen) or hmac.compare_digest(gelen, "Bearer " + sifre):
                return True
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Tilvar"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False

        def _ckpt_sec(self, q):
            if durum.motor != "pytorch":
                return True          # onnx / llamacpp: tek model dosyası, checkpoint seçimi yok
            ad = q.get("ckpt") or durum.yuklu_ad
            izinli = {d["ad"] for d in durum.dosyalar()}
            if ad not in izinli:
                raise ValueError("bilinmeyen checkpoint")
            if ad != durum.yuklu_ad:
                durum.yukle(ad)
            else:
                durum.gerekirse_yenile()

        def do_GET(self):
            if not self._izin():
                return
            yol = self.path.split("?", 1)[0]
            if yol == "/":
                b = SAYFA.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif yol == "/health":
                return self._json({"status": "ok" if durum.model is not None else "yüklenmedi",
                               "motor": durum.motor}, 200 if durum.model is not None else 503)
            elif yol == "/api/bilgi":
                self._json({"bilgi": durum.bilgi, "dosyalar": durum.dosyalar()})
            elif yol == "/v1/models":
                self._json({"object": "list", "data": [{"id": MODEL_ADI, "object": "model",
                                                        "created": int(durum.yuklu_mtime), "owned_by": "cayadev"}]})
            elif yol.startswith("/v1/models/"):
                ad = yol[len("/v1/models/"):]
                if ad == MODEL_ADI:
                    self._json({"id": MODEL_ADI, "object": "model", "created": int(durum.yuklu_mtime), "owned_by": "cayadev"})
                else:
                    self._openai_hata(f"model bulunamadı: {ad}", 404, "not_found_error")
            else:
                self.send_error(404)

        def do_POST(self):
            if not self._izin():
                return
            yol = self.path.split("?", 1)[0]
            if yol == "/v1/chat/completions":
                return self._openai_sohbet()
            if yol == "/completion":
                return self._ham_uret()
            if yol not in ("/api/uret", "/api/sohbet"):
                return self.send_error(404)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                q = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"hata": "geçersiz istek"}, 400)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def yaz(obj):
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()

            if not durum.kilit.acquire(timeout=60):
                return yaz({"hata": "Başka bir üretim sürüyor; bitmesini bekle."})
            try:
                self._ckpt_sec(q)
                yaz({"bilgi": durum.bilgi})
                if yol == "/api/sohbet":
                    a = ayarlari_sec(q)
                    ms = [dict(m) for m in q.get("mesajlar", []) if m.get("role") in ("user", "assistant")]
                    sistem = q.get("sistem") or VARSAYILAN_SISTEM
                    if str(q.get("notlar") or "").strip():          # eğitimdeki "kullanıcı hakkında notlar" biçimi
                        sistem = sistem.rstrip() + " Kullanıcı hakkında notlar: " + str(q["notlar"]).strip()
                    belge_var = bool(str(q.get("belge") or "").strip()) and bool(ms)
                    kaynaklar = once_ara(ms, q, belge_var)          # önce ara, sonra cevapla
                    if kaynaklar:
                        yaz({"kaynaklar": kaynaklar})
                    if belge_var:     # eğitimdeki belge sorusu biçimi
                        ms[-1]["content"] = "Aşağıdaki metne göre cevap ver.\n\n" + str(q["belge"]).strip() + "\n\n" + ms[-1]["content"]
                    t0 = time.time()
                    for tur, parca in durum.sohbet(ms, sistem, bool(q.get("dusun")), a["max_tok"], a["temp"], a["top_k"],
                                                   a["top_p"], a["rep"], bool(q.get("arac")), a["ngram"],
                                                   tohum=q.get("tohum") if isinstance(q.get("tohum"), int) else None):
                        if tur != "istem":    # web arayüzünün mevcut akışını koru
                            yaz({tur: parca})
                    yaz({"sure_sn": round(time.time() - t0, 3)})
                    return yaz({"bitti": True})
                max_tok = max(1, min(int(q.get("max_tok", 200)), 2000))
                for parca in durum.uret(str(q.get("istem", "")), max_tok,
                                        float(q.get("temp", 0.8)), int(q.get("top_k", 50)),
                                        float(q.get("top_p", 0.95)), float(q.get("rep", 1.1))):
                    yaz({"parca": parca})
                yaz({"bitti": True})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # kullanıcı Durdur'a bastı
            except Exception as e:
                try:
                    yaz({"hata": str(e)})
                except OSError:
                    pass
            finally:
                durum.kilit.release()

        def _ham_uret(self):
            """Hazır Tilvar istemini (özel tokenlarıyla) üretir; istemi çağıran kurar (sohbet sunucusu).

            İstek alanları llama-server /completion ile aynı adları taşır:
            {"prompt", "n_predict", "stream", "temperature", "top_p", "top_k", "repeat_penalty", "seed"}
            Akışta her satır: data: {"content": "...", "stop": false}; son satırda stop=true ve token sayıları.
            Araç çalıştırılmaz, belge aranmaz: araç çağrısı özel tokenlarıyla olduğu gibi döner.
            """
            n = int(self.headers.get("Content-Length") or 0)
            try:
                q = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(q, dict) or not isinstance(q.get("prompt"), str):
                    raise ValueError("'prompt' metni gerekli")
            except ValueError as e:
                return self._json({"hata": str(e)}, 400)
            a = ayarlari_sec(q, openai=True)
            if isinstance(q.get("n_predict"), int) and q["n_predict"] > 0:
                a["max_tok"] = min(q["n_predict"], 2000)
            tohum = q.get("seed") if isinstance(q.get("seed"), int) and q.get("seed") >= 0 else None
            if not durum.kilit.acquire(timeout=120):
                return self._json({"hata": "sunucu meşgul"}, 503)
            try:
                if durum.model is None:
                    return self._json({"hata": "model yüklenmedi"}, 503)
                akis = bool(q.get("stream"))
                if akis:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                parcalar, uretilen, istem_n = [], 0, 0
                t0 = time.time()
                try:
                    for tur, parca in durum.ham_uret(q["prompt"], a["max_tok"], a["temp"], a["top_k"], a["top_p"],
                                                     a["rep"], a["ngram"], tohum):
                        if tur == "parca":
                            parcalar.append(parca)
                            if akis:
                                self._sse({"content": parca, "stop": False})
                        elif tur == "sayim":
                            uretilen = int(parca)
                        elif tur == "istem":
                            istem_n = int(parca)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                sure = (time.time() - t0) * 1000
                son = {"content": "" if akis else "".join(parcalar), "stop": True,
                       "tokens_evaluated": istem_n, "tokens_predicted": uretilen,
                       "timings": {"predicted_ms": round(sure),
                                   "predicted_per_second": round(uretilen / (sure / 1000), 2) if sure > 0 else 0}}
                if akis:
                    self._sse(son)
                else:
                    self._json(son)
            finally:
                durum.kilit.release()

        def _sse(self, obj):
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        def _openai_sohbet(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                q = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(q, dict):
                    raise ValueError("istek nesne olmalı")
            except ValueError:
                return self._openai_hata("geçersiz JSON")
            if not isinstance(q.get("messages"), list) or not q["messages"]:
                return self._openai_hata("'messages' listesi gerekli")
            akis = bool(q.get("stream"))
            a = ayarlari_sec(q, openai=True)
            sistem, ms, devam = openai_mesajlari(q["messages"])
            if not ms or (ms[-1]["role"] != "user" and not devam):
                return self._openai_hata("son mesaj 'user' ya da 'tool' olmalı")
            kaynaklar = once_ara(ms, q) if not devam else None      # önce ara, sonra cevapla
            tanim, istemci_adlari = istemci_arac_tanimlari(q.get("tools"))
            # Tilvar'ın kendi araçları varsayılan olarak sunucuda çalışır; tilvar_tools=false ile kapatılır
            kendi = q.get("tilvar_tools", True) is not False and q.get("tool_choice") != "none"
            if q.get("tool_choice") == "none":
                tanim, istemci_adlari = [], []
            kimlik = "chatcmpl-" + os.urandom(12).hex()
            olustu = int(time.time())
            model_adi = q.get("model") if isinstance(q.get("model"), str) and q.get("model") else MODEL_ADI

            if not durum.kilit.acquire(timeout=120):
                return self._openai_hata("sunucu meşgul", 503, "server_error")
            akisa_gecildi = False
            try:
                if durum.model is None:
                    return self._openai_hata("model yüklenmedi", 503, "server_error")
                parcalar, arac_kayit, istemci_cagri, uretilen = [], [], None, 0
                istem_n = 0
                try:
                    uretec = durum.sohbet(ms, sistem, bool(q.get("tilvar_think")), a["max_tok"], a["temp"], a["top_k"],
                                          a["top_p"], a["rep"], kendi, a["ngram"], istemci_adlari, devam,
                                          q.get("seed") if isinstance(q.get("seed"), int) else None, tanim)
                    if akis:
                        akisa_gecildi = True
                        return self._openai_akis(uretec, kimlik, olustu, model_adi, a, kaynaklar)
                    for tur, parca in uretec:
                        if tur == "parca":
                            parcalar.append(parca)
                        elif tur == "arac":
                            arac_kayit.append(json.loads(parca))
                        elif tur == "istemci_arac":
                            istemci_cagri = json.loads(parca)["cagri"]
                        elif tur == "sayim":
                            uretilen = int(parca)
                        elif tur == "istem":
                            istem_n = int(parca)
                except Exception as e:
                    return self._openai_hata(str(e), 400)
                mesaj = {"role": "assistant", "content": "".join(parcalar).strip()}
                bitis = "stop" if uretilen < a["max_tok"] else "length"
                if istemci_cagri is not None:
                    mesaj["content"] = None
                    mesaj["tool_calls"] = [{"id": "call_" + os.urandom(8).hex(), "type": "function", "function": {
                        "name": istemci_cagri.get("name"), "arguments": json.dumps(istemci_cagri.get("arguments") or {}, ensure_ascii=False)}}]
                    bitis = "tool_calls"
                if arac_kayit:
                    mesaj["tilvar_tool_calls"] = arac_kayit   # sunucunun kendi çalıştırdığı Tilvar araçları (bilgi amaçlı)
                if kaynaklar:
                    mesaj["tilvar_kaynaklar"] = kaynaklar     # önce ara modunda kullanılan belge kaynakları
                self._json({"id": kimlik, "object": "chat.completion", "created": olustu, "model": model_adi,
                            "choices": [{"index": 0, "message": mesaj, "finish_reason": bitis, "logprobs": None}],
                            "usage": {"prompt_tokens": istem_n, "completion_tokens": uretilen, "total_tokens": istem_n + uretilen}})
            finally:
                if not akisa_gecildi:
                    durum.kilit.release()

        def _openai_akis(self, uretec, kimlik, olustu, model_adi, a, kaynaklar=None):
            """SSE akışı. Kilit çağıranda alınmıştır; burada bırakılır."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def olay(delta, bitis=None, ek=None):
                obj = {"id": kimlik, "object": "chat.completion.chunk", "created": olustu, "model": model_adi,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": bitis}]}
                if ek:
                    obj.update(ek)
                self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            uretilen, istemci_cagri, arac_kayit = 0, None, []
            try:
                olay({"role": "assistant", "content": ""})
                if kaynaklar:
                    olay({}, None, {"tilvar_kaynaklar": kaynaklar})
                for tur, parca in uretec:
                    if tur == "parca":
                        olay({"content": parca})
                    elif tur == "arac":
                        arac_kayit.append(json.loads(parca))
                    elif tur == "istemci_arac":
                        istemci_cagri = json.loads(parca)["cagri"]
                    elif tur == "sayim":
                        uretilen = int(parca)
                if istemci_cagri is not None:
                    olay({"tool_calls": [{"index": 0, "id": "call_" + os.urandom(8).hex(), "type": "function", "function": {
                        "name": istemci_cagri.get("name"), "arguments": json.dumps(istemci_cagri.get("arguments") or {}, ensure_ascii=False)}}]})
                    olay({}, "tool_calls")
                else:
                    olay({}, "stop" if uretilen < a["max_tok"] else "length",
                         {"tilvar_tool_calls": arac_kayit} if arac_kayit else None)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:
                try:
                    self.wfile.write(("data: " + json.dumps({"error": {"message": str(e)}}) + "\n\ndata: [DONE]\n\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    pass
            finally:
                durum.kilit.release()

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=VARSAYILAN_CKPT, help="yüklenecek checkpoint dosyası")
    ap.add_argument("--ckpt_dir", default=None, help="verilirse --ckpt bu klasördeki dosya adı sayılır")
    ap.add_argument("--tok", default="tokenizer/tilvar_48k.json")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--motor", default="pytorch", choices=["pytorch", "onnx", "llamacpp"],
                    help="pytorch (varsayılan), onnx (ONNX Runtime fp32, CPU) ya da llamacpp (llama.cpp kitaplığı, CPU)")
    ap.add_argument("--onnx", default="export/tilvar_fp32.onnx", help="--motor onnx için model dosyası")
    ap.add_argument("--gguf", default="export/tilvar-v1-f32.gguf", help="--motor llamacpp için GGUF dosyası")
    ap.add_argument("--llama_dll", default="llama_motor", help="llama.dll, ggml*.dll ve köprü DLL'sinin klasörü")
    ap.add_argument("--guvenli_kopya", action="store_true",
                    help="eğitim sürerken yazılan checkpoint için: dosyayı temp'e kopyalayıp okur")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("[uyarı] CUDA yok, CPU kullanılacak", flush=True)
        args.device = "cpu"
    yol = os.path.join(args.ckpt_dir, args.ckpt) if args.ckpt_dir else args.ckpt
    args.ckpt_yolu = yol if os.path.isabs(yol) else os.path.join(ROOT, yol)
    if args.motor != "pytorch":
        args.device = "cpu"          # onnx ve llamacpp yalnız CPU'da
    if args.device == "cpu":
        torch.set_num_threads(max(1, args.threads))

    durum = Durum(args)
    try:
        durum.yukle(os.path.basename(args.ckpt_yolu))
    except Exception as e:
        print(f"[uyarı] ilk yükleme başarısız: {e}", flush=True)

    global durum_tok
    durum_tok = durum

    def _dizin_hazirla():
        t0 = time.time()
        try:
            ok = getirme.hazirla()
            print(f"[getirme] {'hazır' if ok else 'kapalı (wiki dosyaları yok)'} · {time.time() - t0:.2f} sn", flush=True)
        except Exception as e:
            print(f"[uyarı] getirme dizini hazırlanamadı: {e}", flush=True)
    threading.Thread(target=_dizin_hazirla, daemon=True).start()

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), sunucu(durum))
    srv.daemon_threads = True
    print(f"Tilvar v1: http://127.0.0.1:{args.port}  (kapatmak için Ctrl+C)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
