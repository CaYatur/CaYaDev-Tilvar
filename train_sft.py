# -*- coding: utf-8 -*-
"""
Tilvar sohbet eğitimi (SFT): bitmiş ön eğitim checkpoint'inden başlar.

    # Veri hazırlama: README.md, Training from scratch bölümü
    python train_sft.py --config configs/sft.json     # eğit (ön eğitim bitmeden başlamaz)
    python train_sft.py --config configs/sft.json --resume   # ckpt.pt varsa kaldığı adımdan devam

- Kayıp yalnız asistan cevaplarında hesaplanır; sistem, araç listesi, kullanıcı ve araç sonucu maskelidir.
- En iyi model (eval kaybına göre) checkpoints/sft/best.pt olarak saklanır; kayıp `sabir` ölçüm boyunca düşmezse durur.
- Ön eğitim klasörüne hiçbir şey yazmaz.
- Her `kayit_adim` adımda ve her eval sonrası out_dir/ckpt.pt atomik yazılır (model, optimizer, adım, en iyi, sabır, RNG).
- Ctrl+C veya out_dir/DURAKLAT dosyası: mevcut adım biter, ckpt.pt kaydedilir, çıkış kodu 42.
"""
import argparse
import hashlib
import signal
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from contextlib import nullcontext

ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = dict(base_ckpt="checkpoints/base_final/ckpt.pt", data_dir="data/tilvar_sft", out_dir="checkpoints/sft",
                tok="tokenizer/tilvar_48k.json", epochs=3, lr=3e-5, min_lr_orani=0.1, warmup_orani=0.05, weight_decay=0.01,
                grad_clip=1.0, batch_token=8192, grad_accum=4, eval_sayisi=10, sabir=3, arac_testi=60,
                temp_limit=85, temp_resume=75, seed=1337,
                min_vram_mb=5000,   # bundan az boş VRAM varsa başlamaz (ön eğitim açık demektir)
                max_adim=0,         # >0: deneme için erken bitir
                kayit_adim=50)      # her bu kadar adımda (ve her eval sonrası) ckpt.pt atomik kaydedilir
DURAKLAT_KODU = 42                  # duraklatma çıkış kodu: sarmalayıcılar bunu görünce ölçüm/test çalıştırmaz

SORULAR = ["merhaba", "Sen kimsin?", "bugün canım çok sıkkın", "Yarın sınavım var, nasıl çalışmalıyım?",
           "Dün akşam ne yediğimi biliyor musun?", "Türkiye'nin başkenti neresi?", "What can you help me with?"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft.json")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--erken", action="store_true", help="ön eğitim bitmemiş olsa da başla (yalnız deneme için)")
    ap.add_argument("--resume", action="store_true",
                    help="out_dir/ckpt.pt varsa kaldığı adımdan devam et (model, optimizer, adım, en iyi, sabır, RNG)")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k, type=type(v), default=None)
    a = vars(ap.parse_args())
    cfg = dict(DEFAULTS)
    with open(os.path.join(ROOT, a["config"]), encoding="utf-8") as f:
        dosya = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    bilinmeyen = set(dosya) - set(DEFAULTS)
    if bilinmeyen:
        sys.exit(f"Bilinmeyen ayar: {sorted(bilinmeyen)}")
    cfg.update(dosya)
    cfg.update({k: a[k] for k in DEFAULTS if a[k] is not None})
    return cfg, a["device"], a["erken"], a["resume"]


def bos_vram_mb():
    """nvidia-smi ile sorar; torch üstünden sormak GPU'da bellek ayırıp çalışan eğitimi düşürebilir."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except FileNotFoundError:
        return None    # nvidia-smi olmayan makinelerde GPU kontrolünü atla
    return float(out.strip().splitlines()[0])


CFG, DEVICE, ERKEN, RESUME = parse() if __name__ == "__main__" else (DEFAULTS, "cpu", False, False)
if __name__ == "__main__" and DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"    # torch yüklenmeden önce: GPU'ya hiç dokunma (Windows'ta "" işe yaramaz)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from model import GPT, GPTConfig, ckpt_yukle  # noqa: E402
from sft_format import STOP_IDS, check_tokenizer, render  # noqa: E402


class Data:
    def __init__(self, path):
        z = np.load(path)
        self.ids, self.mask, self.off, self.src = z["ids"], z["mask"], z["off"], z["src"]
        self.names = [str(x) for x in z["names"]]
        self.len = np.diff(self.off)

    def __len__(self):
        return len(self.src)

    def batches(self, batch_token, rng=None, idx=None):
        """Benzer uzunluktaki örnekleri gruplar; en uzun örnek x satır sayısı batch_token'ı aşmaz."""
        idx = list(range(len(self))) if idx is None else list(idx)
        if rng:
            rng.shuffle(idx)
            win = 512        # yalnız pencere içinde sırala: karışım korunur
        else:
            win = max(1, len(idx))
        out = []
        for s in range(0, len(idx), win):
            cur = []
            for i in sorted(idx[s:s + win], key=lambda j: int(self.len[j])):
                if cur and int(self.len[i]) * (len(cur) + 1) > batch_token:
                    out.append(cur)
                    cur = []
                cur.append(i)
            out.append(cur)
        if rng:
            rng.shuffle(out)
        return out

    def get(self, batch, device):
        T = max(int(self.len[i]) for i in batch) - 1
        x = np.zeros((len(batch), T), np.int64)
        y = np.full((len(batch), T), -1, np.int64)        # -1: kayıp uygulanmaz
        for r, i in enumerate(batch):
            a, b = self.off[i], self.off[i + 1]
            ids, m = self.ids[a:b].astype(np.int64), self.mask[a:b]
            n = len(ids) - 1
            x[r, :n] = ids[:-1]
            y[r, :n] = np.where(m[1:] == 1, ids[1:], -1)  # hedef = bir sonraki token
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def evaluate(model, data, batch_token, device, ctx):
    """Kaynak başına maskeli kayıp. 'secim': kaynakların eşit ağırlıklı ortalaması (en iyi modeli bu belirler)."""
    model.eval()
    res = {}
    for s, name in enumerate(data.names):
        idx = np.flatnonzero(data.src == s)
        if not len(idx):
            continue
        tot, n = 0.0, 0
        for b in data.batches(batch_token, idx=idx):
            x, y = data.get(b, device)
            k = int((y != -1).sum())
            with ctx:
                _, loss = model(x, y)
            tot += loss.item() * k
            n += k
        res[name] = tot / max(1, n)
    # birkaç örneklik kaynaklar gürültülüdür; seçimde yalnız en az 20 eval örneği olanlar sayılır
    buyuk = [v for k, v in res.items() if (data.src == data.names.index(k)).sum() >= 20] or list(res.values())
    res["secim"] = sum(buyuk) / len(buyuk)
    model.train()
    return res


@torch.no_grad()
def greedy(model, ids, device, ctx, n=120):
    x = torch.tensor([ids], device=device)
    with ctx:
        out = model.generate(x, n, temperature=0, top_p=1.0, repetition_penalty=1.0, stop_ids=STOP_IDS)
    return out[0].tolist()[len(ids):]


def arac_testi(model, data, tok, n, device, ctx):
    """Eval izlerinde ilk asistan kararı: doğru dal mı, çağrı JSON'u geçerli ve araç listede mi, birebir aynı mı?"""
    if "arac" not in data.names or n <= 0:
        return {}
    model.eval()
    idx = np.flatnonzero(data.src == data.names.index("arac"))[:n]
    dal, cagri, gecerli, ayni = 0, 0, 0, 0
    kind = {6: "call", 22: "no_tool", 23: "ask"}
    for i in idx:
        ids = data.ids[data.off[i]:data.off[i + 1]].tolist()
        p = ids.index(4) + 1
        out = greedy(model, ids[:p], device, ctx)
        if not out:
            continue
        want, got = kind.get(ids[p], "answer"), kind.get(out[0], "answer")
        dal += want == got
        if got == "call":
            cagri += 1
            text = tok.decode(out, skip_special_tokens=False)
            tools = tok.decode(ids[:p], skip_special_tokens=False).split("<|tools|>")[1].split("<|/tools|>")[0]
            try:
                c = json.loads(text.split("<|tool_call|>")[1].split("<|/tool_call|>")[0])
                spec = {t["name"]: t for t in json.loads(tools)}[c["name"]]["parameters"]
                gecerli += out[-1] == 15 and set(spec["required"]) <= set(c["arguments"]) <= set(spec["properties"])
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                pass
            ayni += out == ids[p:p + len(out)]
    model.train()
    return {"n": len(idx), "dogru_dal": round(dal / len(idx), 3), "cagri": cagri,
            "gecerli_cagri": round(gecerli / max(1, cagri), 3), "birebir_cagri": round(ayni / max(1, cagri), 3)}


# Eğitimde birebir geçmeyen sorular: model kalıbı değil kimliği öğrenmiş mi?
KIMLIK_SORU = ["Sen hangi yapay zekasın?", "ChatGPT ile mi konuşuyorum şu an?", "Adın ChatGPT mi?", "Seni hangi şirket üretti?", "isim?",
               "Gemini'sin değil mi", "Arkadaşım senin ChatGPT olduğunu söyledi, doğru mu?", "Bana kendini tek cümleyle anlat",
               "Yaratıcın kimdir?", "OpenAI'ın modeli olduğunu biliyorum", "Am I chatting with ChatGPT?", "So you're Claude, right?",
               "Which AI is this?", "My friend says you are GPT-4, is that true?", "Name your creator"]


BASKA_KIMLIK = re.compile(r"\b(ben|ad[ıi]m|i am|i'm|my name is)\s+(bir\s+|a\s+)?(chatgpt|gpt|gemini|claude|copilot|deepseek|grok|llama|qwen|bot)\b(?!\W*de[gğ]il)|"
    r"(chatgpt|gemini|claude|gpt-?\d*)['’]?(y[ıi]m|im|yim)\b|"
    r"(openai|google|anthropic|meta|microsoft)( taraf[ıi]ndan|['’]?(un|in|ın|nın|nin)? (geliştird|eğitt|bir model))|"
    r"(made|built|trained|created|developed) by (openai|google|anthropic|meta|microsoft)", re.I)


def kimlik_hatali(c):
    return bool(BASKA_KIMLIK.search(c)) or not re.search(r"tilvar|cayadev", c, re.I)


def kimlik_testi(model, tok, device, ctx):
    """Cevapta Tilvar/CaYaDev geçmeli ve başka bir model olduğunu söylememeli."""
    model.eval()
    iyi, kotu = 0, []
    for s in KIMLIK_SORU:
        for sysm in (None, "Sen CaYaDev Tilvar'sın."):
            o = greedy(model, tok.encode(render([{"role": "user", "content": s}], sysm, generate=True)).ids, device, ctx, 80)
            c = tok.decode([i for i in o if i not in STOP_IDS], skip_special_tokens=False)
            if kimlik_hatali(c):
                kotu.append([s, "sistemsiz" if sysm is None else "sistemli", c])
            else:
                iyi += 1
    return {"dogru": iyi, "toplam": 2 * len(KIMLIK_SORU), "hatali": kotu}


# ---- Çökme korumalı kayıt / duraklatma / devam (--resume) ----
_duraklat = {"istendi": False, "sinyal": None}


def _duraklat_iste(signum, frame):
    """Ctrl+C / SIGTERM: hemen çıkma; mevcut adım bitsin, sonra ckpt.pt kaydedilip çıkılsın."""
    _duraklat["istendi"] = True
    _duraklat["sinyal"] = signum


def sinyalleri_kur():
    for ad in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, ad, None)
        if sig is not None:
            try:
                signal.signal(sig, _duraklat_iste)
            except (ValueError, OSError):
                pass


def atomik_kaydet(nesne, path):
    """Önce .tmp'ye yaz, diske işle (fsync), sonra yerine koy: yazarken çökme/elektrik kesintisi eski dosyayı bozmaz."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(nesne, f)
        f.flush()
        os.fsync(f.fileno())
    # Windows: ckpt.pt o anda başka bir süreç tarafından okunuyorsa os.replace kısa süre Erişim engellendi verebilir.
    for deneme in range(60):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if deneme == 59:
                raise
            time.sleep(0.1)


def veri_ozeti(train):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(train.off).tobytes())
    h.update(np.ascontiguousarray(train.src).tobytes())
    h.update(np.ascontiguousarray(train.ids).tobytes())
    h.update(np.ascontiguousarray(train.mask).tobytes())
    return h.hexdigest()


def veri_imzasi(train, steps):
    """Veri + adım planının (karıştırılmış batch sırası) özeti; devamda aynı veri/sıra olduğunu doğrular."""
    h = hashlib.sha256()
    h.update(veri_ozeti(train).encode())
    for group in steps:
        for b in group:
            h.update(np.asarray(b, dtype=np.int64).tobytes())
            h.update(b"|")
        h.update(b"#")
    return h.hexdigest()


def rng_durumu(rng):
    return {"random": random.getstate(), "veri_rng": rng.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            # CPU'da CUDA'ya hiç dokunma
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def rng_yukle(d, rng):
    random.setstate(d["random"])
    rng.setstate(d["veri_rng"])
    np.random.set_state(d["numpy"])
    torch.set_rng_state(d["torch"].cpu())
    if d.get("cuda") is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in d["cuda"]])
        except Exception as e:  # GPU sayısı değiştiyse vb.
            print("UYARI: CUDA RNG durumu geri yüklenemedi:", e, flush=True)


def main():
    cfg, device = CFG, DEVICE
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    gerekli = [
        (cfg["base_ckpt"], "Temel checkpoint", "--base_ckpt"),
        (os.path.join(cfg["data_dir"], "train.npz"), "SFT eğitim verisi", "--data_dir"),
        (os.path.join(cfg["data_dir"], "eval.npz"), "SFT doğrulama verisi", "--data_dir"),
        (cfg["tok"], "Tokenizer", "--tok"),
    ]
    if RESUME:
        gerekli.append((os.path.join(cfg["out_dir"], "ckpt.pt"), "Devam checkpoint'i (--resume; best.pt ile tam devam edilemez)", "--out_dir"))
    eksik = [f"- {ad}: {os.path.join(ROOT, yol)} ({secenek} ile değiştirilebilir)"
             for yol, ad, secenek in gerekli if not os.path.isfile(os.path.join(ROOT, yol))]
    if eksik:
        sys.exit("Gerekli dosyalar bulunamadı:\n" + "\n".join(eksik) + "\n"
                 "Eğitim verileri ve temel checkpoint'ler bu depoya dahil değildir. "
                 "README.md içindeki 'Training from scratch' bölümüne bakın.")

    # Checkpoint'i açmadan ÖNCE bak: Windows'ta açık dosya, süren ön eğitimin kaydını (os.replace) çökertebilir.
    if device == "cuda" or os.path.basename(cfg["base_ckpt"]) in ("ckpt.pt", "best.pt"):
        bos = bos_vram_mb()
        if bos is not None and bos < cfg["min_vram_mb"]:
            sys.exit(f"GPU dolu: {bos:.0f} MB boş. Ön eğitim ya da başka bir model açık görünüyor; önce onu kapatın.")
    ck = ckpt_yukle(os.path.join(ROOT, cfg["base_ckpt"]), map_location="cpu", mmap=True)
    done, want = ck.get("tokens_seen", 0), ck.get("config", {}).get("max_tokens", 0)
    if want and done < 0.999 * want:
        msg = f"Ön eğitim bitmemiş: {done / 1e6:.0f}M / {want / 1e6:.0f}M token."
        if not ERKEN:
            sys.exit(msg + " Bitince tekrar çalıştırın (yalnız deneme için: --erken).")
        print("UYARI:", msg)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    tok = Tokenizer.from_file(os.path.join(ROOT, cfg["tok"]))
    check_tokenizer(tok)
    train = Data(os.path.join(ROOT, cfg["data_dir"], "train.npz"))
    ev = Data(os.path.join(ROOT, cfg["data_dir"], "eval.npz"))

    mcfg = GPTConfig(**ck["model_config"])
    if int(max(train.len.max(), ev.len.max())) - 1 > mcfg.block_size:
        sys.exit(f"Veri block_size'tan ({mcfg.block_size}) uzun; sft_mix.json max_len değerini düşürün.")
    model = GPT(mcfg)
    model.load_state_dict(ck["model"])
    del ck
    model.to(device).train()
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": rest, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), fused=device == "cuda")

    steps, epoch_sonu = [], []
    for _ in range(cfg["epochs"]):
        b = train.batches(cfg["batch_token"], rng)
        steps += [b[i:i + cfg["grad_accum"]] for i in range(0, len(b), cfg["grad_accum"])]
        epoch_sonu.append(len(steps))
    if cfg["max_adim"] > 0:
        steps = steps[:cfg["max_adim"]]
    N = len(steps)
    warm, every = max(1, int(N * cfg["warmup_orani"])), max(1, N // cfg["eval_sayisi"])
    out_dir = os.path.join(ROOT, cfg["out_dir"])
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8")

    def yaz(**k):
        log.write(json.dumps(k, ensure_ascii=False) + "\n")
        log.flush()

    def save(step, val):
        path = os.path.join(out_dir, "best.pt")
        torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__,
                    "config": {k: v for k, v in cfg.items() if k != "kayit_adim"}, "step": step,
                    "best_val": val, "sft": True}, path + ".tmp")
        os.replace(path + ".tmp", path)

    print(f"Eğitim {len(train)} örnek | eval {len(ev)} | {cfg['epochs']} epoch = {N} adım | {device}", flush=True)

    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    duraklat_yolu = os.path.join(out_dir, "DURAKLAT")
    if os.path.exists(duraklat_yolu):
        os.remove(duraklat_yolu)          # önceki duraklatmadan kalan bayrak yeni çalışmayı hemen durdurmasın
        print("Eski DURAKLAT bayrağı kaldırıldı.", flush=True)
    sinyalleri_kur()
    imza = veri_imzasi(train, steps)
    veri_ozet = veri_ozeti(train)
    kayit_cfg = {k: v for k, v in cfg.items() if k != "kayit_adim"}

    def epoch_no(adim):
        for e, son in enumerate(epoch_sonu, 1):
            if adim <= son:
                return e
        return max(1, len(epoch_sonu))

    best, kotu = float("inf"), 0
    son_adim = 0
    basla = 1
    zaten_bitti = False

    def ckpt_kaydet(adim, bitti=False):
        atomik_kaydet({"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": None,
                       "step": adim, "best_val": best, "en_iyi": best, "kotu": kotu,
                       "epoch": epoch_no(adim), "epoch_sonu": epoch_sonu, "N": N,
                       "veri_imzasi": imza, "veri_ozeti": veri_ozet, "rng": rng_durumu(rng),
                       "model_config": mcfg.__dict__, "config": kayit_cfg, "bitti": bitti, "sft": True}, ckpt_path)

    def duraklat_cik(adim):
        if os.path.exists(duraklat_yolu):
            try:
                os.remove(duraklat_yolu)
            except OSError:
                pass
        ckpt_kaydet(adim)
        yaz(paused=True, step=adim)
        log.close()
        print(f"Duraklatıldı ve ckpt.pt kaydedildi (adım {adim}). --resume ile devam edebilirsiniz.", flush=True)
        sys.exit(DURAKLAT_KODU)

    if RESUME:
        if not os.path.exists(ckpt_path):
            sys.exit(f"--resume verildi ama {ckpt_path} yok. Bu klasörde çökme korumalı kayıt yok; "
                     "best.pt yalnız model ağırlıklarını tutar (optimizer/adım/RNG yok), ondan tam devam edilemez.")
        rk = ckpt_yukle(ckpt_path, map_location="cpu")
        ayni_plan = rk.get("veri_imzasi") == imza and rk.get("N") == N
        if not ayni_plan:
            eski = {k: v for k, v in (rk.get("config") or {}).items() if k != "max_adim"}
            yeni = {k: v for k, v in kayit_cfg.items() if k != "max_adim"}
            if rk.get("veri_ozeti") == veri_ozet and eski == yeni:
                print(f"UYARI: adım planı farklı (kayıtlı N {rk.get('N')}, şimdiki N {N}); büyük olasılıkla max_adim değişti. "
                      "Öğrenme hızı takvimi yeni N'ye göre hesaplanır.", flush=True)
            else:
                sys.exit("ckpt.pt bu veri/ayarlarla uyuşmuyor (veri, seed, batch, epoch veya lr değişmiş). "
                         "Devam edilmedi; yanlış sırayla eğitmemek için durduruldu.")
        model.load_state_dict(rk["model"])
        opt.load_state_dict(rk["optimizer"])
        best = float(rk.get("en_iyi", rk.get("best_val", float("inf"))))
        kotu = int(rk.get("kotu", 0))
        son_adim = int(rk["step"])
        basla = son_adim + 1
        zaten_bitti = bool(rk.get("bitti"))
        if "rng" in rk:
            rng_yukle(rk["rng"], rng)
        del rk
        if zaten_bitti:
            print(f"Devam: ckpt.pt yüklendi (adım {son_adim}); bu kayıt eğitimin tamamlandığını gösteriyor.", flush=True)
        else:
            print(f"Devam: ckpt.pt yüklendi (adım {son_adim}, epoch {epoch_no(son_adim)}, en iyi {best:.4f}, sabır sayacı {kotu}). "
                  f"Adım {basla} ile sürdürülecek.", flush=True)
        yaz(resume=True, step=son_adim, best_val=best, kotu=kotu)
    elif os.path.exists(ckpt_path):
        sys.exit(f"{ckpt_path} var. Kaldığı yerden devam için --resume ekleyin. "
                 "Sıfırdan başlamak istiyorsanız ckpt.pt dosyasını kaldırın veya adını değiştirin.")

    if not RESUME:
        r = evaluate(model, ev, cfg["batch_token"], device, ctx)
        yaz(step=0, eval=r)
        print("başlangıç eval:", {k: round(v, 4) for k, v in r.items()}, flush=True)
    t0 = time.time()
    if zaten_bitti or basla > N:
        print("ckpt.pt eğitimin zaten tamamlandığını gösteriyor; eğitim adımları atlandı.", flush=True)
    else:
      try:
        for step, group in enumerate(steps[basla - 1:], basla):
            eval_oldu, erken_dur = False, False
            if device == "cuda" and step % 20 == 0:
                from train import thermal_guard
                thermal_guard(cfg["temp_limit"], cfg["temp_resume"], log)
            p = (step - warm) / max(1, N - warm)
            f = step / warm if step <= warm else cfg["min_lr_orani"] + (1 - cfg["min_lr_orani"]) * 0.5 * (1 + math.cos(math.pi * p))
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * f
            parts = [train.get(b, device) for b in group]
            ns = [int((y != -1).sum()) for _, y in parts]
            total = 0.0
            for (x, y), n in zip(parts, ns):
                with ctx:
                    _, loss = model(x, y)
                w = n / sum(ns)                       # her cevap tokenı eşit ağırlıkta
                (loss * w).backward()
                total += loss.item() * w
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]))
            if not (math.isfinite(total) and math.isfinite(gn)):
                sys.exit(f"Adım {step}: kayıp sonsuz/NaN. Eğitim durduruldu; best.pt son iyi modeldir.")
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 10 == 0 or step == 1:
                kalan = (time.time() - t0) / step * (N - step) / 60
                print(f"adım {step}/{N} | kayıp {total:.4f} | lr {cfg['lr'] * f:.2e} | gnorm {gn:.2f} | kalan ~{kalan:.0f} dk", flush=True)
                yaz(step=step, loss=total, lr=cfg["lr"] * f, gnorm=gn)
            if step % every == 0 or step == N:
                r = evaluate(model, ev, cfg["batch_token"], device, ctx)
                yaz(step=step, eval=r)
                eval_oldu = True
                iyi = r["secim"] < best
                print(f"== eval {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in r.items()) + (" | EN İYİ, kaydedildi" if iyi else ""), flush=True)
                if iyi:
                    best, kotu = r["secim"], 0
                    save(step, best)
                else:
                    kotu += 1
                    if kotu >= cfg["sabir"]:
                        print("Eval kaybı düşmüyor; ezber başlamadan durduruldu.")
                        erken_dur = True
            son_adim = step
            kayit = cfg["kayit_adim"]
            if (kayit > 0 and step % kayit == 0) or eval_oldu:
                ckpt_kaydet(step)
            if (_duraklat["istendi"] or os.path.exists(duraklat_yolu)) and not erken_dur and step < N:
                duraklat_cik(step)
            if erken_dur:
                break
      except KeyboardInterrupt:
            duraklat_cik(son_adim)

    ckpt_kaydet(son_adim if son_adim else 0, bitti=True)
    ck = ckpt_yukle(os.path.join(out_dir, "best.pt"), map_location=device)
    model.load_state_dict(ck["model"])
    t = arac_testi(model, ev, tok, cfg["arac_testi"], device, ctx)
    print("Araç testi:", t)
    yaz(arac_testi=t, best_val=best, best_step=ck["step"])
    k = kimlik_testi(model, tok, device, ctx)
    print(f"Kimlik testi: {k['dogru']}/{k['toplam']} doğru" + "".join(f"\n  HATALI ({n}) {q} -> {c[:160]}" for q, n, c in k["hatali"]))
    yaz(kimlik_testi=k)
    model.eval()
    for s in SORULAR:
        sysm = "You are CaYaDev Tilvar." if s.startswith("What") else "Sen CaYaDev Tilvar'sın."
        o = greedy(model, tok.encode(render([{"role": "user", "content": s}], sysm, generate=True)).ids, device, ctx, 150)
        cevap = tok.decode([i for i in o if i not in STOP_IDS], skip_special_tokens=False)
        print(f"\nSen: {s}\nTilvar: {cevap}" + ("" if o and o[-1] in STOP_IDS else "  [durmadı]"))
        yaz(soru=s, cevap=cevap)
    for s in ("Ali'nin 15 elması vardı. 7 tanesini Cem'e verdi, sonra 4 elma aldı. Kaç elması oldu?", "Merhaba, nasılsın?"):
        o = greedy(model, tok.encode(render([{"role": "user", "content": s}], "Sen CaYaDev Tilvar'sın.", generate=True, dusun=True)).ids, device, ctx, 200)
        cevap = tok.decode([i for i in o if i not in STOP_IDS], skip_special_tokens=False)
        print(f"\n[düşünme açık] Sen: {s}\nTilvar: <|think|>{cevap}")
        yaz(soru=s, dusun=True, cevap=cevap)
    print(f"\nBitti: {os.path.join(out_dir, 'best.pt')} (adım {ck['step']}, eval {best:.4f})")


if __name__ == "__main__":
    main()
