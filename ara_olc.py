# -*- coding: utf-8 -*-
"""
Ara eğitimin öncesi/sonrası ölçümü. Checkpoint'e yazmaz.
    python ara_olc.py --ckpt checkpoints/base_final/pre_decay.pt --ad once
    python ara_olc.py --ckpt checkpoints/sft/best.pt --ad sonra
islem1: 1-10 toplama/çarpma | islem2: eğitimde HİÇ geçmeyen iki basamaklı işlemler | akil: eğitimde geçmeyen mantık soruları (üretim)
olgu_*: doğru cevap, aynı türden 9 yanlış arasında en olası mı (gorulen: ara eğitimde var; sakli: yok)
xcopa/belebele/exams: dışarıdan bağımsız sınavlar | genel_kayip: normal metin (val.bin); YÜKSELİRSE eski bilgi zarar görüyor demektir
"""
import argparse
import json
import math
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--ad", default="")
ap.add_argument("--n", type=int, default=200, help="tür başına soru")
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--is_parcacigi", type=int, default=4)


def yukle(yol, device):
    import torch
    from model import GPT, GPTConfig, ckpt_yukle
    if os.path.basename(yol) in ("ckpt.pt", "best.pt") and "base_final" in yol:
        import subprocess    # train_sft içe alınmaz: içe alınınca CUDA_VISIBLE_DEVICES=-1 yapıp GPU'yu kapatıyor
        try:
            sonuc = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10)
        except FileNotFoundError:
            sonuc = None    # nvidia-smi yoksa GPU kontrolü atlanır
        if sonuc is not None:
            bos = float(sonuc.stdout.strip().splitlines()[0])
            if bos < 5000:
                sys.exit("Ön eğitim sürerken bu dosya açılmaz (Windows'ta kaydı bozabilir). pre_decay.pt kullanın.")
    ck = ckpt_yukle(yol, map_location="cpu", mmap=True)
    m = GPT(GPTConfig(**ck["model_config"]))
    m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()})
    del ck
    return m.float().to(device).eval()


ORNEK = {"islem": "Soru: 3 + 4 kaç eder?\nCevap: 7\n\nSoru: 12 + 5 kaç eder?\nCevap: 17\n\n", "akil": "Soru: Bugün salı. Yarın günlerden ne?\nCevap: Çarşamba\n\n",
         "olgu": "Soru: Fransa'nın para birimi nedir?\nCevap: Euro\n\nSoru: Su hangi iki elementten oluşur?\nCevap: hidrojen ve oksijen\n\n"}


def olc(m, tok, device, n):
    import numpy as np
    import torch
    rng = random.Random(1)

    def logp(istem, cevap):
        a, b = [0] + tok.encode(istem).ids, tok.encode(cevap).ids
        a = a[-(2040 - len(b)):]
        x = torch.tensor([a + b], device=device)
        y = x[:, 1:].clone()
        y[:, :len(a) - 1] = -1
        with torch.no_grad():
            return -float(m(x[:, :-1], y)[1])              # token başına ortalama

    def uret(istem, k):
        ids = [0] + tok.encode(istem).ids
        with torch.no_grad():
            o = m.generate(torch.tensor([ids], device=device), k, temperature=0, top_p=1.0, repetition_penalty=1.0, stop_ids={0})
        return tok.decode(o[0].tolist()[len(ids):])

    res = {}
    ev = [json.loads(l) for l in open(os.path.join(ROOT, "data/probes/ara_eval.jsonl"), encoding="utf-8")]
    for tur in ("islem1", "islem2", "akil", "olgu_gorulen", "olgu_sakli"):
        v = [x for x in ev if x["tur"] == tur]
        v = rng.sample(v, min(n, len(v)))
        ok = 0
        for x in v:
            bas = ORNEK[tur[:5] if tur[:5] == "islem" else tur[:4]] + f"Soru: {x['soru']}\n"
            if tur.startswith("olgu"):
                if len(x["yanlis"]) < 5:
                    continue
                p = [logp(bas + "Cevap:", " " + c) for c in [x["cevap"]] + x["yanlis"]]
                ok += p[0] == max(p)
            else:
                g = uret(bas + ("Cevap:" if tur != "akil" else ""), 8 if tur != "akil" else 90).split("\n\n")[0]
                g = g.split("Cevap:")[-1].strip().split("\n")[0].strip(" .").lower()
                ok += g == x["cevap"].lower() or tur != "akil" and re.sub(r".*=\s*", "", g) == x["cevap"]
        k = sum(1 for x in v if not tur.startswith("olgu") or len(x["yanlis"]) >= 5)
        res[tur] = round(100 * ok / max(1, k), 1)
        print(f"  {tur:14s} %{res[tur]}  ({k} soru)", flush=True)
    for ad in ("xcopa_tr", "belebele_tr", "exams_tr"):
        v = [json.loads(l) for l in open(os.path.join(ROOT, f"data/eval/clean/{ad}.jsonl"), encoding="utf-8")]
        ok = k = 0
        for x in rng.sample(v, min(n, len(v))):
            q, *s = re.split(r"\n(?=(?:\d|[A-E])\) )", x["question"])
            if len(s) < 2 or x["answer"] not in s:
                continue
            bas = (x.get("context", "") + "\n\n" if x.get("context") else "") + f"Soru: {q}\nCevap:"
            p = [logp(bas, " " + re.sub(r"^\S+\) ", "", c)) for c in s]
            ok += p[s.index(x["answer"])] == max(p)
            k += 1
        res[ad] = round(100 * ok / max(1, k), 1)
        print(f"  {ad:14s} %{res[ad]}  ({k} soru)", flush=True)
    d = np.memmap(os.path.join(ROOT, "data/tilvar_v48k/val.bin"), dtype=np.uint16, mode="r")
    t = []
    for i in range(max(8, n // 4)):
        a = np.array(d[i * 60000:i * 60000 + 1025], np.int64)
        with torch.no_grad():
            t.append(float(m(torch.from_numpy(a[None, :-1]).to(device), torch.from_numpy(a[None, 1:]).to(device))[1]))
    res["genel_kayip"] = round(sum(t) / len(t), 4)
    print(f"  genel_kayip    {res['genel_kayip']}", flush=True)
    return res


if __name__ == "__main__":
    a = ap.parse_args()
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, ROOT)
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from tokenizers import Tokenizer
    torch.set_num_threads(a.is_parcacigi)
    print(a.ckpt)
    res = olc(yukle(os.path.join(ROOT, a.ckpt), a.device), Tokenizer.from_file(os.path.join(ROOT, "tokenizer/tilvar_48k.json")), a.device, a.n)
    with open(os.path.join(ROOT, "data/probes/ara_sonuc.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"ad": a.ad, "ckpt": a.ckpt, "n": a.n, **res}, ensure_ascii=False) + "\n")
