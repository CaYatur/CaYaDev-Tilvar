# -*- coding: utf-8 -*-
"""
CaYaDev Dil Modeli - bir checkpoint'ten metin üretir.

Kullanım:
    python sample.py --ckpt checkpoints/sft/best.pt --prompt "Bir varmış bir yokmuş"
    python sample.py --ckpt checkpoints/sft/best.pt --prompt "Once upon a time" --tokens 200 --temp 0.7
"""
import argparse
import os

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig, ckpt_yukle

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft/best.pt")
    ap.add_argument("--tok", default="tokenizer/tilvar_48k.json", help="tokenizer dosyası")
    ap.add_argument("--prompt", default="Türkiye'nin en büyük şehri")
    ap.add_argument("--tokens", type=int, default=150)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--rep", type=float, default=1.1, help="tekrar cezası")
    ap.add_argument("--n", type=int, default=1, help="kaç örnek")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = ckpt_yukle(os.path.join(ROOT, args.ckpt), map_location=device)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_file(os.path.join(ROOT, args.tok))

    ids = torch.tensor([tok.encode(args.prompt).ids], device=device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    for i in range(args.n):
        with ctx:
            out = model.generate(ids, args.tokens, temperature=args.temp, top_k=args.top_k,
                                 top_p=args.top_p, repetition_penalty=args.rep, stop_ids={0})
        print(f"--- örnek {i+1} (adım {ck['step']}) ---")
        print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
