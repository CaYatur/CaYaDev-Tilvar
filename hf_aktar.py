# -*- coding: utf-8 -*-
"""
Tilvar checkpoint'ini Hugging Face klasör düzenine yazar (config.json, model.safetensors, tokenizer dosyaları).
llama.cpp'nin dönüştürücüsü (convert_hf_to_gguf.py, TilvarModel) bu klasörü okur; Hugging Face'e de bu klasör yüklenir.
    python hf_aktar.py --ckpt <kopya.pt> --out <klasör>
Checkpoint'in KOPYASI verilmeli: eğitimin yazdığı dosyalar doğrudan açılmaz.
Ağırlık adları model.py ile aynıdır; yalnız qkv ayrılır (q, k, v) ve optimizer atılır. Bağlı çıkış katmanı yazılmaz.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.abspath(__file__))
# Sohbet şablonu (sft_format.render ile aynı biçim). Sistem mesajı verilmezse varsayılanı eklenir: model kimliğini
# sistem mesajıyla öğrendi, sistemsiz sorularda kimliği karışıyor (sohbet testi 21.12.2026).
VARSAYILAN_SISTEM = "Sen CaYaDev Tilvar'sın."
SABLON = ("{{- '<|bos|>' -}}"
          "{%- if messages and messages[0]['role'] == 'system' -%}{%- set sis = messages[0]['content'] -%}{%- set ms = messages[1:] -%}"
          "{%- else -%}{%- set sis = \"" + VARSAYILAN_SISTEM + "\" -%}{%- set ms = messages -%}{%- endif -%}"
          "{{- '<|system|>' + sis + '<|end|>' -}}"
          "{%- for m in ms -%}{{- '\\n<|' + m['role'] + '|>' + m['content'] + '<|end|>' -}}{%- endfor -%}"
          "{%- if add_generation_prompt -%}{{- '\\n<|assistant|>' -}}{%- endif -%}")
OZEL = {"bos": "<|bos|>", "eos": "<|endoftext|>", "pad": "<|endoftext|>", "eot": "<|end|>"}   # ön eğitimde belge sonu <|endoftext|>, BOS eklenmez; sohbette tur sonu <|end|>


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    a = ap.parse_args()
    from model import ckpt_yukle
    ck = ckpt_yukle(a.ckpt, map_location="cpu", mmap=True)
    mc, sd = ck["model_config"], ck["model"]
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    for k in ("canon", "mtp_weight", "logit_softcap"):
        if mc.get(k):
            raise SystemExit(f"desteklenmeyen ayar: {k}={mc[k]}")
    if mc.get("attn_layers") or mc.get("mlp_type") != "relu2":
        raise SystemExit("yalnız tüm katmanları dikkatli, ReLU² MLP'li model desteklenir")
    L, C, H = mc["n_layer"], mc["n_embd"], mc["n_head"]
    hkv = mc.get("n_kv_head") or H
    hd = C // H
    kv = hkv * hd
    dt = getattr(torch, a.dtype)
    out = {}
    for k, v in sd.items():
        if k == "lm_head.weight":
            assert torch.equal(v, sd["tok_emb.weight"]), "çıkış katmanı bağlı değil"
            continue
        if k.endswith("attn.qkv.weight"):
            q, kk, vv = v.split([C, kv, kv], 0)
            p = k.removesuffix("qkv.weight")
            out[p + "q.weight"], out[p + "k.weight"], out[p + "v.weight"] = q, kk, vv
            continue
        out[k] = v
    out = {k: v.to(dt if v.dim() >= 2 else torch.float32).contiguous() for k, v in out.items()}
    ve_layers = sorted({0, 1, L - 2, L - 1} & set(range(L))) if mc.get("value_embed") else []
    tok = json.load(open(os.path.join(ROOT, "tokenizer", "tilvar_48k.json"), encoding="utf-8"))
    idx = {t["content"]: t["id"] for t in tok["added_tokens"]}
    cfg = {
        "architectures": ["TilvarForCausalLM"], "model_type": "tilvar",
        "vocab_size": mc["vocab_size"], "hidden_size": C, "num_hidden_layers": L, "num_attention_heads": H,
        "num_key_value_heads": hkv, "head_dim": hd, "intermediate_size": 4 * C, "hidden_act": "relu2",
        "max_position_embeddings": mc["block_size"], "rope_theta": mc["rope_theta"], "rope_style": "interleaved_pairs",
        "rms_norm_eps": 1e-6, "qk_norm": bool(mc.get("qk_norm")), "value_embed_layers": ve_layers,
        "unet_skip": bool(mc.get("unet_skip")), "tie_word_embeddings": True,
        "bos_token_id": idx[OZEL["bos"]], "eos_token_id": idx[OZEL["eos"]], "pad_token_id": idx[OZEL["pad"]],
        "eot_token_id": idx[OZEL["eot"]], "torch_dtype": a.dtype, "tilvar_tokens_seen": int(ck.get("tokens_seen", 0)),
    }
    os.makedirs(a.out, exist_ok=True)
    save_file(out, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w", encoding="utf-8"), indent=2)
    shutil.copy2(os.path.join(ROOT, "tokenizer", "tilvar_48k.json"), os.path.join(a.out, "tokenizer.json"))
    tc = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": OZEL["bos"], "eos_token": OZEL["eos"], "pad_token": OZEL["pad"],
          "add_bos_token": False, "add_prefix_space": False, "model_max_length": mc["block_size"], "clean_up_tokenization_spaces": False,
          "chat_template": SABLON}
    json.dump(tc, open(os.path.join(a.out, "tokenizer_config.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump({"bos_token": OZEL["bos"], "eos_token": OZEL["eos"], "pad_token": OZEL["pad"]},
              open(os.path.join(a.out, "special_tokens_map.json"), "w", encoding="utf-8"), indent=2)
    print(f"yazıldı: {a.out} | {sum(v.numel() for v in out.values()) / 1e6:.1f}M parametre | {len(out)} tensör | "
          f"katman {L}, değer gömmesi {ve_layers}, unet {cfg['unet_skip']}")


if __name__ == "__main__":
    main()
