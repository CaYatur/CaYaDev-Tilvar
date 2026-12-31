# CaYaDev Tilvar

Tilvar is a small language model trained from scratch by CaYaDev. It chats in Turkish and English. This repository contains the chat app, the local server and the model code.

<!-- Screenshot: add docs/screenshot.png before publishing -->

Model weights: [Hugging Face](https://huggingface.co/CaYatur/Tilvar)

## Install (Windows)

Requirements: Windows 10 or 11 (64-bit), Python 3.10–3.13, about 8 GB RAM. An NVIDIA GPU is optional.

1. Install [Python](https://www.python.org/downloads/) and tick "Add python.exe to PATH".
2. Run `kur.bat` and choose CUDA (NVIDIA GPU) or CPU.
3. Download the model (see below).
4. Run `Tilvar.bat`. The browser opens at http://127.0.0.1:7860 when the server is ready.

`kisayol_olustur.bat` adds a desktop shortcut.

## Download the model

Download `tilvar-v1.pt` from the Hugging Face repository and save it as:

```
checkpoints\sft\best.pt
```

```bash
pip install huggingface_hub
hf download "CaYatur/Tilvar" tilvar-v1.pt --local-dir checkpoints/sft
move checkpoints\sft\tilvar-v1.pt checkpoints\sft\best.pt
```

The tokenizer is already included in `tokenizer/`.

Optional: document search and "search first, then answer" use local Wikipedia files. Without `data/raw/tr_wiki.jsonl` and `data/raw/en_wiki.jsonl` chat and the other tools still work, but document search is off.

## Usage

The default preset is balanced: temperature 0, repetition penalty 1.10, no repeated 4-gram, at most 320 tokens. The creative preset (temperature 0.3) writes with more variety but can make up facts.

The server listens on 127.0.0.1 only. To use another port: `set TILVAR_PORT=7861`, then run `Tilvar.bat`.

CPU engines are available for machines without a GPU:

```bash
python tilvar_sunucu.py --motor llamacpp --gguf export/tilvar-v1-Q8_0.gguf --device cpu
python tilvar_sunucu.py --motor onnx --onnx export/tilvar_fp32.onnx --device cpu
```

The llama.cpp engine runs inside this server through the llama.cpp library. It needs the DLLs in `llama_motor/` and a GGUF file (`gguf/tilvar-v1-Q8_0.gguf` on Hugging Face). The DLLs must be built from llama.cpp with the Tilvar patch; standard, unmodified llama.cpp will not load this GGUF.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | chat interface |
| GET | `/health` | server status |
| GET | `/api/bilgi` | model info and presets |
| POST | `/api/sohbet` | chat, streamed as NDJSON |
| POST | `/api/uret` | text completion, streamed as NDJSON |
| POST | `/completion` | raw Tilvar prompt, streamed as SSE |
| GET | `/v1/models` | OpenAI-compatible model list |
| POST | `/v1/chat/completions` | OpenAI-compatible chat, `stream: true` for SSE |

## Training and evaluation

- `train.py`: pretraining
- `train_sft.py`: chat fine-tuning
- `sample.py`: text generation from a checkpoint
- `hf_aktar.py`: export a checkpoint to the Hugging Face folder layout
- `ara_egitim.py`, `ortala.py`: continued training and checkpoint averaging
- `configs/`: training configurations

### Training from scratch

Training data and base/intermediate checkpoints are intentionally not included in this repository. To train your own model, supply your own data:

- **Pretraining:** Put UTF-8 JSONL files named `tr_*.jsonl` and `en_*.jsonl` in `data/raw/`, with one `{"text": "..."}` object per line. Run `python data/tokenize_corpus.py --tok tokenizer/tilvar_48k.json --raw_dir data/raw --out_dir data/tilvar_v48k` to create `train_tr.bin`, `train_en.bin` and `val.bin` (uint16 token ids). Then run `python train.py --config configs/base_final.json --mix_json "" --cooldown_mix_json ""`. For a single corpus, provide `train.bin` instead and make sure there is no `train_tr.bin`.
- **Grouped pretraining:** `configs/base_final.json` expects `data/mix_v2.json`, `data/mix_cooldown.json` and `data/tilvar_v48k/train_<group>.bin`, plus `val.bin`. Add `--groups` to the tokenization command and create both JSON mixture files, for example `{"tr": 0.6, "en": 0.4}`.
- **Chat fine-tuning:** `train_sft.py` expects `checkpoints/base_final/ckpt.pt` from your pretraining, plus `data/tilvar_sft/train.npz` and `eval.npz`. Override these with `--base_ckpt` and `--data_dir`. Format conversations with `sft_format.render` and create loss masks with `sft_format.loss_mask`. Each NPZ file contains concatenated token ids (`ids`), the corresponding `mask`, example boundaries `off` (starting at 0 and ending at `len(ids)`), one source index per example (`src`) and source `names`. To start from the published chat model, use `--base_ckpt checkpoints/sft/best.pt` and a separate output directory such as `--out_dir checkpoints/my_sft`.

Only load model files and checkpoints from sources you trust.

## Limitations

Tilvar has about 183M parameters and is experimental. It can make up facts when answering from memory, is weak on math word problems, does not reliably follow system prompts that change its persona, and writes short, weak stories. It is not suitable for medical, legal or other important decisions.

## License

Code: [Apache-2.0](LICENSE). Copyright 2026 Çağan Turgut (CaYaDev). Model weights: also Apache-2.0, see the [model card](https://huggingface.co/CaYatur/Tilvar).
