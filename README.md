# CaYaDev Tilvar

Tilvar is a small language model trained from scratch by CaYaDev. It chats in Turkish and English. This repository contains the chat app, the local server and the model code.

<!-- Screenshot: add docs/screenshot.png before publishing -->

Model weights: [Hugging Face](https://huggingface.co/<hf-kullanici>/Tilvar)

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
hf download "<hf-kullanici>/Tilvar" tilvar-v1.pt --local-dir checkpoints/sft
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

## Limitations

Tilvar has about 183M parameters and is experimental. It can make up facts when answering from memory, is weak on math word problems, does not reliably follow system prompts that change its persona, and writes short, weak stories. It is not suitable for medical, legal or other important decisions.

## License

Code: [Apache-2.0](LICENSE). Copyright 2026 Çağan Turgut (CaYaDev). Model weights: also Apache-2.0, see the [model card](https://huggingface.co/<hf-kullanici>/Tilvar).
