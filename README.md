# Phi-3-mini QLoRA Fine-Tuning (3.8B) – Full End-to-End Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1mLBrbGIoGg0HLqQYgADO-_Rr20bN32ry?usp=sharing)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Model-yellow)](https://huggingface.co/parama123/phi3-mini-qlora-guanaco)
[![CI](https://github.com/paramashiva123/phi3-mini-qlora-finetune/actions/workflows/test-inference.yml/badge.svg)](https://github.com/paramashiva123/phi3-mini-qlora-finetune/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Fine-tuned Microsoft `Phi-3-mini-4k-instruct` (3.8B) using QLoRA on Google Colab (T4 GPU, 16GB VRAM).**  
> Full **reproducible**, **production-grade**, **100% free** pipeline with **CI/CD**, **modular code**, and **Hugging Face deployment**.

---

## Features

| Feature | Details |
|-------|--------|
| **Model** | `microsoft/Phi-3-mini-4k-instruct` (3.8B) |
| **Method** | **QLoRA** – 4-bit (NF4) + LoRA (r=64) via `PEFT` |
| **Memory** | Reduced from **~30GB → <14GB** (fits in Colab T4) |
| **Dataset** | [`mlabonne/guanaco-llama2-1k`](https://huggingface.co/datasets/mlabonne/guanaco-llama2-1k) – 1,000 high-quality instruction pairs |
| **Training** | 3 epochs, batch size 4 (grad accum 4), AdamW 32-bit |
| **Adapter** | [`parama123/phi3-mini-qlora-guanaco`](https://huggingface.co/parama123/phi3-mini-qlora-guanaco) |
| **Inference** | Local & Colab-ready with `pipeline()` |
| **CI/CD** | GitHub Actions – auto-runs on every push (CPU-safe) |
| **Cost** | **$0** – All free tier (Colab, HF, GitHub) |

---

## Run in 3 Minutes (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1mLBrbGIoGg0HLqQYgADO-_Rr20bN32ry?usp=sharing)

1. Click **"Open in Colab"**
2. Run all cells
3. Train → Save → Push to HF
4. Test inference

---

## Local Training

```bash
pip install -r requirements.txt
python scripts/train.py