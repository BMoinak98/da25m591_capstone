# Document/Region Ranking for Question-Grounded Evidence Retrieval (SciEGQA)

PG Diploma Capstone Project — Department of Data Science and Artificial Intelligence, IIT Madras.

## Overview
This repository implements a three-stage multimodal retrieve-and-rerank system for ranking fine-grained scientific document regions (`text`, `table`, `figure`) in response to a natural language question:
1. **Stage 1 (Hybrid Multimodal Retrieval):** Combines lexical (`BM25`), dense text (`BAAI/bge-base-en-v1.5` over `RapidOCR` + nearest-caption context), and fine-tuned visual-text representations (`google/siglip-base-patch16-384` over padded region crops) via Reciprocal Rank Fusion (RRF).
2. **Stage 2 (Neural Cross-Encoder Reranking):** Refines the top-20 Stage 1 candidates using a hard-negative fine-tuned `BAAI/bge-reranker-base` cross-encoder.
3. **Stage 3 (Learning-to-Rank Fusion):** Integrates retrieval scores, cross-encoder logits, and spatial/category metadata using a `LightGBM` (`lambdarank`) meta-ranker.

## Resource Requirements
* **Training (Google Colab / Cloud GPU):** 1× NVIDIA GPU (T4 / L4 / A100, ≥ 15 GB VRAM), 16 GB System RAM.
* **Inference (Recommended GPU):** 1× NVIDIA GPU (≥ 6 GB VRAM, CUDA 12.x), 8 GB System RAM.
* **Inference (Minimum CPU Fallback):** 4 vCPUs (`linux/amd64`), 8 GB System RAM (automatically falls back to CPU when `--gpus all` is omitted).

## Local Setup & Training (Colab / GPU)
```bash
pip install -r requirements.txt -r requirements-train.txt

# Train SigLIP visual encoder, fine-tune cross-encoder with hard negatives, and fit LightGBM fusion
python -m src.training.train \
  --config configs/pipeline.yaml \
  --stage all \
  --max-train 4000 \
  --epochs 2 \
  --push-to-hub YOUR_HF_USER/sciegqa-checkpoints

# Run Baselines, Ablations, and Error Analysis on SciEGQA-Bench
python -m src.evaluation.run_benchmarks \
  --config configs/pipeline.yaml \
  --checkpoints checkpoints \
  --output-dir outputs