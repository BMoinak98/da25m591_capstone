# Document/Region Ranking for Question-Grounded Evidence Retrieval (SciEGQA)

## Overview

This repository implements a three-stage multimodal retrieve-and-rerank system for ranking fine-grained scientific document regions (`text`, `table`, `figure`) in response to a natural language question:

1. **Stage 1 (Hybrid Multimodal Retrieval):** Combines lexical (`BM25`), dense text (`BAAI/bge-base-en-v1.5` over `RapidOCR` + nearest-caption context), and fine-tuned visual-text representations (`google/siglip-base-patch16-384` over padded region crops) via Reciprocal Rank Fusion (RRF).

2. **Stage 2 (Neural Cross-Encoder Reranking):** Refines the top-20 Stage 1 candidates using a hard-negative fine-tuned `BAAI/bge-reranker-base` cross-encoder.

3. **Stage 3 (Learning-to-Rank Fusion):** Integrates retrieval scores, cross-encoder logits, and spatial/category metadata using a `LightGBM` (`lambdarank`) meta-ranker.

## Resource Requirements

* **Training (Google Colab / Cloud GPU):** 1× NVIDIA GPU (T4 / L4 / A100, $\ge 15\text{ GB}$ VRAM), $16\text{ GB}$ System RAM.

* **Inference (Recommended GPU):** 1× NVIDIA GPU ($\ge 6\text{ GB}$ VRAM, CUDA 12.4+), $8\text{ GB}$ System RAM.

* **Inference (Minimum CPU Fallback):** 4 vCPUs (`linux/amd64`), $8\text{ GB}$ System RAM (automatically falls back to CPU when `--gpus all` is omitted).

* **Network / Ports:** Port `7860` exposed for the interactive Web UI and HTTP inference API.

## Local Setup & Training (Colab / GPU)

1. **Install Dependencies:**

   ```bash
   pip install -r requirements.txt -r requirements-train.txt
   ```

2. **Train All Three Stages:**
   Fine-tune the SigLIP visual encoder, train the cross-encoder with hard negatives, and fit the LightGBM fusion ranker:

   ```bash
   python -m src.training.train \
     --config configs/pipeline.yaml \
     --stage all \
     --max-train 4000 \
     --epochs 2 \
     --push-to-hub YOUR_HF_USER/sciegqa-checkpoints
   ```

3. **Run Benchmarks & Ablations:**
   Evaluate baselines, component ablations, and error cases on `SciEGQA-Bench`:

   ```bash
   python -m src.evaluation.run_benchmarks \
     --config configs/pipeline.yaml \
     --checkpoints checkpoints \
     --output-dir outputs
   ```

## Docker Build & Execution

The Docker image (`da25m591-sciegqa:latest`) packages all runtime dependencies, base encoders (`BAAI/bge-base-en-v1.5`, `RapidOCR`), and fine-tuned checkpoints into a single reproducible container.

### 1. Build the Docker Image

Pass your Hugging Face repository and BuildKit secret token at build time so checkpoints are downloaded cleanly without leaking credentials into image layers:

```bash
DOCKER_BUILDKIT=1 docker build \
  --build-arg HF_REPO=YOUR_HF_USER/sciegqa-checkpoints \
  --secret id=hf_token,env=HF_TOKEN \
  -t da25m591-sciegqa:latest .
```

## Quick Start with Pre-Built Docker Image

A pre-built container image (including all dependencies and fine-tuned checkpoints) is published on GitHub Container Registry.

### 1. Pull the Image
```bash
docker pull ghcr.io/bmoinak98/da25m591-sciegqa:latest
```

### 2. Run Interactive Web UI & HTTP API

Both `predict.py` and `ui.py` live inside the same image. To launch the interactive Web UI container (`sciegqa-ui`), override the default entrypoint and map port `7860`:

```bash
# Run on CPU (default fallback)
docker run -d \
  --name sciegqa-ui \
  -p 7860:7860 \
  --entrypoint python \
  da25m591-sciegqa:latest \
  -m src.inference.ui

# Run with NVIDIA GPU acceleration (requires NVIDIA Container Toolkit)
docker run -d \
  --gpus all \
  --name sciegqa-ui \
  -p 7860:7860 \
  --entrypoint python \
  da25m591-sciegqa:latest \
  -m src.inference.ui
```

*(Optional)* Mount a local directory containing PDF papers to `/app/data/pdfs` so they appear in the UI's cached PDF selector:

```bash
docker run -d \
  --name sciegqa-ui \
  -p 7860:7860 \
  -v $(pwd)/data/pdfs:/app/data/pdfs \
  --entrypoint python \
  da25m591-sciegqa:latest \
  -m src.inference.ui
```

#### Accessing the Model via Web UI & REST Endpoints

Once `sciegqa-ui` is running:

* **Interactive Browser UI:** Open **`http://localhost:7860`** to upload a PDF (or choose a cached PDF), enter a natural language question, filter by page numbers, and inspect top-$k$ ranked evidence regions along with visual crops and per-stage scores.

* **Health & Device Check (`GET /health`):**

  ```bash
  curl http://localhost:7860/health
  ```

* **Programmatic Inference (`POST /api/predict`):**

  ```bash
  curl -X POST http://localhost:7860/api/predict \
    -F "pdf_file=@/path/to/paper.pdf" \
    -F "question=Which table reports the ablation study results?" \
    -F "top_k=5"
  ```

### 3. Run Batch CLI Inference (Default Entrypoint)

By default, running the image executes `python -m src.inference.predict` for automated offline evaluation on JSON or JSONL test sets:

```bash
# CPU batch inference
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  da25m591-sciegqa:latest \
  --input /app/data/test.jsonl \
  --output /app/outputs/predictions.jsonl

# GPU batch inference
docker run --rm --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  da25m591-sciegqa:latest \
  --input /app/data/test.jsonl \
  --output /app/outputs/predictions.jsonl
```

#### Output Format

Each line in `predictions.jsonl` contains the ordered candidate IDs and detailed stage scores:

```json
{
  "query_id": "q_001",
  "doc_id": "2311.07631",
  "question": "In the figure, which letter uniquely receives two arrows?",
  "ranked_candidate_ids": ["p3_fig_1", "p3_text_4", "..."],
  "predictions": [
    {
      "rank": 1,
      "candidate_id": "p3_fig_1",
      "category": "figure",
      "page_idx": 3,
      "score": 0.9412,
      "bm25_score": 4.21,
      "bge_score": 0.78,
      "siglip_score": 0.86,
      "reranker_logit": 3.45
    }
  ]
}
```

## References

* **Dataset & Benchmark:** Yu et al., *SciEGQA: Fine-Grained Evidence-Grounded Question Answering on Scientific Documents* ([arXiv:2511.15090](https://arxiv.org/abs/2511.15090)) — [SciEGQA-Bench](https://huggingface.co/datasets/Yuwh07/SciEGQA-Bench) | [SciEGQA-Train](https://huggingface.co/datasets/Yuwh07/SciEGQA-Train).