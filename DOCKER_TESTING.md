# How Docker Inference Testing Works (Simple Guide)

This guide explains, in plain language, how the `da25m591-sciegqa:latest` Docker image is tested, where the test data comes from, and what the input questions and output predictions look like.

---

## 1. Did We Already Download the Test Data?

**Yes.** Everything needed to run inference offline is already on your machine or inside the Docker image:

1. **Models & Trained Weights (baked into the Docker image):**
   When `da25m591-sciegqa:latest` was built, it automatically downloaded:
   - Your fine-tuned checkpoints from Hugging Face into `/app/checkpoints/` (`siglip_finetuned`, `reranker_finetuned`, `lgbm_ranker.txt`)
   - The base text embedding model (`BAAI/bge-base-en-v1.5`)
   - The OCR model (`RapidOCR`) for reading text inside figures and tables

2. **PDF Documents (Train vs. Test data already on your laptop):**
   Your local `data/pdfs/` folder has **628 cached arXiv PDFs** total—with **zero overlap** between the training and test datasets configured in `configs/pipeline.yaml`:
   - **624 PDFs from `Yuwh07/SciEGQA-Train`** (downloaded during training; `train.py` uses `split="train"` and splits a document-disjoint validation set from this dataset).
   - **4 PDFs from `Yuwh07/SciEGQA-Bench` (`split="test"`)**: `2311.07631.pdf`, `2405.09360.pdf`, `2406.05299.pdf`, and `2406.11528.pdf` (downloaded when running evaluation; the full `SciEGQA-Bench` test set has 1,623 rows across 80 unique PDFs, and the remaining 76 PDFs are fetched from arXiv only if evaluated on the full set).
   Because `data/` is listed in `.dockerignore`, those PDFs are **not** copied into the Docker image—instead, we mount your local `data/` folder into the container when running a test.

---

## 2. How Testing Works (Step by Step)

When you run `docker run ... da25m591-sciegqa:latest`, the container automatically starts the CLI `python -m src.inference.predict` (`ENTRYPOINT` in `Dockerfile`). Here is what happens from start to finish:

1. **Share folders with the container (`-v` mounts):**
   - Local `data/` → `/app/data` inside the container (so it can read your already-downloaded PDFs)
   - Local `tmp_infer/` (or `outputs/`) → `/app/tmp_infer` inside the container (so it can read your `input.jsonl` question file and save the predictions file back to your laptop)
2. **Load the question (`input.jsonl`):**
   `predict.py` reads each line of the input `.jsonl` file: the `question` and the `pdf_path` (for example `/app/data/pdfs/2303.13740.pdf`).
3. **Break the PDF into candidate regions:**
   Using PyMuPDF (`extract_pdf_regions`), the pipeline splits the PDF into candidate `text` paragraphs, `table` blocks, and `figure` regions with bounding boxes. For figures/tables, `RapidOCR` reads any text embedded in the image.
4. **Rank all regions in 3 stages (`SciEGQARanker`):**
   - **Stage 1 (Retrieval):** Scores every region using keyword matching (`BM25`), dense text similarity (`BAAI/bge-base-en-v1.5`), and visual-text matching (`siglip_finetuned`), then combines those rankings with Reciprocal Rank Fusion (RRF).
   - **Stage 2 (Reranking):** Takes the top 20 regions from Stage 1 and scores each `(question, region text)` pair more carefully with the fine-tuned cross-encoder (`reranker_finetuned`).
   - **Stage 3 (Final Fusion):** Feeds all scores plus region metadata (category, normalized area, whether the question mentions visual words) into `lgbm_ranker.txt` (`LightGBM`) to produce the final ranked list.
5. **Save predictions (`predictions.jsonl`):**
   Writes one JSON line per query containing the ordered list of candidate IDs and the per-stage scores for every region.

---

## 3. Examples from the Test Data (Questions & Output)

### Example A: Your `tmp_infer/input.jsonl` (Uses a `SciEGQA-Train` PDF + custom question)
- **File:** `tmp_infer/input.jsonl`
- **Dataset source:** `2303.13740.pdf` is from **`Yuwh07/SciEGQA-Train`** (not `SciEGQA-Bench`), downloaded during training (8 pages, 122 extracted regions; *"The first computer program"* by Raul Rojas).
- **Question:** `"What is the main experimental finding of this paper?"` — this is a custom placeholder question written in `tmp_infer/input.jsonl` (for comparison, row 0 for `2303.13740` in `SciEGQA-Train` is `"What year was the first computer program sketched by Charles Babbage?"`).
- **Input JSONL line:**
  ```json
  {"query_id": "test_1", "doc_id": "2303.13740", "pdf_path": "/app/data/pdfs/2303.13740.pdf", "question": "What is the main experimental finding of this paper?"}
  ```

### Example B: Real Unseen Test Data from `Yuwh07/SciEGQA-Bench` (`split="test"`)
- **Dataset source:** `2311.07631.pdf` is from **`Yuwh07/SciEGQA-Bench` (`test`)** (not in `SciEGQA-Train`), 28 pages, 255 extracted regions (*"The 4+1 Model of Data Science"* by Rafael C. Alvarado).
- **Question (Row 0 of `Yuwh07/SciEGQA-Bench`):**
  > `"In the figure, which letter uniquely receives two arrows, and from which letters do they come?"`
- **Input JSONL line:**
  ```json
  {"query_id": "q_test_1", "doc_id": "2311.07631", "question": "In the figure, which letter uniquely receives two arrows, and from which letters do they come?", "pdf_path": "/app/data/pdfs/2311.07631.pdf"}
  ```

### What the Output Looks Like
When inference finishes, each line in the output `.jsonl` file lists all candidate regions sorted from highest to lowest final score:

```json
{
  "query_id": "q_test_1",
  "doc_id": "2311.07631",
  "question": "In the figure, which letter uniquely receives two arrows, and from which letters do they come?",
  "ranked_candidate_ids": [
    "2311.07631_p6_t4",
    "2311.07631_p12_t2",
    "2311.07631_p4_t4"
  ],
  "predictions": [
    {
      "candidate_id": "2311.07631_p6_t4",
      "page_idx": 6,
      "category": "text",
      "rank": 1,
      "score": -3.59295,
      "bm25_score": 11.8779,
      "bge_score": 0.39,
      "siglip_score": -0.0217,
      "reranker_logit": -10.0
    }
  ]
}
```

---

## 4. How to Run the Test Yourself

To test using your `tmp_infer/input.jsonl` file and save results to `tmp_infer/predictions.jsonl`:

```bash
docker run --rm --platform linux/amd64 \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/tmp_infer:/app/tmp_infer" \
  da25m591-sciegqa:latest \
  --input /app/tmp_infer/input.jsonl \
  --output /app/tmp_infer/predictions.jsonl
```

### Performance Note on Mac vs. Linux GPU
- By default, `Dockerfile` sets `OMP_NUM_THREADS=1`, and on Apple Silicon Macs the `linux/amd64` container runs under CPU emulation. Scoring an entire 255-region PDF on 1 emulated CPU core takes several minutes.
- On a Linux machine with an NVIDIA GPU, remove `--platform linux/amd64` and add `--gpus all` so PyTorch runs on CUDA instead of emulated CPU.
