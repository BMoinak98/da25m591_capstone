"""Standalone evaluation script for the Proposed 3-stage SciEGQA ranking pipeline."""

import os
import sys

# Enforce single-threaded OpenMP/BLAS before dlopen loads onnxruntime, torch, or lightgbm
if os.environ.get("OMP_NUM_THREADS") != "1":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import faulthandler

faulthandler.enable()

import argparse
import functools
import json
import time
from typing import Dict, List, Set

import lightgbm
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.data_extraction.dataset import QueryExample, load_hf_sciegqa
from src.evaluation.metrics import evaluate_predictions, reciprocal_rank
from src.inference.pipeline import SciEGQARanker

# Keep PyTorch strictly single-threaded so libomp never collides with onnxruntime/lightgbm
torch.set_num_threads(1)
torch.backends.mps.is_available = functools.wraps(torch.backends.mps.is_available)(
    lambda: False
)

_orig_predict = lightgbm.Booster.predict
lightgbm.Booster.predict = lambda self, data, *a, **kw: _orig_predict(
    self, data, *a, **{**kw, "num_threads": 1}
)

PRIOR_BENCHMARKS: List[Dict] = [
    {
        "method": "Baseline 1: BM25 Only",
        "MRR": 0.4731,
        "Recall@1": 0.3333,
        "nDCG@1": 0.3333,
        "Recall@3": 0.5,
        "nDCG@3": 0.4167,
        "Recall@5": 0.8333,
        "nDCG@5": 0.5529,
        "Recall@10": 0.8333,
        "nDCG@10": 0.5529,
        "Latency_ms": 8774.74,
    },
    {
        "method": "Ablation: Without Text (Visual Only)",
        "MRR": 0.4122,
        "Recall@1": 0.3333,
        "nDCG@1": 0.3333,
        "Recall@3": 0.3333,
        "nDCG@3": 0.3333,
        "Recall@5": 0.6667,
        "nDCG@5": 0.4623,
        "Recall@10": 0.6667,
        "nDCG@10": 0.4623,
        "Latency_ms": 82907.43,
    },
    {
        "method": "Ablation: Without Visual (Text + Reranker)",
        "MRR": 0.5464,
        "Recall@1": 0.5,
        "nDCG@1": 0.5,
        "Recall@3": 0.5,
        "nDCG@3": 0.5,
        "Recall@5": 0.5,
        "nDCG@5": 0.5,
        "Recall@10": 0.6667,
        "nDCG@10": 0.5594,
        "Latency_ms": 11984.19,
    },
]


def evaluate_proposed(ranker: SciEGQARanker, examples: List[QueryExample]) -> Dict:
    all_ranked: List[List[str]] = []
    all_rel: List[Set[str]] = []
    failure_cases: List[Dict] = []

    t0 = time.perf_counter()
    for idx, ex in enumerate(examples, start=1):
        q_start = time.perf_counter()
        rel_ids = {c.candidate_id for c in ex.candidates if c.is_relevant == 1}
        ranked = ranker.rank_candidates(ex)
        ranked_ids = [r["candidate_id"] for r in ranked]

        all_ranked.append(ranked_ids)
        all_rel.append(rel_ids)

        if rel_ids and reciprocal_rank(ranked_ids, rel_ids) < 0.2:
            gt_cands = [c for c in ex.candidates if c.candidate_id in rel_ids]
            failure_cases.append(
                {
                    "query_id": ex.query_id,
                    "doc_id": ex.doc_id,
                    "question": ex.question,
                    "ground_truth": [
                        {
                            "candidate_id": c.candidate_id,
                            "category": c.category,
                            "page_idx": c.page_idx,
                            "text": (c.ocr_text or c.raw_text)[:200],
                        }
                        for c in gt_cands
                    ],
                    "top_3_predicted": ranked[:3],
                }
            )

        q_sec = time.perf_counter() - q_start
        print(f"  ...Proposed scored {idx}/{len(examples)} queries ({q_sec:.1f}s)", flush=True)

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(examples))
    metrics = evaluate_predictions(all_ranked, all_rel, ks=(1, 3, 5, 10))
    metrics["Latency_ms"] = round(elapsed_ms, 2)
    return {"metrics": metrics, "failures": failure_cases[:30]}


def _resolve_path(path: str) -> str:
    """Resolve relative paths against CWD first, falling back to _REPO_ROOT."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    repo_candidate = os.path.join(_REPO_ROOT, path)
    return repo_candidate if os.path.exists(repo_candidate) else path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Proposed 3-Stage SciEGQA Ranker"
    )
    parser.add_argument(
        "--config", type=str, default=os.path.join(_REPO_ROOT, "configs", "pipeline.yaml")
    )
    parser.add_argument(
        "--checkpoints", type=str, default=os.path.join(_REPO_ROOT, "checkpoints")
    )
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument(
        "--output-dir", type=str, default=os.path.join(_REPO_ROOT, "outputs")
    )
    args = parser.parse_args()

    args.config = _resolve_path(args.config)
    args.checkpoints = _resolve_path(args.checkpoints)

    os.makedirs(args.output_dir, exist_ok=True)
    examples = load_hf_sciegqa(
        "Yuwh07/SciEGQA-Bench", split="test", max_samples=args.max_samples
    )
    print(f"Loaded {len(examples)} test queries for Proposed evaluation.", flush=True)

    ranker = SciEGQARanker(
        config_path=args.config,
        checkpoints_dir=args.checkpoints,
        ablations={},
    )
    res = evaluate_proposed(ranker, examples)

    err_path = os.path.join(args.output_dir, "error_analysis.json")
    with open(err_path, "w", encoding="utf-8") as f:
        json.dump(res["failures"], f, indent=2)

    summary = PRIOR_BENCHMARKS + [
        {"method": "Proposed: Full Hybrid + Reranker + LightGBM", **res["metrics"]}
    ]
    table_path = os.path.join(args.output_dir, "benchmark_results.json")
    with open(table_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL BENCHMARK RESULTS ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()