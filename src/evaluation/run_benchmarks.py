import argparse
import json
import os
import time
from typing import Dict, List, Set

from src.data_extraction.dataset import QueryExample, load_hf_sciegqa
from src.evaluation.metrics import evaluate_predictions, reciprocal_rank
from src.inference.pipeline import SciEGQARanker


def evaluate_configuration(
    name: str,
    ranker: SciEGQARanker,
    examples: List[QueryExample],
    collect_errors: bool = False,
) -> Dict:
    all_ranked: List[List[str]] = []
    all_rel: List[Set[str]] = []
    failure_cases = []

    t0 = time.perf_counter()
    for ex in examples:
        rel_ids = {c.candidate_id for c in ex.candidates if c.is_relevant == 1}
        ranked = ranker.rank_candidates(ex)
        ranked_ids = [r["candidate_id"] for r in ranked]

        all_ranked.append(ranked_ids)
        all_rel.append(rel_ids)

        if collect_errors and rel_ids and reciprocal_rank(ranked_ids, rel_ids) < 0.2:
            gt_cands = [c for c in ex.candidates if c.candidate_id in rel_ids]
            failure_cases.append({
                "query_id": ex.query_id,
                "doc_id": ex.doc_id,
                "question": ex.question,
                "ground_truth": [
                    {"candidate_id": c.candidate_id, "category": c.category, "page_idx": c.page_idx, "text": (c.ocr_text or c.raw_text)[:200]}
                    for c in gt_cands
                ],
                "top_3_predicted": ranked[:3],
            })

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(examples))
    metrics = evaluate_predictions(all_ranked, all_rel, ks=(1, 3, 5, 10))
    metrics["Latency_ms"] = round(elapsed_ms, 2)
    return {"name": name, "metrics": metrics, "failures": failure_cases[:30]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pipeline.yaml")
    parser.add_argument("--checkpoints", type=str, default="checkpoints")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    examples = load_hf_sciegqa("Yuwh07/SciEGQA-Bench", split="test", max_samples=args.max_samples)
    print(f"Loaded {len(examples)} evaluation queries from SciEGQA-Bench.")

    configs = [
        ("Baseline 1: BM25 Only", {"no_visual": True, "no_reranker": True, "no_fusion": True}, False),
        ("Ablation: Without Text (Visual Only)", {"no_text": True, "no_reranker": True, "no_fusion": True}, False),
        ("Ablation: Without Visual (Text + Reranker)", {"no_visual": True, "no_fusion": True}, False),
        ("Ablation: Without Reranker (Stage 1 RRF)", {"no_reranker": True, "no_fusion": True}, False),
        ("Ablation: Without LightGBM Fusion", {"no_fusion": True}, False),
        ("Proposed: Full Hybrid + Reranker + LightGBM", {}, True),
    ]

    summary = []
    for label, ablation_flags, save_err in configs:
        print(f"\nRunning -> {label}")
        # For pure BM25 baseline, zero out dense weights cleanly by disabling dense scoring via temporary flag
        ranker = SciEGQARanker(
            config_path=args.config,
            checkpoints_dir=args.checkpoints,
            ablations=ablation_flags,
        )
        res = evaluate_configuration(label, ranker, examples, collect_errors=save_err)
        summary.append({"method": label, **res["metrics"]})
        print(res["metrics"])

        if save_err:
            err_path = os.path.join(args.output_dir, "error_analysis.json")
            with open(err_path, "w", encoding="utf-8") as f:
                json.dump(res["failures"], f, indent=2)
            print(f"Saved {len(res['failures'])} representative failure cases to {err_path}")

    table_path = os.path.join(args.output_dir, "benchmark_results.json")
    with open(table_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll benchmark results written to {table_path}")


if __name__ == "__main__":
    main()