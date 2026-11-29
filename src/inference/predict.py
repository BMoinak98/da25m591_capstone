import argparse
import json
import os

from src.data_extraction.dataset import load_inference_file
from src.inference.pipeline import SciEGQARanker


def main():
    parser = argparse.ArgumentParser(description="SciEGQA Region Ranking Inference CLI")
    parser.add_argument("--input", type=str, required=True, help="Path to input JSON or JSONL test file")
    parser.add_argument("--output", type=str, required=True, help="Path to output JSONL predictions file")
    parser.add_argument("--config", type=str, default="configs/pipeline.yaml", help="Path to pipeline YAML config")
    parser.add_argument("--checkpoints", type=str, default="checkpoints", help="Directory with trained weights")
    args = parser.parse_args()

    examples = load_inference_file(args.input)
    ranker = SciEGQARanker(config_path=args.config, checkpoints_dir=args.checkpoints)
    print(f"Loaded {len(examples)} test queries | Running on device: {ranker.device}")

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            ranked = ranker.rank_candidates(ex)
            record = {
                "query_id": ex.query_id,
                "doc_id": ex.doc_id,
                "question": ex.question,
                "ranked_candidate_ids": [r["candidate_id"] for r in ranked],
                "predictions": ranked,
            }
            f.write(json.dumps(record) + "\n")

    print(f"Saved ranked predictions to {args.output}")


if __name__ == "__main__":
    main()