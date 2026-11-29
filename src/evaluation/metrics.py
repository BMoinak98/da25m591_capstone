import math
from typing import Dict, Iterable, List, Sequence, Set


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = set(ranked_ids[:k])
    hits = len(top_k.intersection(relevant_ids))
    return hits / float(len(relevant_ids))


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    for idx, cid in enumerate(ranked_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / float(idx)
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for idx, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_predictions(
    all_ranked_ids: List[Sequence[str]],
    all_relevant_ids: List[Set[str]],
    ks: Iterable[int] = (1, 3, 5, 10),
) -> Dict[str, float]:
    ks = list(ks)
    totals: Dict[str, float] = {"MRR": 0.0}
    for k in ks:
        totals[f"Recall@{k}"] = 0.0
        totals[f"nDCG@{k}"] = 0.0

    valid_queries = 0
    for ranked, rel in zip(all_ranked_ids, all_relevant_ids):
        if not rel:
            continue
        valid_queries += 1
        totals["MRR"] += reciprocal_rank(ranked, rel)
        for k in ks:
            totals[f"Recall@{k}"] += recall_at_k(ranked, rel, k)
            totals[f"nDCG@{k}"] += ndcg_at_k(ranked, rel, k)

    if valid_queries == 0:
        return totals
    return {metric: round(val / valid_queries, 4) for metric, val in totals.items()}