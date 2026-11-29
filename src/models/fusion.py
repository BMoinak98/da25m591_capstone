import os
from typing import List, Optional

import lightgbm as lgb
import numpy as np

from src.data_extraction.dataset import CandidateRegion

VISUAL_QUERY_KEYWORDS = (
    "figure", "fig", "plot", "chart", "graph", "histogram",
    "diagram", "curve", "bar", "axis", "axes", "table", "row", "column"
)


class LGBMFusionRanker:
    def __init__(self, feature_names: Optional[List[str]] = None):
        self.feature_names = feature_names or [
            "bm25_score",
            "bge_score",
            "siglip_score",
            "rrf_score",
            "reranker_logit",
            "is_figure",
            "is_table",
            "is_text",
            "norm_area",
            "query_mentions_visual",
        ]
        self.booster: Optional[lgb.Booster] = None

    @staticmethod
    def build_feature_matrix(
        query: str,
        candidates: List[CandidateRegion],
        bm25_scores: np.ndarray,
        bge_scores: np.ndarray,
        siglip_scores: np.ndarray,
        rrf_scores: np.ndarray,
        reranker_logits: np.ndarray,
    ) -> np.ndarray:
        q_low = query.lower()
        mentions_visual = float(any(kw in q_low for kw in VISUAL_QUERY_KEYWORDS))

        # Per-query min-max normalization for raw BM25 to keep scale consistent across queries
        bm25_max = float(np.max(bm25_scores)) if len(bm25_scores) > 0 else 0.0
        bm25_norm = bm25_scores / bm25_max if bm25_max > 1e-6 else np.zeros_like(bm25_scores)

        rows = []
        for idx, cand in enumerate(candidates):
            cat = cand.category.lower()
            is_fig = float(any(k in cat for k in ("figure", "chart", "plot", "image")))
            is_tab = float("table" in cat)
            is_txt = float(not is_fig and not is_tab)

            rows.append([
                float(bm25_norm[idx]),
                float(bge_scores[idx]),
                float(siglip_scores[idx]),
                float(rrf_scores[idx]),
                float(reranker_logits[idx]),
                is_fig,
                is_tab,
                is_txt,
                float(cand.norm_area),
                mentions_visual,
            ])
        return np.asarray(rows, dtype=np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        groups_train: List[int],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        groups_val: Optional[List[int]] = None,
    ) -> None:
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 5, 10],
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        fit_kwargs = {"group": groups_train}
        if X_val is not None and y_val is not None and groups_val is not None and len(X_val) > 0:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_group"] = [groups_val]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=25, verbose=False)]

        ranker.fit(X_train, y_train, **fit_kwargs)
        self.booster = ranker.booster_

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            # Fallback to RRF + normalized reranker logit if booster not loaded
            return X[:, 3] + 0.1 * X[:, 4]
        return np.asarray(self.booster.predict(X), dtype=np.float32)

    def save(self, path: str) -> None:
        if self.booster is None:
            raise ValueError("Cannot save uninitialized LightGBM booster.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.booster.save_model(path)

    @classmethod
    def load(cls, path: str, feature_names: Optional[List[str]] = None) -> "LGBMFusionRanker":
        instance = cls(feature_names=feature_names)
        if os.path.exists(path):
            instance.booster = lgb.Booster(model_file=path)
        return instance