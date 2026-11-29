import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

from src.data_extraction.dataset import QueryExample
from src.data_extraction.preprocess import RegionPreprocessor
from src.models.fusion import LGBMFusionRanker
from src.models.reranker import CrossEncoderReranker
from src.models.retrievers import BM25Retriever, DenseTextRetriever, SigLIPVisualRetriever, compute_rrf


class SciEGQARanker:
    def __init__(
        self,
        config_path: str = "configs/pipeline.yaml",
        checkpoints_dir: Optional[str] = None,
        device: Optional[str] = None,
        ablations: Optional[Dict[str, bool]] = None,
    ):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.ablations = ablations or {}
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        ckpt_dir = checkpoints_dir or self.cfg["checkpoints"]["dir"]
        siglip_ckpt = os.path.join(ckpt_dir, self.cfg["checkpoints"]["siglip_subdir"])
        reranker_ckpt = os.path.join(ckpt_dir, self.cfg["checkpoints"]["reranker_subdir"])
        lgbm_ckpt = os.path.join(ckpt_dir, self.cfg["checkpoints"]["lgbm_file"])

        self.preprocessor = RegionPreprocessor(
            padding_ratio=float(self.cfg["data"]["bbox_padding_ratio"]),
            image_size=int(self.cfg["data"]["image_size"]),
            use_ocr=not self.ablations.get("no_text", False),
        )

        self.bm25 = BM25Retriever()
        self.dense = (
            None
            if self.ablations.get("no_text", False)
            else DenseTextRetriever(self.cfg["models"]["dense_text"], device=self.device)
        )
        self.siglip = (
            None
            if self.ablations.get("no_visual", False)
            else SigLIPVisualRetriever(
                siglip_ckpt if os.path.exists(siglip_ckpt) else self.cfg["models"]["visual_encoder"],
                device=self.device,
            )
        )
        self.reranker = (
            None
            if self.ablations.get("no_reranker", False)
            else CrossEncoderReranker(
                reranker_ckpt if os.path.exists(reranker_ckpt) else self.cfg["models"]["reranker"],
                device=self.device,
            )
        )
        self.fusion = (
            None
            if self.ablations.get("no_fusion", False)
            else LGBMFusionRanker.load(lgbm_ckpt, feature_names=self.cfg.get("lgbm_features"))
        )

    def rank_candidates(self, example: QueryExample) -> List[Dict[str, Any]]:
        if not example.candidates:
            return []

        example = self.preprocessor.prepare_example(example)
        n = len(example.candidates)
        texts = [RegionPreprocessor.format_candidate_text(c) for c in example.candidates]
        images = [c.crop_image for c in example.candidates]

        # Stage 1: Parallel modality scoring
        if self.ablations.get("no_text", False):
            bm25_s = np.zeros(n, dtype=np.float32)
            bge_s = np.zeros(n, dtype=np.float32)
        else:
            bm25_s = self.bm25.score(example.question, texts)
            bge_s = self.dense.score(example.question, texts)

        if self.ablations.get("no_visual", False):
            siglip_s = np.zeros(n, dtype=np.float32)
        else:
            siglip_s = self.siglip.score(example.question, images)

        active_streams = []
        if not self.ablations.get("no_text", False):
            active_streams.extend([bm25_s, bge_s])
        if not self.ablations.get("no_visual", False):
            active_streams.append(siglip_s)

        rrf_s = compute_rrf(active_streams, k=int(self.cfg["retrieval"]["rrf_k"]))

        # Stage 2: Cross-encoder reranking on top-K Stage 1 candidates
        reranker_logits = np.full(n, -10.0, dtype=np.float32)
        if self.reranker is not None and not self.ablations.get("no_text", False):
            top_k = min(n, int(self.cfg["retrieval"]["stage1_top_k"]))
            top_idx = np.argsort(-rrf_s)[:top_k]
            top_scores = self.reranker.score_pairs(example.question, [texts[i] for i in top_idx])
            reranker_logits[top_idx] = top_scores

        # Stage 3: LightGBM multimodal + metadata fusion (or fallback)
        if self.fusion is not None and self.fusion.booster is not None:
            feats = LGBMFusionRanker.build_feature_matrix(
                example.question, example.candidates, bm25_s, bge_s, siglip_s, rrf_s, reranker_logits
            )
            final_scores = self.fusion.predict(feats)
        elif self.reranker is not None and not self.ablations.get("no_text", False):
            final_scores = rrf_s + 0.05 * np.maximum(reranker_logits, -5.0)
        else:
            final_scores = rrf_s

        order = np.argsort(-final_scores)
        ranked_results: List[Dict[str, Any]] = []
        for rank_pos, idx in enumerate(order, start=1):
            cand = example.candidates[int(idx)]
            ranked_results.append({
                "candidate_id": cand.candidate_id,
                "page_idx": cand.page_idx,
                "category": cand.category,
                "rank": rank_pos,
                "score": round(float(final_scores[idx]), 6),
                "bm25_score": round(float(bm25_s[idx]), 4),
                "bge_score": round(float(bge_s[idx]), 4),
                "siglip_score": round(float(siglip_s[idx]), 4),
                "reranker_logit": round(float(reranker_logits[idx]), 4),
            })
        return ranked_results