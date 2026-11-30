import re
from typing import Any, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor


def _tokenize_bm25(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())


def _extract_embed_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    return output[0]


class BM25Retriever:
    def score(self, query: str, candidate_texts: List[str]) -> np.ndarray:
        if not candidate_texts:
            return np.array([], dtype=np.float32)
        tokenized_corpus = [_tokenize_bm25(t) for t in candidate_texts]
        if all(len(doc) == 0 for doc in tokenized_corpus):
            return np.zeros(len(candidate_texts), dtype=np.float32)
        bm25 = BM25Okapi(tokenized_corpus)
        q_tokens = _tokenize_bm25(query)
        scores = bm25.get_scores(q_tokens)
        return np.asarray(scores, dtype=np.float32)


class DenseTextRetriever:
    def __init__(self, model_name_or_path: str = "BAAI/bge-base-en-v1.5", device: str = "cpu"):
        self.device = device
        self.model = SentenceTransformer(model_name_or_path, device=device)

    @torch.inference_mode()
    def score(self, query: str, candidate_texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not candidate_texts:
            return np.array([], dtype=np.float32)
        q_emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        c_embs = self.model.encode(
            candidate_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.matmul(c_embs, q_emb).astype(np.float32)


class SigLIPVisualRetriever:
    def __init__(
        self,
        model_name_or_path: str = "google/siglip-base-patch16-384",
        device: str = "cpu",
    ):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path).to(device)
        self.model.eval()

    @torch.inference_mode()
    def score(
        self,
        query: str,
        candidate_images: List[Image.Image],
        batch_size: int = 16,
    ) -> np.ndarray:
        if not candidate_images:
            return np.array([], dtype=np.float32)

        text_inputs = self.processor(
            text=[query],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        q_feat = _extract_embed_tensor(self.model.get_text_features(**text_inputs))
        q_feat = F.normalize(q_feat, p=2, dim=-1)

        all_scores: List[np.ndarray] = []
        for start in range(0, len(candidate_images), batch_size):
            batch_imgs = candidate_images[start : start + batch_size]
            img_inputs = self.processor(images=batch_imgs, return_tensors="pt").to(self.device)
            img_feats = _extract_embed_tensor(self.model.get_image_features(**img_inputs))
            img_feats = F.normalize(img_feats, p=2, dim=-1)
            sims = torch.matmul(img_feats, q_feat.T).squeeze(-1).cpu().numpy()
            all_scores.append(np.atleast_1d(sims))

        return np.concatenate(all_scores, axis=0).astype(np.float32)


def compute_rrf(score_arrays: List[np.ndarray], k: int = 60) -> np.ndarray:
    """Computes Reciprocal Rank Fusion across multiple parallel retriever score vectors."""
    if not score_arrays:
        return np.array([], dtype=np.float32)
    n = len(score_arrays[0])
    rrf = np.zeros(n, dtype=np.float32)
    for scores in score_arrays:
        if scores is None or len(scores) != n:
            continue
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, n + 1)
        rrf += 1.0 / (k + ranks)
    return rrf