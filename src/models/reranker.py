from typing import List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class CrossEncoderReranker:
    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-reranker-base",
        device: str = "cpu",
        max_length: int = 512,
    ):
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path).to(device)
        self.model.eval()

    @torch.inference_mode()
    def score_pairs(
        self,
        query: str,
        candidate_texts: List[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        if not candidate_texts:
            return np.array([], dtype=np.float32)

        scores: List[np.ndarray] = []
        for start in range(0, len(candidate_texts), batch_size):
            batch_texts = candidate_texts[start : start + batch_size]
            pairs = [[query, txt] for txt in batch_texts]
            encoded = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**encoded).logits.squeeze(-1).cpu().numpy()
            scores.append(np.atleast_1d(logits))

        return np.concatenate(scores, axis=0).astype(np.float32)