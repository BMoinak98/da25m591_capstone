import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
)

from src.data_extraction.dataset import QueryExample, load_hf_sciegqa, split_by_document
from src.data_extraction.preprocess import RegionPreprocessor
from src.models.fusion import LGBMFusionRanker
from src.models.reranker import CrossEncoderReranker
from src.models.retrievers import BM25Retriever, DenseTextRetriever, SigLIPVisualRetriever, compute_rrf
from src.training.loss import CrossEncoderRankingLoss, SymmetricContrastiveLoss


class SigLIPPairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, Image.Image]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[str, Image.Image]:
        return self.pairs[idx]


class RerankerPairDataset(Dataset):
    def __init__(self, triples: List[Tuple[str, str, int]]):
        self.triples = triples

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int) -> Tuple[str, str, int]:
        return self.triples[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_siglip(
    train_examples: List[QueryExample],
    model_name: str,
    save_dir: str,
    device: str,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 1e-5,
) -> None:
    pairs: List[Tuple[str, Image.Image]] = []
    for ex in train_examples:
        for cand in ex.candidates:
            if cand.is_relevant == 1 and cand.crop_image is not None:
                pairs.append((ex.question, cand.crop_image))

    if not pairs:
        print("Warning: No positive image pairs found for SigLIP; saving base pretrained weights.")
        AutoProcessor.from_pretrained(model_name).save_pretrained(save_dir)
        AutoModel.from_pretrained(model_name).save_pretrained(save_dir)
        return

    print(f"[SigLIP] Training on {len(pairs)} positive (query, region) pairs...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    criterion = SymmetricContrastiveLoss(temperature=0.07)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def collate_fn(batch):
        texts = [b[0] for b in batch]
        images = [b[1] for b in batch]
        t_in = processor(text=texts, padding="max_length", truncation=True, return_tensors="pt")
        i_in = processor(images=images, return_tensors="pt")
        return t_in, i_in

    loader = DataLoader(SigLIPPairDataset(pairs), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for t_in, i_in in loader:
            t_in = {k: v.to(device) for k, v in t_in.items()}
            i_in = {k: v.to(device) for k, v in i_in.items()}

            optimizer.zero_grad()
            t_feat = model.get_text_features(**t_in)
            i_feat = model.get_image_features(**i_in)
            loss = criterion(t_feat, i_feat)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        print(f"[SigLIP] Epoch {epoch}/{epochs} | Loss: {total_loss / max(1, len(loader)):.4f}")

    os.makedirs(save_dir, exist_ok=True)
    processor.save_pretrained(save_dir)
    model.save_pretrained(save_dir)
    print(f"[SigLIP] Saved checkpoint to {save_dir}")


def mine_hard_negatives_and_train_reranker(
    train_examples: List[QueryExample],
    bge_model_name: str,
    reranker_model_name: str,
    save_dir: str,
    device: str,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 2e-5,
    negatives_per_pos: int = 3,
) -> None:
    bm25 = BM25Retriever()
    dense = DenseTextRetriever(bge_model_name, device=device)

    triples: List[Tuple[str, str, int]] = []
    for ex in train_examples:
        cand_texts = [RegionPreprocessor.format_candidate_text(c) for c in ex.candidates]
        bm25_s = bm25.score(ex.question, cand_texts)
        bge_s = dense.score(ex.question, cand_texts)
        rrf_s = compute_rrf([bm25_s, bge_s])
        hard_order = np.argsort(-rrf_s)

        pos_indices = [i for i, c in enumerate(ex.candidates) if c.is_relevant == 1]
        neg_indices = [i for i in hard_order if ex.candidates[i].is_relevant == 0]

        for p_idx in pos_indices:
            triples.append((ex.question, cand_texts[p_idx], 1))
            for n_idx in neg_indices[:negatives_per_pos]:
                triples.append((ex.question, cand_texts[n_idx], 0))

    print(f"[Reranker] Training on {len(triples)} (query, candidate, label) pairs...")
    tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(reranker_model_name).to(device)
    criterion = CrossEncoderRankingLoss(pos_weight=float(negatives_per_pos))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def collate_fn(batch):
        pairs = [[b[0], b[1]] for b in batch]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        enc = tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt")
        return enc, labels

    loader = DataLoader(RerankerPairDataset(triples), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for enc, labels in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(**enc).logits.squeeze(-1)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        print(f"[Reranker] Epoch {epoch}/{epochs} | Loss: {total_loss / max(1, len(loader)):.4f}")

    os.makedirs(save_dir, exist_ok=True)
    tokenizer.save_pretrained(save_dir)
    model.save_pretrained(save_dir)
    print(f"[Reranker] Saved checkpoint to {save_dir}")


def train_lgbm_fusion(
    val_examples: List[QueryExample],
    cfg: dict,
    device: str,
) -> None:
    ckpt_dir = cfg["checkpoints"]["dir"]
    siglip_path = os.path.join(ckpt_dir, cfg["checkpoints"]["siglip_subdir"])
    reranker_path = os.path.join(ckpt_dir, cfg["checkpoints"]["reranker_subdir"])
    lgbm_path = os.path.join(ckpt_dir, cfg["checkpoints"]["lgbm_file"])

    bm25 = BM25Retriever()
    dense = DenseTextRetriever(cfg["models"]["dense_text"], device=device)
    siglip = SigLIPVisualRetriever(
        siglip_path if os.path.exists(siglip_path) else cfg["models"]["visual_encoder"],
        device=device,
    )
    reranker = CrossEncoderReranker(
        reranker_path if os.path.exists(reranker_path) else cfg["models"]["reranker"],
        device=device,
    )

    X_list, y_list, groups = [], [], []
    top_k = int(cfg["retrieval"]["stage1_top_k"])
    rrf_k = int(cfg["retrieval"]["rrf_k"])

    for ex in val_examples:
        if len(ex.candidates) < 2 or sum(c.is_relevant for c in ex.candidates) == 0:
            continue
        texts = [RegionPreprocessor.format_candidate_text(c) for c in ex.candidates]
        images = [c.crop_image for c in ex.candidates]

        bm25_s = bm25.score(ex.question, texts)
        bge_s = dense.score(ex.question, texts)
        siglip_s = siglip.score(ex.question, images)
        rrf_s = compute_rrf([bm25_s, bge_s, siglip_s], k=rrf_k)

        reranker_logits = np.full(len(ex.candidates), -10.0, dtype=np.float32)
        top_idx = np.argsort(-rrf_s)[:top_k]
        top_scores = reranker.score_pairs(ex.question, [texts[i] for i in top_idx])
        reranker_logits[top_idx] = top_scores

        feats = LGBMFusionRanker.build_feature_matrix(
            ex.question, ex.candidates, bm25_s, bge_s, siglip_s, rrf_s, reranker_logits
        )
        X_list.append(feats)
        y_list.append(np.array([c.is_relevant for c in ex.candidates], dtype=np.int32))
        groups.append(len(ex.candidates))

    split_idx = max(1, int(0.8 * len(X_list)))
    X_tr = np.vstack(X_list[:split_idx])
    y_tr = np.concatenate(y_list[:split_idx])
    g_tr = groups[:split_idx]

    X_va = np.vstack(X_list[split_idx:]) if split_idx < len(X_list) else None
    y_va = np.concatenate(y_list[split_idx:]) if split_idx < len(y_list) else None
    g_va = groups[split_idx:] if split_idx < len(groups) else None

    fusion = LGBMFusionRanker(feature_names=cfg.get("lgbm_features"))
    fusion.fit(X_tr, y_tr, g_tr, X_va, y_va, g_va)
    fusion.save(lgbm_path)
    print(f"[LightGBM] Saved meta-ranker to {lgbm_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pipeline.yaml")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "siglip", "reranker", "lgbm"])
    parser.add_argument("--max-train", type=int, default=4000, help="Subset size for fast Colab training")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--push-to-hub", type=str, default=None, help="HF repo id to upload checkpoints/")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seed"]))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using training device: {device}")

    raw_examples = load_hf_sciegqa(cfg["data"]["train_dataset"], split="train", max_samples=args.max_train)
    train_ex, val_ex = split_by_document(raw_examples, val_ratio=float(cfg["data"]["val_split_ratio"]), seed=int(cfg["seed"]))

    prep = RegionPreprocessor(
        padding_ratio=float(cfg["data"]["bbox_padding_ratio"]),
        image_size=int(cfg["data"]["image_size"]),
        use_ocr=True,
    )
    train_ex = [prep.prepare_example(ex) for ex in train_ex]
    val_ex = [prep.prepare_example(ex) for ex in val_ex]

    ckpt_dir = cfg["checkpoints"]["dir"]
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "siglip"):
        train_siglip(
            train_ex,
            cfg["models"]["visual_encoder"],
            os.path.join(ckpt_dir, cfg["checkpoints"]["siglip_subdir"]),
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    if args.stage in ("all", "reranker"):
        mine_hard_negatives_and_train_reranker(
            train_ex,
            cfg["models"]["dense_text"],
            cfg["models"]["reranker"],
            os.path.join(ckpt_dir, cfg["checkpoints"]["reranker_subdir"]),
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    if args.stage in ("all", "lgbm"):
        train_lgbm_fusion(val_ex, cfg, device=device)

    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.push_to_hub, exist_ok=True)
        api.upload_folder(folder_path=ckpt_dir, repo_id=args.push_to_hub, repo_type="model")
        print(f"Uploaded checkpoints to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()