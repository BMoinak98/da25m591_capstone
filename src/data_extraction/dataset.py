import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


@dataclass
class CandidateRegion:
    candidate_id: str
    doc_id: str
    page_idx: int
    bbox: List[float]  # [x1, y1, x2, y2]
    category: str = "text"  # "text", "table", "figure", etc.
    raw_text: str = ""
    ocr_text: str = ""
    caption: str = ""
    norm_area: float = 0.0
    crop_image: Optional[Image.Image] = None
    page_image: Optional[Image.Image] = None
    is_relevant: int = 0


@dataclass
class QueryExample:
    query_id: str
    doc_id: str
    question: str
    candidates: List[CandidateRegion] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _load_image_field(img_obj: Any, base_dir: Optional[Path] = None) -> Optional[Image.Image]:
    if img_obj is None:
        return None
    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, dict) and "bytes" in img_obj and img_obj["bytes"] is not None:
        import io
        return Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
    if isinstance(img_obj, str):
        p = Path(img_obj)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if p.exists():
            return Image.open(p).convert("RGB")
    return None


def _parse_hf_row(row: Dict[str, Any], idx: int) -> QueryExample:
    """
    Normalizes a row from Yuwh07/SciEGQA-Train or Yuwh07/SciEGQA-Bench into a QueryExample
    containing the full document candidate pool C = {c_1, ..., c_n}.
    """
    query_id = str(row.get("id") or row.get("question_id") or f"q_{idx}")
    doc_id = str(row.get("doc_id") or row.get("arxiv_id") or row.get("pdf_id") or f"doc_{idx}")
    question = str(row.get("question") or row.get("query") or "").strip()

    # Load page images if present on the row
    raw_pages = row.get("images") or row.get("page_images") or []
    if not raw_pages and row.get("image") is not None:
        raw_pages = [row["image"]]
    page_images = [_load_image_field(p) for p in raw_pages]

    # Collect ground-truth positive annotations (page_idx + bbox or candidate_id)
    gt_boxes: List[Tuple[int, List[float]]] = []
    gt_ids = set(str(x) for x in (row.get("relevant_ids") or row.get("answer_region_ids") or []))

    evidence_list = row.get("evidence") or row.get("evidences") or row.get("gt_regions") or []
    if not evidence_list and "bbox" in row:
        evidence_list = [{"page_idx": row.get("page_idx", 0), "bbox": row["bbox"]}]

    for ev in evidence_list:
        if isinstance(ev, dict):
            p_idx = int(ev.get("page_idx", ev.get("page", 0)))
            box = ev.get("bbox") or ev.get("box")
            if box is not None:
                gt_boxes.append((p_idx, [float(v) for v in box]))
            if "candidate_id" in ev or "id" in ev:
                gt_ids.add(str(ev.get("candidate_id") or ev.get("id")))

    # Parse candidate pool
    raw_candidates = row.get("candidates") or row.get("regions") or row.get("elements") or []
    candidates: List[CandidateRegion] = []

    for c_idx, cand in enumerate(raw_candidates):
        cid = str(cand.get("candidate_id") or cand.get("id") or f"{doc_id}_c{c_idx}")
        p_idx = int(cand.get("page_idx", cand.get("page", 0)))
        bbox = [float(v) for v in (cand.get("bbox") or cand.get("box") or [0, 0, 1, 1])]
        category = str(cand.get("category") or cand.get("type") or cand.get("label") or "text").lower()
        raw_text = str(cand.get("text") or cand.get("content") or "").strip()

        crop_img = _load_image_field(cand.get("crop_image") or cand.get("image"))
        page_img = page_images[p_idx] if 0 <= p_idx < len(page_images) else None

        is_rel = int(cand.get("is_relevant", 0))
        if cid in gt_ids:
            is_rel = 1
        elif gt_boxes:
            for gt_p, gt_b in gt_boxes:
                if gt_p == p_idx and _bbox_iou(bbox, gt_b) >= 0.5:
                    is_rel = 1
                    break

        candidates.append(
            CandidateRegion(
                candidate_id=cid,
                doc_id=doc_id,
                page_idx=p_idx,
                bbox=bbox,
                category=category,
                raw_text=raw_text,
                crop_image=crop_img,
                page_image=page_img,
                is_relevant=is_rel,
            )
        )

    return QueryExample(
        query_id=query_id,
        doc_id=doc_id,
        question=question,
        candidates=candidates,
        metadata={"num_pages": len(page_images)},
    )


def _bbox_iou(box_a: List[float], box_b: List[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def load_hf_sciegqa(
    dataset_name: str,
    split: str = "train",
    max_samples: Optional[int] = None,
) -> List[QueryExample]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    if max_samples is not None and max_samples < len(ds):
        ds = ds.select(range(max_samples))

    examples: List[QueryExample] = []
    for idx, row in enumerate(ds):
        ex = _parse_hf_row(row, idx)
        if ex.candidates:
            examples.append(ex)
    return examples


def split_by_document(
    examples: List[QueryExample],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[QueryExample], List[QueryExample]]:
    """Splits examples by document ID to prevent cross-split data leakage."""
    doc_ids = sorted(list({ex.doc_id for ex in examples}))
    rng = random.Random(seed)
    rng.shuffle(doc_ids)

    n_val = max(1, int(len(doc_ids) * val_ratio))
    val_docs = set(doc_ids[:n_val])

    train_ex = [ex for ex in examples if ex.doc_id not in val_docs]
    val_ex = [ex for ex in examples if ex.doc_id in val_docs]
    return train_ex, val_ex


def load_inference_file(input_path: str) -> List[QueryExample]:
    """Loads unseen test queries from a JSON or JSONL file for Docker inference."""
    path = Path(input_path)
    base_dir = path.parent

    if path.suffix.lower() == ".jsonl":
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        records = data if isinstance(data, list) else data.get("data", data.get("examples", []))

    examples: List[QueryExample] = []
    for idx, row in enumerate(records):
        # Resolve relative image paths on disk if provided as strings
        if "page_images" in row and isinstance(row["page_images"], list):
            row["page_images"] = [
                str(base_dir / p) if isinstance(p, str) and not os.path.isabs(p) else p
                for p in row["page_images"]
            ]
        for cand in row.get("candidates", []):
            for key in ("crop_image", "image"):
                if key in cand and isinstance(cand[key], str) and not os.path.isabs(cand[key]):
                    cand[key] = str(base_dir / cand[key])
        examples.append(_parse_hf_row(row, idx))
    return examples