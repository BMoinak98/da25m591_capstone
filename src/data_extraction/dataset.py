import io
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


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, (list, tuple)):
        return _safe_int(val[0], default) if len(val) > 0 else default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _normalize_boxes(raw_box: Any) -> List[List[float]]:
    """
    Normalizes flat [x1,y1,x2,y2], polygon [[x,y],...], JSON strings,
    or nested lists of boxes into [[x1,y1,x2,y2], ...].
    """
    if raw_box is None:
        return []
    if isinstance(raw_box, str):
        try:
            raw_box = json.loads(raw_box)
        except Exception:
            return []
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) == 0:
        return []

    # Flat list of numbers: [x1, y1, x2, y2] or flat polygon [x1, y1, x2, y2, ...]
    if all(isinstance(v, (int, float)) for v in raw_box):
        if len(raw_box) == 4:
            return [[float(v) for v in raw_box]]
        if len(raw_box) >= 6 and len(raw_box) % 2 == 0:
            xs = [float(raw_box[i]) for i in range(0, len(raw_box), 2)]
            ys = [float(raw_box[i + 1]) for i in range(0, len(raw_box), 2)]
            return [[min(xs), min(ys), max(xs), max(ys)]]
        return []

    # Nested list/tuple
    if all(isinstance(el, (list, tuple)) for el in raw_box):
        # Polygon [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        if (
            len(raw_box) >= 3
            and all(len(el) == 2 and all(isinstance(c, (int, float)) for c in el) for el in raw_box)
        ):
            xs = [float(pt[0]) for pt in raw_box]
            ys = [float(pt[1]) for pt in raw_box]
            return [[min(xs), min(ys), max(xs), max(ys)]]

        # List of boxes [[x1, y1, x2, y2], ...]
        boxes: List[List[float]] = []
        for sub in raw_box:
            boxes.extend(_normalize_boxes(sub))
        return boxes

    return []


def _load_image_field(img_obj: Any, base_dir: Optional[Path] = None) -> Optional[Image.Image]:
    if img_obj is None:
        return None
    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, dict) and "bytes" in img_obj and img_obj["bytes"] is not None:
        return Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
    if isinstance(img_obj, str):
        p = Path(img_obj)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if p.exists():
            return Image.open(p).convert("RGB")
    return None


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


def _extract_gt_boxes(row: Dict[str, Any]) -> Tuple[List[Tuple[int, List[float]]], set]:
    gt_boxes: List[Tuple[int, List[float]]] = []
    gt_ids = set(
        str(x)
        for x in (row.get("relevant_ids") or row.get("answer_region_ids") or row.get("gt_ids") or [])
    )

    evidence_list = row.get("evidence") or row.get("evidences") or row.get("gt_regions") or []
    if isinstance(evidence_list, str):
        try:
            evidence_list = json.loads(evidence_list)
        except Exception:
            evidence_list = []

    if evidence_list:
        for ev in evidence_list:
            if isinstance(ev, dict):
                raw_p = ev.get("page_idx", ev.get("page", ev.get("page_id", 0)))
                raw_b = ev.get("bbox") or ev.get("box") or ev.get("bboxes")
                norm_bs = _normalize_boxes(raw_b)
                if isinstance(raw_p, (list, tuple)) and len(raw_p) == len(norm_bs):
                    for p_item, b_item in zip(raw_p, norm_bs):
                        gt_boxes.append((_safe_int(p_item, 0), b_item))
                else:
                    p_idx = _safe_int(raw_p, 0)
                    for b_item in norm_bs:
                        gt_boxes.append((p_idx, b_item))
                if "candidate_id" in ev or "id" in ev:
                    gt_ids.add(str(ev.get("candidate_id") or ev.get("id")))
            else:
                for b_item in _normalize_boxes(ev):
                    gt_boxes.append((0, b_item))
    else:
        raw_b = row.get("bbox") or row.get("bboxes") or row.get("gt_bbox")
        raw_p = row.get("page_idx", row.get("page", row.get("page_ids", 0)))
        norm_bs = _normalize_boxes(raw_b)
        if isinstance(raw_p, (list, tuple)) and len(raw_p) == len(norm_bs):
            for p_item, b_item in zip(raw_p, norm_bs):
                gt_boxes.append((_safe_int(p_item, 0), b_item))
        else:
            p_idx = _safe_int(raw_p, 0)
            for b_item in norm_bs:
                gt_boxes.append((p_idx, b_item))

    return gt_boxes, gt_ids


def _extract_raw_candidates(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("candidates", "regions", "elements", "layout", "blocks", "chunks"):
        val = row.get(key)
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except Exception:
                val = None
        if isinstance(val, list) and len(val) > 0:
            return val

    # Fallback: parallel list columns (e.g., candidate_bboxes, candidate_texts)
    cand_boxes = row.get("candidate_bboxes") or row.get("region_bboxes") or []
    if isinstance(cand_boxes, list) and len(cand_boxes) > 0:
        cand_texts = row.get("candidate_texts") or row.get("region_texts") or [""] * len(cand_boxes)
        cand_types = row.get("candidate_types") or row.get("region_types") or ["text"] * len(cand_boxes)
        cand_pages = row.get("candidate_pages") or row.get("region_pages") or [0] * len(cand_boxes)
        assembled = []
        for i, box in enumerate(cand_boxes):
            assembled.append({
                "bbox": box,
                "text": cand_texts[i] if i < len(cand_texts) else "",
                "category": cand_types[i] if i < len(cand_types) else "text",
                "page_idx": cand_pages[i] if i < len(cand_pages) else 0,
            })
        return assembled

    return []


def _parse_hf_row(row: Dict[str, Any], idx: int) -> QueryExample:
    """
    Normalizes a row from Yuwh07/SciEGQA-Train or Yuwh07/SciEGQA-Bench into a QueryExample
    containing the full document candidate pool C = {c_1, ..., c_n}.
    """
    query_id = str(row.get("id") or row.get("question_id") or f"q_{idx}")
    doc_id = str(row.get("doc_id") or row.get("arxiv_id") or row.get("pdf_id") or f"doc_{idx}")
    question = str(row.get("question") or row.get("query") or "").strip()

    raw_pages = row.get("images") or row.get("page_images") or row.get("pages") or []
    if not raw_pages and row.get("image") is not None:
        raw_pages = [row["image"]]
    page_images = [_load_image_field(p) for p in raw_pages]

    gt_boxes, gt_ids = _extract_gt_boxes(row)
    raw_candidates = _extract_raw_candidates(row)
    candidates: List[CandidateRegion] = []

    for c_idx, cand in enumerate(raw_candidates):
        if not isinstance(cand, dict):
            continue
        cid = str(cand.get("candidate_id") or cand.get("id") or f"{doc_id}_c{c_idx}")
        p_idx = _safe_int(cand.get("page_idx", cand.get("page", cand.get("page_id", 0))), 0)

        norm_c = _normalize_boxes(cand.get("bbox") or cand.get("box") or cand.get("bboxes"))
        bbox = norm_c[0] if norm_c else [0.0, 0.0, 1.0, 1.0]

        category = str(cand.get("category") or cand.get("type") or cand.get("label") or "text").lower()
        raw_text = str(cand.get("text") or cand.get("content") or "").strip()

        crop_img = _load_image_field(cand.get("crop_image") or cand.get("image"))
        page_img = page_images[p_idx] if 0 <= p_idx < len(page_images) else None

        is_rel = _safe_int(cand.get("is_relevant", 0), 0)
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