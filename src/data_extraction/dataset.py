import io
import json
import os
import random
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from src.data_extraction.pdf_layout import extract_pdf_regions, fetch_arxiv_pdf, render_pdf_crop


@dataclass
class CandidateRegion:
    candidate_id: str
    doc_id: str
    page_idx: int
    bbox: List[float]  # Normalized [0, 1000]: [x1, y1, x2, y2]
    category: str = "text"
    raw_text: str = ""
    ocr_text: str = ""
    caption: str = ""
    norm_area: float = 0.0
    crop_image: InitVar[Optional[Image.Image]] = None
    page_image: Optional[Image.Image] = None
    pdf_path: Optional[str] = None
    padding_ratio: float = 0.08
    is_relevant: int = 0
    _crop_image: Optional[Image.Image] = field(default=None, init=False, repr=False)

    def __post_init__(self, crop_image: Optional[Image.Image]) -> None:
        self._crop_image = crop_image

    @property
    def crop_image(self) -> Optional[Image.Image]:
        if self._crop_image is not None:
            return self._crop_image
        if self.pdf_path:
            return render_pdf_crop(
                self.pdf_path,
                self.page_idx,
                self.bbox,
                padding_ratio=self.padding_ratio,
            )
        return None

    @crop_image.setter
    def crop_image(self, value: Optional[Image.Image]) -> None:
        self._crop_image = value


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
    if raw_box is None:
        return []
    if isinstance(raw_box, str):
        try:
            raw_box = json.loads(raw_box)
        except Exception:
            return []
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) == 0:
        return []

    if all(isinstance(v, (int, float)) for v in raw_box):
        if len(raw_box) == 4:
            return [[float(v) for v in raw_box]]
        if len(raw_box) >= 6 and len(raw_box) % 2 == 0:
            xs = [float(raw_box[i]) for i in range(0, len(raw_box), 2)]
            ys = [float(raw_box[i + 1]) for i in range(0, len(raw_box), 2)]
            return [[min(xs), min(ys), max(xs), max(ys)]]
        return []

    if all(isinstance(el, (list, tuple)) for el in raw_box):
        if (
            len(raw_box) >= 3
            and all(len(el) == 2 and all(isinstance(c, (int, float)) for c in el) for el in raw_box)
        ):
            xs = [float(pt[0]) for pt in raw_box]
            ys = [float(pt[1]) for pt in raw_box]
            return [[min(xs), min(ys), max(xs), max(ys)]]
        boxes: List[List[float]] = []
        for sub in raw_box:
            boxes.extend(_normalize_boxes(sub))
        return boxes

    return []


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


def _extract_sciegqa_gt(row: Dict[str, Any]) -> List[Tuple[int, List[float], str]]:
    raw_pages = row.get("evidence_page") or []
    if not isinstance(raw_pages, (list, tuple)):
        raw_pages = [raw_pages]

    raw_rel_boxes = _normalize_boxes(row.get("rel_bbox"))
    raw_types = row.get("subimg_type") or []
    if not isinstance(raw_types, (list, tuple)):
        raw_types = [raw_types]

    gt_items: List[Tuple[int, List[float], str]] = []
    for idx, box in enumerate(raw_rel_boxes):
        p_1idx = _safe_int(raw_pages[idx] if idx < len(raw_pages) else (raw_pages[0] if raw_pages else 1), 1)
        p_0idx = max(0, p_1idx - 1)
        t_raw = raw_types[idx] if idx < len(raw_types) else (raw_types[0] if raw_types else "figure")
        if isinstance(t_raw, list):
            t_raw = t_raw[0] if t_raw else "figure"
        cat = "figure" if str(t_raw).lower() in ("image", "chart", "plot", "diagram") else str(t_raw).lower()
        gt_items.append((p_0idx, box, cat))

    return gt_items


def _parse_sciegqa_row(
    row: Dict[str, Any],
    idx: int,
    pdf_cache_dir: str = "data/pdfs",
    inject_unmatched_gt: bool = False,
) -> Optional[QueryExample]:
    query_id = str(row.get("id") or row.get("question_id") or f"q_{idx}")
    doc_id = str(row.get("doc_name") or row.get("doc_id") or f"doc_{idx}").strip()
    question = str(row.get("query") or row.get("question") or "").strip()

    pdf_path = fetch_arxiv_pdf(doc_id, cache_dir=pdf_cache_dir)
    if pdf_path is None:
        return None

    raw_regions = extract_pdf_regions(pdf_path, doc_id=doc_id)
    if not raw_regions:
        return None

    gt_items = _extract_sciegqa_gt(row)
    matched_gt = [False] * len(gt_items)
    pdf_str = str(pdf_path)

    candidates: List[CandidateRegion] = []
    for reg in raw_regions:
        is_rel = 0
        for g_idx, (gt_page, gt_box, _) in enumerate(gt_items):
            if reg.page_idx == gt_page and _bbox_iou(reg.bbox, gt_box) >= 0.40:
                is_rel = 1
                matched_gt[g_idx] = True

        candidates.append(
            CandidateRegion(
                candidate_id=reg.candidate_id,
                doc_id=doc_id,
                page_idx=reg.page_idx,
                bbox=list(reg.bbox),
                category=reg.category,
                raw_text=reg.raw_text,
                pdf_path=pdf_str,
                is_relevant=is_rel,
            )
        )

    if inject_unmatched_gt:
        valid_pages = {r.page_idx for r in raw_regions}
        for g_idx, (gt_page, gt_box, gt_cat) in enumerate(gt_items):
            if not matched_gt[g_idx] and gt_page in valid_pages:
                candidates.append(
                    CandidateRegion(
                        candidate_id=f"{doc_id}_p{gt_page}_gt{g_idx}",
                        doc_id=doc_id,
                        page_idx=gt_page,
                        bbox=list(gt_box),
                        category=gt_cat,
                        raw_text="",
                        pdf_path=pdf_str,
                        is_relevant=1,
                    )
                )

    return QueryExample(
        query_id=query_id,
        doc_id=doc_id,
        question=question,
        candidates=candidates,
        metadata={"category": row.get("category", "")},
    )


def load_hf_sciegqa(
    dataset_name: str,
    split: str = "train",
    max_samples: Optional[int] = None,
    is_train: bool = False,
) -> List[QueryExample]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    if max_samples is not None and max_samples < len(ds):
        ds = ds.select(range(max_samples))

    total = len(ds)
    examples: List[QueryExample] = []
    for idx, row in enumerate(ds):
        ex = _parse_sciegqa_row(row, idx, inject_unmatched_gt=is_train)
        if ex is not None and ex.candidates:
            if is_train and sum(c.is_relevant for c in ex.candidates) == 0:
                continue
            examples.append(ex)
        if (idx + 1) % 250 == 0 or (idx + 1) == total:
            print(f"[Dataset] Processed {idx + 1}/{total} rows ({len(examples)} valid examples)...")
    return examples


def split_by_document(
    examples: List[QueryExample],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[QueryExample], List[QueryExample]]:
    doc_ids = sorted(list({ex.doc_id for ex in examples}))
    rng = random.Random(seed)
    rng.shuffle(doc_ids)

    n_val = max(1, int(len(doc_ids) * val_ratio))
    val_docs = set(doc_ids[:n_val])

    train_ex = [ex for ex in examples if ex.doc_id not in val_docs]
    val_ex = [ex for ex in examples if ex.doc_id in val_docs]
    return train_ex, val_ex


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


def load_inference_file(input_path: str) -> List[QueryExample]:
    path = Path(input_path)
    base_dir = path.parent

    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else data.get("data", data.get("examples", []))

    examples: List[QueryExample] = []
    for idx, row in enumerate(records):
        query_id = str(row.get("id") or row.get("query_id") or f"q_{idx}")
        doc_id = str(row.get("doc_name") or row.get("doc_id") or f"doc_{idx}")
        question = str(row.get("query") or row.get("question") or "").strip()

        raw_cands = row.get("candidates") or row.get("regions") or []
        if raw_cands:
            raw_pages = row.get("page_images") or row.get("images") or []
            page_imgs = [_load_image_field(p, base_dir=base_dir) for p in raw_pages]
            candidates: List[CandidateRegion] = []
            for c_idx, c in enumerate(raw_cands):
                p_idx = _safe_int(c.get("page_idx", c.get("page", 0)), 0)
                boxes = _normalize_boxes(c.get("rel_bbox") or c.get("bbox") or [0, 0, 1000, 1000])
                candidates.append(
                    CandidateRegion(
                        candidate_id=str(c.get("candidate_id") or c.get("id") or f"{doc_id}_c{c_idx}"),
                        doc_id=doc_id,
                        page_idx=p_idx,
                        bbox=boxes[0] if boxes else [0.0, 0.0, 1000.0, 1000.0],
                        category=str(c.get("category") or c.get("type") or "text").lower(),
                        raw_text=str(c.get("text") or "").strip(),
                        crop_image=_load_image_field(c.get("crop_image") or c.get("image"), base_dir=base_dir),
                        page_image=page_imgs[p_idx] if 0 <= p_idx < len(page_imgs) else None,
                    )
                )
            examples.append(QueryExample(query_id=query_id, doc_id=doc_id, question=question, candidates=candidates))
        elif row.get("pdf_path"):
            pdf_p = Path(row["pdf_path"])
            if not pdf_p.is_absolute():
                pdf_p = base_dir / pdf_p
            raw_regs = extract_pdf_regions(pdf_p, doc_id=doc_id)
            cands = [
                CandidateRegion(
                    candidate_id=r.candidate_id,
                    doc_id=doc_id,
                    page_idx=r.page_idx,
                    bbox=list(r.bbox),
                    category=r.category,
                    raw_text=r.raw_text,
                    pdf_path=r.pdf_path,
                )
                for r in raw_regs
            ]
            examples.append(QueryExample(query_id=query_id, doc_id=doc_id, question=question, candidates=cands))
        else:
            ex = _parse_sciegqa_row(row, idx, inject_unmatched_gt=False)
            if ex is not None:
                examples.append(ex)

    return examples