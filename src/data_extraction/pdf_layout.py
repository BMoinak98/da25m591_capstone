import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pymupdf as fitz
import requests
from PIL import Image


@dataclass
class RawPDFRegion:
    candidate_id: str
    doc_id: str
    page_idx: int
    bbox: List[float]  # Normalized [0, 1000]: [x1, y1, x2, y2]
    category: str
    raw_text: str
    pdf_path: str


_PDF_REGION_CACHE: Dict[str, List[RawPDFRegion]] = {}


def fetch_arxiv_pdf(doc_name: str, cache_dir: str = "data/pdfs") -> Optional[Path]:
    """Downloads and caches an arXiv PDF by doc_name (e.g. '2303.13740')."""
    clean_id = str(doc_name).strip().replace(".pdf", "")
    if not clean_id:
        return None
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{clean_id}.pdf"

    if pdf_path.exists() and pdf_path.stat().st_size > 1024:
        return pdf_path

    url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    headers = {"User-Agent": "SciEGQA-Research-Pipeline/1.0"}

    for attempt in range(3):
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                tmp_path = pdf_path.with_suffix(f".{time.time_ns()}.tmp")
                tmp_path.write_bytes(resp.content)
                tmp_path.replace(pdf_path)
                return pdf_path
            if resp.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(1.0 * (attempt + 1))

    return None


def prefetch_arxiv_pdfs(
    doc_names: Iterable[str],
    cache_dir: str = "data/pdfs",
    max_workers: int = 8,
) -> None:
    """Concurrently downloads uncached arXiv PDFs to local SSD with live progress."""
    unique_ids = sorted({str(d).strip().replace(".pdf", "") for d in doc_names if str(d).strip()})
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        doc_id for doc_id in unique_ids
        if not ((out_dir / f"{doc_id}.pdf").exists() and (out_dir / f"{doc_id}.pdf").stat().st_size > 1024)
    ]
    cached_count = len(unique_ids) - len(missing)
    print(f"[PDF Fetch] {cached_count}/{len(unique_ids)} PDFs already cached; fetching {len(missing)} in parallel...", flush=True)

    if not missing:
        return

    done = 0
    ok = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_arxiv_pdf, doc_id, cache_dir): doc_id for doc_id in missing}
        for fut in as_completed(futures):
            done += 1
            if fut.result() is not None:
                ok += 1
            if done % 100 == 0 or done == len(missing):
                print(f"[PDF Fetch] Downloaded {done}/{len(missing)} ({ok} succeeded)...", flush=True)


def _norm_box(x0: float, y0: float, x1: float, y1: float, pw: float, ph: float) -> List[float]:
    nx0 = max(0.0, min(1000.0, (x0 / max(1.0, pw)) * 1000.0))
    ny0 = max(0.0, min(1000.0, (y0 / max(1.0, ph)) * 1000.0))
    nx1 = max(0.0, min(1000.0, (x1 / max(1.0, pw)) * 1000.0))
    ny1 = max(0.0, min(1000.0, (y1 / max(1.0, ph)) * 1000.0))
    return [round(nx0, 3), round(ny0, 3), round(nx1, 3), round(ny1, 3)]


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _merge_boxes(boxes: List[List[float]], iou_thresh: float = 0.25) -> List[List[float]]:
    merged: List[List[float]] = []
    for box in boxes:
        if (box[2] - box[0]) < 25.0 or (box[3] - box[1]) < 25.0:
            continue
        placed = False
        for idx, existing in enumerate(merged):
            if _box_iou(box, existing) >= iou_thresh:
                merged[idx] = [
                    min(existing[0], box[0]),
                    min(existing[1], box[1]),
                    max(existing[2], box[2]),
                    max(existing[3], box[3]),
                ]
                placed = True
                break
        if not placed:
            merged.append(list(box))
    return merged


def extract_pdf_regions(
    pdf_path: Path,
    doc_id: str,
    max_pages: int = 25,
) -> List[RawPDFRegion]:
    """Extracts lightweight normalized [0, 1000] layout regions without holding page images in RAM."""
    if doc_id in _PDF_REGION_CACHE:
        return _PDF_REGION_CACHE[doc_id]

    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return []

    regions: List[RawPDFRegion] = []
    pdf_str = str(pdf_path)
    num_pages = min(len(doc), max_pages)

    for p_idx in range(num_pages):
        page = doc[p_idx]
        pw, ph = float(page.rect.width), float(page.rect.height)

        page_captions: List[tuple[List[float], str]] = []
        for b_idx, blk in enumerate(page.get_text("blocks")):
            if len(blk) < 7 or int(blk[6]) != 0:
                continue
            txt = " ".join(str(blk[4]).split()).strip()
            if len(txt) < 8:
                continue
            nbox = _norm_box(blk[0], blk[1], blk[2], blk[3], pw, ph)
            low = txt.lower()
            if low.startswith(("table ", "tab.")):
                cat = "table"
                page_captions.append((nbox, txt))
            elif low.startswith(("figure ", "fig.")):
                cat = "caption"
                page_captions.append((nbox, txt))
            else:
                cat = "text"

            regions.append(
                RawPDFRegion(
                    candidate_id=f"{doc_id}_p{p_idx}_t{b_idx}",
                    doc_id=doc_id,
                    page_idx=p_idx,
                    bbox=nbox,
                    category=cat,
                    raw_text=txt,
                    pdf_path=pdf_str,
                )
            )

        raw_visual_boxes: List[List[float]] = []
        for img_info in page.get_image_info(xrefs=True):
            ib = img_info.get("bbox")
            if ib:
                raw_visual_boxes.append(_norm_box(ib[0], ib[1], ib[2], ib[3], pw, ph))

        try:
            for rect in page.cluster_drawings():
                raw_visual_boxes.append(_norm_box(rect.x0, rect.y0, rect.x1, rect.y1, pw, ph))
        except Exception:
            pass

        visual_boxes = _merge_boxes(raw_visual_boxes, iou_thresh=0.25)
        for v_idx, vbox in enumerate(visual_boxes):
            v_cat = "figure"
            v_cy = 0.5 * (vbox[1] + vbox[3])
            for cbox, ctxt in page_captions:
                c_cy = 0.5 * (cbox[1] + cbox[3])
                if abs(c_cy - v_cy) < 180.0 and ctxt.lower().startswith(("table ", "tab.")):
                    v_cat = "table"
                    break

            regions.append(
                RawPDFRegion(
                    candidate_id=f"{doc_id}_p{p_idx}_v{v_idx}",
                    doc_id=doc_id,
                    page_idx=p_idx,
                    bbox=vbox,
                    category=v_cat,
                    raw_text="",
                    pdf_path=pdf_str,
                )
            )

    doc.close()
    _PDF_REGION_CACHE[doc_id] = regions
    return regions


def render_pdf_crop(
    pdf_path: str,
    page_idx: int,
    bbox: List[float],
    padding_ratio: float = 0.08,
    render_dpi: int = 120,
) -> Image.Image:
    """Renders only the clipped bounding box region directly from a cached PDF on disk."""
    try:
        doc = fitz.open(pdf_path)
        if page_idx < 0 or page_idx >= len(doc):
            doc.close()
            return Image.new("RGB", (384, 384), color=(255, 255, 255))

        page = doc[page_idx]
        pw, ph = float(page.rect.width), float(page.rect.height)
        x1, y1, x2, y2 = bbox
        max_c = max(abs(x1), abs(y1), abs(x2), abs(y2))

        if max_c <= 1.001:
            rx1, ry1, rx2, ry2 = x1 * pw, y1 * ph, x2 * pw, y2 * ph
        elif max_c <= 1000.001:
            rx1 = (x1 / 1000.0) * pw
            ry1 = (y1 / 1000.0) * ph
            rx2 = (x2 / 1000.0) * pw
            ry2 = (y2 / 1000.0) * ph
        else:
            rx1, ry1, rx2, ry2 = x1, y1, x2, y2

        bw = max(4.0, rx2 - rx1)
        bh = max(4.0, ry2 - ry1)
        pad_x = bw * padding_ratio
        pad_y = bh * padding_ratio

        clip = fitz.Rect(
            max(0.0, rx1 - pad_x),
            max(0.0, ry1 - pad_y),
            min(pw, rx2 + pad_x),
            min(ph, ry2 + pad_y),
        )
        if clip.width < 4.0 or clip.height < 4.0:
            doc.close()
            return Image.new("RGB", (384, 384), color=(255, 255, 255))

        zoom = render_dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img
    except Exception:
        return Image.new("RGB", (384, 384), color=(255, 255, 255))