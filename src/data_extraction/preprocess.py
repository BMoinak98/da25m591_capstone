import hashlib
from typing import Dict, List

import numpy as np
from PIL import Image

from src.data_extraction.dataset import CandidateRegion, QueryExample
from src.data_extraction.pdf_layout import render_pdf_crop


class RegionPreprocessor:
    def __init__(
        self,
        padding_ratio: float = 0.08,
        image_size: int = 384,
        use_ocr: bool = True,
    ):
        self.padding_ratio = padding_ratio
        self.image_size = image_size
        self.use_ocr = use_ocr
        self._ocr_engine = None
        self._ocr_cache: Dict[str, str] = {}
        self._prepared_count = 0

    @property
    def ocr_engine(self):
        if self._ocr_engine is None and self.use_ocr:
            try:
                from rapidocr import RapidOCR
                self._ocr_engine = RapidOCR()
            except ImportError:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr_engine = RapidOCR()
        return self._ocr_engine

    def _to_pixel_bbox(self, bbox: List[float], width: int, height: int) -> List[int]:
        x1, y1, x2, y2 = bbox
        max_coord = max(abs(x1), abs(y1), abs(x2), abs(y2))

        if max_coord <= 1.001:
            px1, py1, px2, py2 = x1 * width, y1 * height, x2 * width, y2 * height
        elif max_coord <= 1000.001:
            px1 = (x1 / 1000.0) * width
            py1 = (y1 / 1000.0) * height
            px2 = (x2 / 1000.0) * width
            py2 = (y2 / 1000.0) * height
        else:
            px1, py1, px2, py2 = x1, y1, x2, y2

        bw = max(1.0, px2 - px1)
        bh = max(1.0, py2 - py1)
        pad_x = bw * self.padding_ratio
        pad_y = bh * self.padding_ratio

        cx1 = max(0, int(round(px1 - pad_x)))
        cy1 = max(0, int(round(py1 - pad_y)))
        cx2 = min(width, int(round(px2 + pad_x)))
        cy2 = min(height, int(round(py2 + pad_y)))

        if cx2 <= cx1:
            cx2 = min(width, cx1 + 4)
        if cy2 <= cy1:
            cy2 = min(height, cy1 + 4)

        return [cx1, cy1, cx2, cy2]

    def crop_region(self, cand: CandidateRegion) -> Image.Image:
        cand.padding_ratio = self.padding_ratio
        if cand._crop_image is not None:
            return cand._crop_image.convert("RGB")

        if cand.pdf_path:
            return render_pdf_crop(
                cand.pdf_path,
                cand.page_idx,
                cand.bbox,
                padding_ratio=self.padding_ratio,
            )

        if cand.page_image is not None:
            w, h = cand.page_image.size
            cx1, cy1, cx2, cy2 = self._to_pixel_bbox(cand.bbox, w, h)
            cand.norm_area = ((cx2 - cx1) * (cy2 - cy1)) / float(max(1, w * h))
            return cand.page_image.crop((cx1, cy1, cx2, cy2)).convert("RGB")

        return Image.new("RGB", (self.image_size, self.image_size), color=(255, 255, 255))

    def extract_text(self, cand: CandidateRegion) -> str:
        if cand.raw_text:
            return cand.raw_text
        if not self.use_ocr:
            return ""
        if not any(k in cand.category for k in ("figure", "table", "chart", "plot", "diagram", "image")):
            return ""

        cache_key = hashlib.md5(
            f"{cand.doc_id}_{cand.page_idx}_{cand.candidate_id}_{cand.bbox}".encode("utf-8")
        ).hexdigest()
        if cache_key in self._ocr_cache:
            return self._ocr_cache[cache_key]

        engine = self.ocr_engine
        if engine is None:
            self._ocr_cache[cache_key] = ""
            return ""

        crop_img = self.crop_region(cand)
        if crop_img.width < 48 or crop_img.height < 48:
            self._ocr_cache[cache_key] = ""
            return ""

        max_side = max(crop_img.width, crop_img.height)
        if max_side > 512:
            scale = 512.0 / max_side
            crop_img = crop_img.resize(
                (max(32, int(crop_img.width * scale)), max(32, int(crop_img.height * scale))),
                Image.Resampling.BILINEAR,
            )

        out = engine(np.array(crop_img))
        if hasattr(out, "txts"):
            extracted = " ".join(str(t).strip() for t in (out.txts or []) if str(t).strip())
        elif isinstance(out, tuple) and len(out) >= 1 and out[0]:
            extracted = " ".join(str(line[1]).strip() for line in out[0] if len(line) >= 2)
        else:
            extracted = ""

        self._ocr_cache[cache_key] = extracted
        return extracted

    @staticmethod
    def attach_nearest_captions(candidates: List[CandidateRegion]) -> None:
        by_page: Dict[int, List[CandidateRegion]] = {}
        for c in candidates:
            by_page.setdefault(c.page_idx, []).append(c)

        for _, page_cands in by_page.items():
            text_like = [
                c for c in page_cands
                if any(k in c.category for k in ("caption", "title", "text")) and (c.ocr_text or c.raw_text)
            ]
            for c in page_cands:
                if not any(k in c.category for k in ("figure", "table", "chart", "plot")):
                    continue
                cy_center = 0.5 * (c.bbox[1] + c.bbox[3])
                best_cap = ""
                best_dist = float("inf")
                for t in text_like:
                    if t.candidate_id == c.candidate_id:
                        continue
                    txt = (t.ocr_text or t.raw_text).strip()
                    low = txt.lower()
                    is_explicit_cap = (
                        "caption" in t.category
                        or low.startswith(("fig.", "figure ", "table ", "tab."))
                    )
                    ty_center = 0.5 * (t.bbox[1] + t.bbox[3])
                    dist = abs(ty_center - cy_center)
                    if is_explicit_cap:
                        dist *= 0.25
                    if dist < best_dist:
                        best_dist = dist
                        best_cap = txt[:300]
                c.caption = best_cap

    def prepare_example(self, example: QueryExample) -> QueryExample:
        for cand in example.candidates:
            cand.padding_ratio = self.padding_ratio
            if cand.pdf_path is None and cand._crop_image is None and cand.page_image is not None:
                cand.crop_image = self.crop_region(cand)
            cand.ocr_text = self.extract_text(cand)
            if cand.norm_area == 0.0:
                bw = max(0.0, cand.bbox[2] - cand.bbox[0])
                bh = max(0.0, cand.bbox[3] - cand.bbox[1])
                cand.norm_area = min(1.0, (bw / 1000.0) * (bh / 1000.0))

        self.attach_nearest_captions(example.candidates)
        self._prepared_count += 1
        if self._prepared_count % 250 == 0:
            print(f"[Preprocess] Extracted OCR & captions for {self._prepared_count} examples...", flush=True)
        return example

    @staticmethod
    def format_candidate_text(cand: CandidateRegion) -> str:
        body = (cand.ocr_text or cand.raw_text or "").strip()
        parts = [f"[{cand.category.upper()}]"]
        if cand.caption:
            parts.append(f"Caption: {cand.caption}")
        if body:
            parts.append(body)
        return " ".join(parts).strip()