"""Lightweight web UI for interactive SciEGQA PDF region ranking inference."""

import argparse
import base64
import html
import io
import json
import os
import tempfile
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.data_extraction.dataset import CandidateRegion, QueryExample
from src.data_extraction.pdf_layout import extract_pdf_regions
from src.inference.pipeline import SciEGQARanker

_RANKER_LOCK = threading.Lock()
_RANKER: Optional[SciEGQARanker] = None
_PDF_DIR: Path = Path("data/pdfs")

_HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SciEGQA Evidence Region Ranker</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --accent-2: #818cf8;
    --good: #34d399; --warn: #fbbf24;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 28px 20px 64px; }
  header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 22px; }
  h1 { margin: 0; font-size: 1.45rem; letter-spacing: -0.01em; }
  .badge { font-size: 0.78rem; padding: 4px 10px; border-radius: 999px; background: #1e3a5f; color: var(--accent); border: 1px solid #2b4c7e; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; margin-bottom: 20px;
  }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }
  label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; font-weight: 500; }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: #0b1220; color: var(--text); font-size: 0.95rem;
  }
  input[type="file"] {
    width: 100%; padding: 8px; border-radius: 8px; border: 1px dashed var(--border);
    background: #0b1220; color: var(--muted); font-size: 0.9rem;
  }
  textarea { min-height: 74px; resize: vertical; }
  .row-actions { display: flex; align-items: center; gap: 12px; margin-top: 16px; flex-wrap: wrap; }
  button {
    background: linear-gradient(135deg, var(--accent), var(--accent-2)); color: #0b1220;
    border: none; padding: 10px 20px; border-radius: 8px; font-weight: 600; font-size: 0.95rem;
    cursor: pointer;
  }
  button:disabled { opacity: 0.55; cursor: wait; }
  .chip {
    background: #0b1220; color: var(--muted); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 6px; font-size: 0.8rem; cursor: pointer;
  }
  .chip:hover { color: var(--text); border-color: var(--accent); }
  .status { font-size: 0.9rem; color: var(--muted); }
  .error { color: #f87171; background: #2c1215; border: 1px solid #7f1d1d; padding: 12px; border-radius: 8px; margin-top: 14px; }
  .result-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 14px; display: grid; grid-template-columns: 260px 1fr; gap: 16px;
  }
  @media (max-width: 760px) { .result-card { grid-template-columns: 1fr; } }
  .crop-box {
    background: #ffffff; border-radius: 8px; padding: 6px; display: flex;
    align-items: center; justify-content: center; max-height: 240px; overflow: hidden;
  }
  .crop-box img { max-width: 100%; max-height: 228px; object-fit: contain; }
  .meta-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }
  .pill { font-size: 0.75rem; padding: 2px 8px; border-radius: 999px; font-weight: 600; background: #0b1220; border: 1px solid var(--border); }
  .pill.rank { background: #064e3b; color: var(--good); border-color: #065f46; }
  .pill.cat { color: var(--accent); }
  .scores { display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.8rem; color: var(--muted); margin: 8px 0; }
  .scores span b { color: var(--text); font-weight: 600; }
  .region-text { font-size: 0.88rem; color: #cbd5e1; background: #0b1220; padding: 10px 12px; border-radius: 8px; max-height: 150px; overflow-y: auto; white-space: pre-wrap; }
  details { margin-top: 16px; }
  pre { background: #0b1220; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 0.8rem; color: #cbd5e1; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SciEGQA Multimodal Evidence Region Ranker</h1>
    <span class="badge" id="deviceBadge">Loading runtime info...</span>
  </header>

  <form id="inferForm" class="card">
    <div class="grid">
      <div>
        <label for="pdfFile">Upload PDF Document</label>
        <input type="file" id="pdfFile" name="pdf_file" accept="application/pdf,.pdf" />
      </div>
      <div>
        <label for="cachedPdf">Or Pick a Cached PDF (from /app/data/pdfs)</label>
        <select id="cachedPdf" name="cached_pdf">
          <option value="">-- None (use uploaded PDF) --</option>
          __CACHED_PDF_OPTIONS__
        </select>
      </div>
    </div>

    <div style="margin-top: 14px;">
      <label for="question">Question</label>
      <textarea id="question" name="question" placeholder="Ask a question grounded in text, tables, or figures of the paper..."></textarea>
    </div>

    <div class="grid" style="margin-top: 14px;">
      <div>
        <label for="topK">Top K Results</label>
        <input type="number" id="topK" name="top_k" value="5" min="1" max="50" />
      </div>
      <div>
        <label for="pagesFilter">Optional Page Filter (1-based, e.g. 4 or 1-5; blank = all pages)</label>
        <input type="text" id="pagesFilter" name="pages" placeholder="All pages (leave blank)" />
      </div>
    </div>

    <div class="row-actions">
      <button type="submit" id="runBtn">Run Prediction</button>
      <button type="button" class="chip" onclick="loadExample('2311.07631.pdf', 'In the figure, which letter uniquely receives two arrows, and from which letters do they come?', '')">Sample: SciEGQA-Bench (2311.07631)</button>
      <button type="button" class="chip" onclick="loadExample('2311.07631.pdf', 'In the figure, which letter uniquely receives two arrows, and from which letters do they come?', '4')">Sample: Fast 1-Page Demo (p.4)</button>
      <span class="status" id="statusText"></span>
    </div>
    <div id="errorBox" class="error" style="display:none;"></div>
  </form>

  <div id="resultsSummary" style="display:none; margin-bottom: 12px; color: var(--muted); font-size: 0.92rem;"></div>
  <div id="resultsList"></div>
  <details id="rawJsonWrap" style="display:none;">
    <summary style="cursor:pointer; color: var(--accent);">View Raw JSON Output</summary>
    <pre id="rawJson"></pre>
  </details>
</div>

<script>
fetch('/health').then(r => r.json()).then(info => {
  document.getElementById('deviceBadge').textContent = `Docker / Python | device: ${info.device} | cached PDFs: ${info.cached_pdfs}`;
}).catch(() => {
  document.getElementById('deviceBadge').textContent = 'Connected';
});

function loadExample(pdfName, question, pages) {
  const sel = document.getElementById('cachedPdf');
  for (const opt of sel.options) {
    if (opt.value === pdfName) { sel.value = pdfName; break; }
  }
  document.getElementById('question').value = question;
  document.getElementById('pagesFilter').value = pages;
}

function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

document.getElementById('inferForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('runBtn');
  const status = document.getElementById('statusText');
  const errBox = document.getElementById('errorBox');
  const list = document.getElementById('resultsList');
  const summary = document.getElementById('resultsSummary');
  const rawWrap = document.getElementById('rawJsonWrap');

  errBox.style.display = 'none';
  list.innerHTML = '';
  summary.style.display = 'none';
  rawWrap.style.display = 'none';

  const fd = new FormData(e.target);
  btn.disabled = true;
  status.textContent = 'Running 3-stage multimodal ranking (BM25 + BGE + SigLIP + CrossEncoder + LightGBM)...';

  try {
    const resp = await fetch('/api/predict', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Prediction failed');

    summary.style.display = 'block';
    summary.textContent = `Scored ${data.total_candidates} candidate regions in ${data.elapsed_seconds}s on ${data.device} (showing top ${data.predictions.length}).`;

    for (const p of data.predictions) {
      const card = document.createElement('div');
      card.className = 'result-card';
      const imgHtml = p.crop_png_base64
        ? `<div class="crop-box"><img src="data:image/png;base64,${p.crop_png_base64}" alt="${esc(p.candidate_id)}" /></div>`
        : `<div class="crop-box">No preview</div>`;
      card.innerHTML = `
        ${imgHtml}
        <div>
          <div class="meta-row">
            <span class="pill rank">#${p.rank}</span>
            <span class="pill cat">${esc(p.category)}</span>
            <span class="pill">Page ${p.page_idx + 1} (idx ${p.page_idx})</span>
            <span class="pill">${esc(p.candidate_id)}</span>
          </div>
          <div class="scores">
            <span>Final: <b>${p.score}</b></span>
            <span>BM25: <b>${p.bm25_score}</b></span>
            <span>BGE: <b>${p.bge_score}</b></span>
            <span>SigLIP: <b>${p.siglip_score}</b></span>
            <span>Reranker: <b>${p.reranker_logit}</b></span>
          </div>
          <div class="region-text">${esc(p.text || '(No extracted text / OCR)')}</div>
        </div>
      `;
      list.appendChild(card);
    }

    const cleanJson = { ...data, predictions: data.predictions.map(({crop_png_base64, ...rest}) => rest) };
    document.getElementById('rawJson').textContent = JSON.stringify(cleanJson, null, 2);
    rawWrap.style.display = 'block';
    status.textContent = 'Done.';
  } catch (err) {
    errBox.textContent = err.message;
    errBox.style.display = 'block';
    status.textContent = '';
  } finally {
    btn.disabled = false;
  }
});
</script>
</body>
</html>
"""


def _parse_page_filter(spec: str) -> Optional[Set[int]]:
    """Parses 1-based page specs like '4' or '1-3,6' into 0-based page indices."""
    spec = spec.strip()
    if not spec:
        return None
    pages: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            for p in range(min(lo, hi), max(lo, hi) + 1):
                if p >= 1:
                    pages.add(p - 1)
        else:
            p = int(part)
            if p >= 1:
                pages.add(p - 1)
    return pages or None


def _parse_multipart(content_type: str, body: bytes) -> Tuple[Dict[str, str], Optional[Tuple[str, bytes]]]:
    """Parses multipart/form-data without deprecated cgi using email.parser."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_policy).parsebytes(header + body)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data payload.")

    fields: Dict[str, str] = {}
    uploaded_pdf: Optional[Tuple[str, bytes]] = None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename:
            if payload:
                uploaded_pdf = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace").strip()
    return fields, uploaded_pdf


def _encode_crop_png(cand: CandidateRegion) -> str:
    if cand.crop_image is None:
        return ""
    buf = io.BytesIO()
    cand.crop_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _list_cached_pdfs() -> List[str]:
    if not _PDF_DIR.exists():
        return []
    return sorted(p.name for p in _PDF_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def run_single_prediction(
    pdf_path: Path,
    doc_id: str,
    question: str,
    top_k: int = 5,
    page_filter: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    assert _RANKER is not None
    raw_regs = extract_pdf_regions(pdf_path, doc_id=doc_id)
    if page_filter is not None:
        raw_regs = [r for r in raw_regs if r.page_idx in page_filter]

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
    if not cands:
        raise ValueError("No candidate regions could be extracted from the PDF (check page filter or PDF contents).")

    ex = QueryExample(query_id="ui_query", doc_id=doc_id, question=question, candidates=cands)
    t0 = time.perf_counter()
    with _RANKER_LOCK:
        ranked = _RANKER.rank_candidates(ex)
    elapsed = round(time.perf_counter() - t0, 2)

    cand_map = {c.candidate_id: c for c in ex.candidates}
    top_preds: List[Dict[str, Any]] = []
    for item in ranked[: max(1, top_k)]:
        cand = cand_map.get(item["candidate_id"])
        text_preview = ""
        crop_b64 = ""
        if cand is not None:
            text_preview = cand.ocr_text or cand.raw_text
            if cand.caption and cand.caption not in text_preview:
                text_preview = f"{text_preview}\n[Caption] {cand.caption}".strip()
            crop_b64 = _encode_crop_png(cand)
        top_preds.append({**item, "text": text_preview, "crop_png_base64": crop_b64})

    return {
        "doc_id": doc_id,
        "question": question,
        "device": _RANKER.device,
        "total_candidates": len(cands),
        "elapsed_seconds": elapsed,
        "ranked_candidate_ids": [r["candidate_id"] for r in ranked],
        "predictions": top_preds,
    }


class SciEGQAUIHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "device": _RANKER.device if _RANKER else "uninitialized",
                    "cached_pdfs": len(_list_cached_pdfs()),
                },
            )
            return

        if self.path in ("/", "/index.html"):
            opts = "\n".join(
                f'<option value="{html.escape(name)}">{html.escape(name)}</option>'
                for name in _list_cached_pdfs()
            )
            page = _HTML_PAGE.replace("__CACHED_PDF_OPTIONS__", opts).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 100 * 1024 * 1024:
                raise ValueError("Request body empty or exceeds 100 MB limit.")
            body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            fields, uploaded = _parse_multipart(ctype, body)

            question = fields.get("question", "").strip()
            if not question:
                raise ValueError("Please enter a question.")

            top_k = int(fields.get("top_k") or 5)
            page_filter = _parse_page_filter(fields.get("pages", ""))

            if uploaded is not None:
                orig_name, pdf_bytes = uploaded
                if not pdf_bytes.startswith(b"%PDF"):
                    raise ValueError("Uploaded file does not look like a valid PDF.")
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(pdf_bytes)
                    tmp_path = Path(tmp.name)
                try:
                    doc_id = f"{Path(orig_name).stem}_{time.time_ns() % 100000}"
                    result = run_single_prediction(tmp_path, doc_id, question, top_k=top_k, page_filter=page_filter)
                finally:
                    tmp_path.unlink(missing_ok=True)
            else:
                cached_name = Path(fields.get("cached_pdf", "")).name
                if not cached_name:
                    raise ValueError("Please upload a PDF or select a cached PDF.")
                pdf_path = _PDF_DIR / cached_name
                if not pdf_path.exists():
                    raise ValueError(f"Cached PDF not found: {cached_name}")
                result = run_single_prediction(
                    pdf_path,
                    doc_id=pdf_path.stem,
                    question=question,
                    top_k=top_k,
                    page_filter=page_filter,
                )

            self._send_json(HTTPStatus.OK, result)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main() -> None:
    global _RANKER, _PDF_DIR
    parser = argparse.ArgumentParser(description="SciEGQA Web UI for Interactive PDF Region Ranking")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--config", type=str, default="configs/pipeline.yaml")
    parser.add_argument("--checkpoints", type=str, default="checkpoints")
    parser.add_argument("--pdf-dir", type=str, default="data/pdfs")
    args = parser.parse_args()

    _PDF_DIR = Path(args.pdf_dir)
    print(f"Loading SciEGQARanker (config={args.config}, checkpoints={args.checkpoints})...", flush=True)
    _RANKER = SciEGQARanker(config_path=args.config, checkpoints_dir=args.checkpoints)
    print(f"SciEGQA UI ready at http://{args.host}:{args.port} (device={_RANKER.device})", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), SciEGQAUIHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
