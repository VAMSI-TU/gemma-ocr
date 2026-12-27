"""Modern web UI server for docreconstruct — **Single-Model Gemma 4 Edition**.

Launch with:
    python -m docreconstruct.cli serve --port 8765

Features:
- Drag-and-drop PDF, image, OCR JSON, or TXT/MD files
- Side-by-side **Parallel Viewer** (sticky original PDF/image | unified reconstructed OCR)
- Extracts & expresses **Context + Embedded Images/Figures + Beautified Tables**
- Grounded **Document Explainer** (instant offline summary + **Explain with Gemma 4**)
- Single AI model: **Gemma 4** (`gemma4:cloud` via Ollama, or hosted API / local)
- Multilingual (en/hi/ta/sa/te/kn), Blind Language (Braille), & Unique Codes Translator
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from docreconstruct.adapters import load_pages
from docreconstruct.explainer import explain_document, render_explainer_html
from docreconstruct.gemma4_client import Gemma4Client, get_gemma4_status, maybe_create_gemma4_client
from docreconstruct.hocr import (
    get_tesseract_info,
    pages_to_hocr,
    parse_hocr_to_pages,
    refine_pages_with_gemma4_e2b,
    run_tesseract_hocr_on_image_bytes,
    run_tesseract_hocr_on_pdf_bytes,
    summarize_hocr,
    text_has_expected_script,
)
from docreconstruct.html_renderer import (
    MODERN_CSS,
    TABLE_BEAUTIFIER_JS,
    render_document_fragment,
    render_html,
)
from docreconstruct.models import (
    BBox,
    LayoutBlock,
    PageDocument,
    PipelineConfig,
    ReconstructedDocument,
    RegionLabel,
    TableCell,
    TableData,
)
from docreconstruct.pdf_extractor import extract_pages_from_pdf_bytes, parse_page_range
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.translator import LANGUAGES, translate_document, translate_text

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
_HOCR_EXTS = {".hocr", ".xhtml"}
_TEXT_EXTS = {".txt", ".md", ".markdown"}
_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
_LAST_DOC: list[ReconstructedDocument] = []


def _find_sample_json() -> Path | None:
    cand = Path(__file__).resolve().parent.parent.parent / "examples" / "sample_multipage.json"
    return cand if cand.is_file() else None


def _build_lang_options(include_auto: bool = False) -> str:
    opts: list[str] = []
    if include_auto:
        opts.append('<option value="auto">Auto Detect</option>')
    for group_label, cat in (
        ("Natural Languages", "language"),
        ("Blind Language (Braille)", "braille"),
        ("Unique Codes", "code"),
    ):
        opts.append(f'<optgroup label="{group_label}">')
        for code, spec in LANGUAGES.items():
            if spec.category == cat:
                opts.append(f'<option value="{code}">{spec.name} ({spec.native_name})</option>')
        opts.append("</optgroup>")
    return "\n".join(opts)


def _guess_mime(filename: str, provided: str | None) -> str:
    if provided and provided != "application/octet-stream":
        return provided
    ext = Path(filename).suffix.lower()
    if ext in {".tif", ".tiff"}:
        return "image/tiff"
    if ext == ".webp":
        return "image/webp"
    if ext == ".pdf":
        return "application/pdf"
    if ext == ".json":
        return "application/json"
    if ext in _TEXT_EXTS:
        return "text/plain"
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _text_file_to_pages(text: str, start_page: int = 1) -> list[PageDocument]:
    segments = re.split(r"<!--\s*Page\s+\d+\s*-->", text, flags=re.IGNORECASE)
    segments = [s for s in segments if s.strip()] or [text]
    pages: list[PageDocument] = []
    for offset, seg in enumerate(segments):
        pnum = start_page + offset
        blocks: list[LayoutBlock] = []
        y = 80.0
        for idx, chunk in enumerate(re.split(r"\n\s*\n", seg.strip())):
            chunk_s = chunk.strip()
            if not chunk_s:
                continue
            lines = [ln.strip() for ln in chunk_s.splitlines() if ln.strip()]
            if len(lines) >= 2 and all("|" in ln for ln in lines) and re.search(r"---", lines[1]):
                rows: list[list[str]] = []
                for r_i, ln in enumerate(lines):
                    if r_i == 1 and re.fullmatch(r"[\|\s:\-]+", ln):
                        continue
                    rows.append([c.strip() for c in ln.strip("|").split("|")])
                if rows:
                    ncols = max(len(r) for r in rows)
                    cells = [
                        TableCell(
                            text=r[c] if c < len(r) else "",
                            raw_text=r[c] if c < len(r) else "",
                            row=ri, col=c, is_header=(ri == 0),
                        )
                        for ri, r in enumerate(rows)
                        for c in range(ncols)
                    ]
                    h = max(40.0, len(rows) * 24.0)
                    blocks.append(
                        LayoutBlock(
                            id=f"p{pnum}_txt_t{idx}", page=pnum, label=RegionLabel.TABLE,
                            bbox=BBox(x0=50.0, y0=y, x1=560.0, y1=y + h),
                            table=TableData(cells=cells, num_rows=len(rows), num_cols=ncols, header_rows=1, source_pages=[pnum]),
                        )
                    )
                    y += h + 16.0
                    continue
            hm = re.match(r"^(#{1,6})\s+(.*)$", chunk_s, re.DOTALL)
            if hm:
                lvl = len(hm.group(1))
                blocks.append(
                    LayoutBlock(
                        id=f"p{pnum}_txt_h{idx}", page=pnum,
                        label=RegionLabel.TITLE if lvl == 1 else RegionLabel.HEADING,
                        heading_level=lvl, text=hm.group(2).strip(),
                        bbox=BBox(x0=50.0, y0=y, x1=560.0, y1=y + 28.0),
                    )
                )
                y += 40.0
                continue
            if all(re.match(r"^(?:[-*•]|\d+[.)])\s+", ln) for ln in lines):
                for l_i, ln in enumerate(lines):
                    blocks.append(
                        LayoutBlock(
                            id=f"p{pnum}_txt_l{idx}_{l_i}", page=pnum, label=RegionLabel.LIST_ITEM,
                            text=ln, bbox=BBox(x0=60.0, y0=y, x1=560.0, y1=y + 18.0),
                        )
                    )
                    y += 22.0
                y += 10.0
                continue
            blocks.append(
                LayoutBlock(
                    id=f"p{pnum}_txt_p{idx}", page=pnum, label=RegionLabel.PARAGRAPH,
                    text=chunk_s, bbox=BBox(x0=50.0, y0=y, x1=560.0, y1=y + max(20.0, len(lines) * 16.0)),
                )
            )
            y += max(32.0, len(lines) * 18.0 + 12.0)
        pages.append(PageDocument(page_number=pnum, width=612.0, height=max(792.0, y + 60.0), blocks=blocks))
    return pages


def _extracted_dicts_to_pages(raw_blocks: list[dict[str, Any]], fallback_page: int = 1) -> list[PageDocument]:
    by_page: dict[int, list[LayoutBlock]] = {}
    for idx, rb in enumerate(raw_blocks):
        pnum = int(rb.get("page", fallback_page))
        bb = rb.get("bbox") or [50.0, 80.0 + idx * 30.0, 560.0, 110.0 + idx * 30.0]
        if len(bb) != 4:
            bb = [50.0, 80.0, 560.0, 120.0]
        try:
            lbl = RegionLabel(str(rb.get("label", "paragraph")))
        except ValueError:
            lbl = RegionLabel.PARAGRAPH

        table: TableData | None = None
        t_cells = rb.get("table_cells") or []
        if lbl == RegionLabel.TABLE and t_cells:
            cells: list[TableCell] = []
            max_r = int(rb.get("table_rows", 0))
            max_c = int(rb.get("table_cols", 0))
            for tc in t_cells:
                r, c = int(tc.get("row", 0)), int(tc.get("col", 0))
                rs, cs = max(1, int(tc.get("rowspan", 1))), max(1, int(tc.get("colspan", 1)))
                txt = str(tc.get("text", ""))
                cells.append(
                    TableCell(
                        text=txt, raw_text=txt, row=r, col=c, rowspan=rs, colspan=cs,
                        is_header=bool(tc.get("is_header", False)), occluded=bool(tc.get("occluded", False)),
                    )
                )
                max_r = max(max_r, r + rs)
                max_c = max(max_c, c + cs)
            table = TableData(
                cells=cells, num_rows=max_r, num_cols=max_c,
                header_rows=max(0, int(rb.get("table_header_rows", 1))), source_pages=[pnum],
            )
        by_page.setdefault(pnum, []).append(
            LayoutBlock(
                id=f"p{pnum}_g4_{idx}", page=pnum, label=lbl,
                text=str(rb.get("text", "")), raw_text=str(rb.get("text", "")),
                bbox=BBox(x0=float(bb[0]), y0=float(bb[1]), x1=float(bb[2]), y1=float(bb[3])),
                confidence=float(rb.get("confidence", 1.0)), occluded=bool(rb.get("occluded", False)), table=table,
            )
        )
    if not by_page:
        return [PageDocument(page_number=fallback_page, width=612.0, height=792.0, blocks=[])]
    return [PageDocument(page_number=p, width=612.0, height=792.0, blocks=blks) for p, blks in sorted(by_page.items())]


def _render_app_page() -> str:
    src_opts = _build_lang_options(include_auto=True)
    tgt_opts = _build_lang_options(include_auto=False)
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>docreconstruct Studio — Gemma 4</title>
  <style>
    {MODERN_CSS}
    .container {{ max-width: 1680px; }}
    .panel {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 16px; padding: 18px 20px; box-shadow: var(--shadow); margin-bottom: 18px;
    }}
    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
    .tab-btn {{
      border: 1px solid var(--border); background: transparent; color: var(--muted);
      padding: 8px 16px; border-radius: 10px; font-weight: 700; font-size: 0.85rem; cursor: pointer;
    }}
    .tab-btn.active {{ background: #4f46e5; border-color: #4f46e5; color: #fff; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    select, textarea {{
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 10px; padding: 8px 11px; font-family: inherit; font-size: 0.88rem;
    }}
    textarea {{ width: 100%; min-height: 110px; font-family: ui-monospace, "Cascadia Code", monospace; }}
    .dropzone {{
      border: 2px dashed var(--header-border);
      background: linear-gradient(135deg, var(--header-bg), transparent);
      border-radius: 14px; padding: 26px 20px; text-align: center;
      cursor: pointer; transition: all .18s ease; margin-bottom: 12px;
    }}
    .dropzone:hover, .dropzone.dragover {{
      border-color: #4f46e5; transform: translateY(-1px);
      box-shadow: 0 0 0 4px rgba(79, 70, 229, 0.16);
    }}
    .dropzone-icon {{
      width: 48px; height: 48px; margin: 0 auto 10px; border-radius: 14px;
      background: rgba(79, 70, 229, 0.16); color: var(--header-accent);
      display: flex; align-items: center; justify-content: center; font-size: 1.5rem;
    }}
    .dropzone-title {{ font-weight: 700; font-size: 1rem; margin-bottom: 4px; }}
    .dropzone-sub {{ font-size: 0.82rem; color: var(--muted); }}
    .dropzone-pills {{ display: flex; flex-wrap: wrap; gap: 6px; justify-content: center; margin-top: 10px; }}
    .file-pill {{
      font-size: 0.72rem; font-weight: 700; padding: 2px 9px; border-radius: 999px;
      background: rgba(148, 163, 184, 0.16); color: var(--muted);
    }}
    .preview-strip {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
    .preview-item {{
      display: flex; align-items: center; gap: 10px; padding: 8px 10px;
      background: var(--bg); border: 1px solid var(--border); border-radius: 12px; max-width: 280px;
    }}
    .preview-thumb {{
      width: 42px; height: 42px; object-fit: cover; border-radius: 8px;
      border: 1px solid var(--border); background: var(--surface);
      display: flex; align-items: center; justify-content: center; font-size: 1.15rem; flex-shrink: 0;
    }}
    .preview-meta {{ min-width: 0; }}
    .preview-name {{ font-size: 0.82rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 170px; }}
    .preview-size {{ font-size: 0.72rem; color: var(--muted); }}
    .preview-remove {{
      border: none; background: rgba(225, 29, 72, 0.15); color: #fb7185;
      width: 22px; height: 22px; border-radius: 50%; cursor: pointer; font-weight: 800; font-size: 0.8rem; margin-left: auto;
    }}
    .view-bar {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      margin-bottom: 12px; padding: 10px 14px; background: var(--surface);
      border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow);
    }}
    .view-group {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
    .view-btn {{
      border: 1px solid var(--border); background: var(--bg); color: var(--muted);
      padding: 5px 12px; border-radius: 8px; font-size: 0.8rem; font-weight: 700; cursor: pointer;
    }}
    .view-btn.active {{ background: #4f46e5; border-color: #4f46e5; color: #fff; }}
    .parallel-layout {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); gap: 16px; align-items: start; }}
    .parallel-layout.mode-ocr {{ grid-template-columns: minmax(0, 1fr); }}
    .parallel-layout.mode-ocr #sourcePane {{ display: none; }}
    .parallel-layout.mode-source {{ grid-template-columns: minmax(0, 1fr); }}
    .parallel-layout.mode-source #ocrPane {{ display: none; }}
    .parallel-layout.mode-none {{ grid-template-columns: minmax(0, 1fr); }}
    .parallel-layout.mode-none #sourcePane {{ display: none; }}
    @media (max-width: 1024px) {{
      .parallel-layout {{ grid-template-columns: 1fr; }}
      .source-pane {{ position: static !important; height: 520px !important; }}
    }}
    .source-pane {{
      position: sticky; top: 14px; height: calc(100vh - 28px); display: flex; flex-direction: column;
      background: var(--surface); border: 1px solid var(--border);
      border-top: 4px solid #6366f1; border-radius: 16px; overflow: hidden; box-shadow: var(--shadow);
    }}
    .pane-head {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
      padding: 10px 14px; border-bottom: 1px solid var(--border); background: var(--surface);
      font-size: 0.78rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted);
    }}
    .source-body {{ flex: 1; overflow: auto; background: var(--bg); padding: 10px; }}
    .pdf-frame {{ width: 100%; height: 100%; min-height: 460px; border: none; border-radius: 10px; background: #fff; }}
    .src-img-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; margin-bottom: 12px; }}
    .src-img-card img {{ width: 100%; height: auto; display: block; background: #fff; }}
    .gallery-cap {{ padding: 7px 10px; font-size: 0.76rem; color: var(--muted); border-top: 1px solid var(--border); font-weight: 600; }}
    .ocr-pane {{ min-width: 0; }}
    .sandbox-grid {{ display: grid; grid-template-columns: 1fr auto 1fr; gap: 12px; align-items: start; }}
    @media (max-width: 820px) {{ .sandbox-grid {{ grid-template-columns: 1fr; }} }}
    .code-out {{
      white-space: pre-wrap; word-break: break-word; min-height: 120px; padding: 12px;
      border-radius: 10px; background: var(--bg); border: 1px solid var(--border); font-size: 1.05rem;
    }}
    .zone-hint {{ display:flex; flex-wrap:wrap; gap:12px; font-size:0.78rem; color:var(--muted); margin-top:8px; align-items:center; }}
    .hidden {{ display: none !important; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <div class="brand">
        <h1>docreconstruct Studio · hOCR + Gemma 4 E2B</h1>
        <span>hOCR Structure &amp; Exact Context → Gemma 4 E2B Refinement → Beautified Tables, Images &amp; Explainer</span>
      </div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button class="btn" onclick="toggleTheme()">Light / Dark</button>
        <button class="btn" onclick="loadSample()">Load Sample</button>
        <button class="btn" onclick="downloadOutput('hocr')">Export hOCR</button>
        <button class="btn btn-primary" onclick="downloadOutput('html')">Export HTML</button>
        <button class="btn" onclick="downloadOutput('md')">Export MD</button>
      </div>
    </div>

    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('doc', this)">Document Explainer &amp; Reconstruction</button>
      <button class="tab-btn" onclick="switchTab('sandbox', this)">Translator &amp; Braille / Code Sandbox</button>
    </div>

    <div id="tab-doc">
      <div class="panel">
        <div id="dropzone" class="dropzone" onclick="document.getElementById('fileInput').click()"
             ondragover="onDragOver(event)" ondragleave="onDragLeave(event)" ondrop="onDrop(event)">
          <input type="file" id="fileInput" multiple
                 accept=".hocr,.xhtml,.json,.pdf,.txt,.md,.markdown,.png,.jpg,.jpeg,.webp,.gif,.bmp,.tif,.tiff,image/*"
                 class="hidden" onchange="addFiles(event.target.files)" />
          <div class="dropzone-icon">⬆</div>
          <div class="dropzone-title">Drop PDF, images, or files here — or click to browse</div>
          <div class="dropzone-sub">Builds exact hOCR structure first, then refines context with Gemma 4 E2B while preserving bboxes &amp; tables</div>
          <div class="dropzone-pills">
            <span class="file-pill">PDF</span>
            <span class="file-pill">hOCR / XHTML</span>
            <span class="file-pill">PNG / JPG / WEBP / TIFF</span>
            <span class="file-pill">OCR JSON</span>
            <span class="file-pill">TXT / MD</span>
          </div>
        </div>

        <div id="previewStrip" class="preview-strip hidden"></div>

        <div class="controls" style="margin-bottom:10px;">
          <label>OCR Language
            <select id="ocrLang">
              <option value="eng">English (eng)</option>
              <option value="tam+eng">Tamil + English (தமிழ்)</option>
              <option value="hin+eng">Hindi + English (हिन्दी)</option>
              <option value="tel+eng">Telugu + English (తెలుగు)</option>
              <option value="kan+eng">Kannada + English (ಕನ್ನಡ)</option>
              <option value="san+eng">Sanskrit + English (संस्कृतम्)</option>
              <option value="tam">Tamil only (tam)</option>
              <option value="hin">Hindi only (hin)</option>
              <option value="tel">Telugu only (tel)</option>
              <option value="kan">Kannada only (kan)</option>
              <option value="san">Sanskrit only (san)</option>
            </select>
          </label>
          <label>PDF Pages
            <input type="text" id="pageRange" placeholder="all (or e.g. 1-15)"
                   style="width:140px; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:8px 10px; font-size:0.86rem;" />
          </label>
          <label style="display:inline-flex; align-items:center; gap:6px; font-size:0.84rem; color:var(--muted); cursor:pointer;" title="Force Tesseract 5.5 hOCR even when a PDF has an embedded/legacy font text layer">
            <input type="checkbox" id="forceOcr" />
            Force hOCR on PDF
          </label>
          <label>Translate to
            <select id="docTargetLang">
              <option value="">— No translation —</option>
              {tgt_opts}
            </select>
          </label>
          <button class="btn btn-primary" onclick="runProcess()">Reconstruct &amp; Explain</button>
          <button class="btn" onclick="clearAllFiles()" id="clearBtn" style="display:none;">Clear Files</button>
        </div>

        <details id="jsonDetails">
          <summary style="cursor:pointer; font-size:0.84rem; color:var(--muted); margin-bottom:8px;">
            Or paste raw OCR / layout JSON directly
          </summary>
          <textarea id="jsonInput" placeholder="Paste OCR/layout JSON here or click 'Load Sample'..."></textarea>
        </details>

        <div class="zone-hint" id="modelBadge"></div>
        <div class="zone-hint">
          <span><strong style="color:#818cf8">■ Header</strong></span>
          <span><strong style="color:#38bdf8">■ Context</strong></span>
          <span><strong style="color:#34d399">■ Table</strong></span>
          <span><strong style="color:#a78bfa">■ Image / Figure</strong></span>
          <span><strong style="color:#fbbf24">■ Footnote</strong></span>
          <span><strong style="color:#fb7185">■ Footer &amp; Page #</strong></span>
          <span><strong style="color:#fb923c">■ Warnings</strong></span>
        </div>
      </div>

      <div id="statsContainer" class="stats-grid"></div>
      <div id="filterBar" class="legend hidden">
        <button class="filter-btn" data-target="header" onclick="toggleZone(this)"><span class="dot" style="background:#4f46e5"></span>Headers</button>
        <button class="filter-btn" data-target="context" onclick="toggleZone(this)"><span class="dot" style="background:#0284c7"></span>Context / Body</button>
        <button class="filter-btn" data-target="table" onclick="toggleZone(this)"><span class="dot" style="background:#059669"></span>Tables</button>
        <button class="filter-btn" data-target="aux" onclick="toggleZone(this)"><span class="dot" style="background:#7c3aed"></span>Images / Footnotes</button>
        <button class="filter-btn" data-target="footer" onclick="toggleZone(this)"><span class="dot" style="background:#e11d48"></span>Footers &amp; Page #</button>
        <button class="filter-btn" data-target="warning" onclick="toggleZone(this)"><span class="dot" style="background:#ea580c"></span>Warnings</button>
      </div>
      <div id="askBar" class="view-bar hidden">
        <input type="text" id="explainQuestion"
               placeholder="Ask Gemma 4 about this document (e.g., 'Explain the main tables, images, and numbers simply')…"
               style="flex:1; min-width:220px; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:9px; padding:7px 11px; font-size:0.86rem;" />
        <button type="button" class="btn btn-primary" onclick="askExplainer()">Explain with Gemma 4</button>
      </div>
      <div id="noticeArea"></div>
      <div id="viewBar" class="view-bar hidden">
        <div class="view-group">
          <span style="font-size:0.78rem; font-weight:700; color:var(--muted); margin-right:4px;">Layout:</span>
          <button type="button" class="view-btn active" data-mode="parallel" onclick="setViewMode('parallel', this)">Parallel (Source | OCR)</button>
          <button type="button" class="view-btn" data-mode="ocr" onclick="setViewMode('ocr', this)">OCR Only</button>
          <button type="button" class="view-btn" data-mode="source" onclick="setViewMode('source', this)">Source Only</button>
        </div>
        <div class="view-group" id="sourceControls"></div>
      </div>
      <div id="parallelLayout" class="parallel-layout mode-none">
        <aside id="sourcePane" class="source-pane">
          <div class="pane-head">
            <span id="sourcePaneTitle">Original Source</span>
            <div class="view-group" id="sourceZoomControls"></div>
          </div>
          <div id="sourceBody" class="source-body"></div>
        </aside>
        <section id="ocrPane" class="ocr-pane">
          <div id="explainerArea"></div>
          <div id="outputArea"></div>
        </section>
      </div>
    </div>

    <div id="tab-sandbox" class="hidden">
      <div class="panel">
        <h2 style="margin-top:0;">Gemma 4 Translator, Braille (Blind Language) &amp; Unique Codes</h2>
        <p style="color:var(--muted); margin-top:0; font-size:0.9rem;">
          Natural languages via Gemma 4 (English, Hindi, Tamil, Sanskrit, Telugu, Kannada) ·
          Offline bi-directional Braille (English Grade-1 &amp; Bharati) · Unicode, Morse, Binary, Hex, Base64 &amp; NATO.
        </p>
        <div class="sandbox-grid">
          <div>
            <select id="sbSource" style="width:100%; margin-bottom:8px;">{src_opts}</select>
            <textarea id="sbInput" placeholder="Type text in English, Hindi, Tamil, Sanskrit, Telugu, Kannada, Braille, Morse, Unicode...">Hello World 2026</textarea>
          </div>
          <div style="display:flex; flex-direction:column; gap:8px; justify-content:center; padding-top:38px;">
            <button class="btn" onclick="swapSandbox()" title="Swap">⇄</button>
            <button class="btn btn-primary" onclick="runSandbox()">Convert</button>
          </div>
          <div>
            <select id="sbTarget" style="width:100%; margin-bottom:8px;">{tgt_opts}</select>
            <div id="sbOutput" class="code-out"></div>
          </div>
        </div>
        <div id="sbNotice" style="margin-top:10px; font-size:0.84rem; color:var(--muted);"></div>
      </div>
    </div>
  </div>

  <script>
    let lastResult = null;
    let queuedFiles = [];
    let activePdfIdx = 0;
    let imgZoomPct = 100;
    let currentViewMode = 'parallel';
    document.getElementById('sbTarget').value = 'braille_en';

    function toggleTheme() {{
      const el = document.documentElement;
      el.setAttribute('data-theme', el.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
    }}
    function switchTab(name, btn) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('tab-doc').classList.toggle('hidden', name !== 'doc');
      document.getElementById('tab-sandbox').classList.toggle('hidden', name !== 'sandbox');
    }}
    function toggleZone(btn) {{
      const z = btn.getAttribute('data-target');
      const off = btn.classList.toggle('inactive');
      document.querySelectorAll('[data-zone="' + z + '"]').forEach(node => {{
        node.style.display = off ? 'none' : '';
      }});
    }}
    function formatBytes(b) {{
      if (b < 1024) return b + ' B';
      if (b < 1024 * 1024) return (b / 1024).toFixed(1) + ' KB';
      return (b / (1024 * 1024)).toFixed(2) + ' MB';
    }}
    function isPdfFile(f) {{ return f.type === 'application/pdf' || f.name.toLowerCase().endsWith('.pdf'); }}
    function isImgFile(f) {{ return (f.type && f.type.startsWith('image/')) || /\\.(png|jpe?g|webp|gif|bmp|tiff?)$/i.test(f.name); }}
    function onDragOver(ev) {{ ev.preventDefault(); document.getElementById('dropzone').classList.add('dragover'); }}
    function onDragLeave(ev) {{ ev.preventDefault(); document.getElementById('dropzone').classList.remove('dragover'); }}
    function onDrop(ev) {{
      ev.preventDefault();
      document.getElementById('dropzone').classList.remove('dragover');
      if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files.length) addFiles(ev.dataTransfer.files);
    }}
    function addFiles(fileList) {{
      Array.from(fileList).forEach(file => {{
        const entry = {{ file, dataUrl: null, objectUrl: null }};
        if (isPdfFile(file) || isImgFile(file)) entry.objectUrl = URL.createObjectURL(file);
        queuedFiles.push(entry);
        if (isImgFile(file)) {{
          const r = new FileReader();
          r.onload = e => {{ entry.dataUrl = e.target.result; renderPreviews(); renderSourcePane(); }};
          r.readAsDataURL(file);
        }}
      }});
      queuedFiles.sort((a, b) => a.file.name.localeCompare(b.file.name, undefined, {{ numeric: true }}));
      activePdfIdx = 0;
      renderPreviews();
      renderSourcePane();
      document.getElementById('fileInput').value = '';
    }}
    function removeFile(idx) {{
      const entry = queuedFiles[idx];
      if (entry && entry.objectUrl) URL.revokeObjectURL(entry.objectUrl);
      queuedFiles.splice(idx, 1);
      activePdfIdx = 0;
      renderPreviews();
      renderSourcePane();
    }}
    function clearAllFiles() {{
      queuedFiles.forEach(e => {{ if (e.objectUrl) URL.revokeObjectURL(e.objectUrl); }});
      queuedFiles = [];
      activePdfIdx = 0;
      renderPreviews();
      renderSourcePane();
    }}
    function setViewMode(mode, btn) {{
      currentViewMode = mode;
      document.querySelectorAll('.view-btn[data-mode]').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      else {{
        const m = document.querySelector(`.view-btn[data-mode="${{mode}}"]`);
        if (m) m.classList.add('active');
      }}
      const layout = document.getElementById('parallelLayout');
      layout.classList.remove('mode-parallel', 'mode-ocr', 'mode-source', 'mode-none');
      const hasMedia = queuedFiles.some(e => e.objectUrl && (isPdfFile(e.file) || isImgFile(e.file)));
      layout.classList.add(hasMedia ? ('mode-' + mode) : 'mode-none');
    }}
    function adjustImgZoom(delta) {{
      imgZoomPct = delta === 0 ? 100 : Math.max(40, Math.min(260, imgZoomPct + delta));
      document.querySelectorAll('#sourceBody .src-img-card img').forEach(img => {{ img.style.width = imgZoomPct + '%'; }});
      const z = document.getElementById('zoomPctLabel');
      if (z) z.textContent = imgZoomPct + '%';
    }}
    function selectPdf(i) {{ activePdfIdx = i; renderSourcePane(); }}
    function renderSourcePane() {{
      const media = queuedFiles.filter(e => e.objectUrl && (isPdfFile(e.file) || isImgFile(e.file)));
      const viewBar = document.getElementById('viewBar');
      const layout = document.getElementById('parallelLayout');
      const body = document.getElementById('sourceBody');
      const title = document.getElementById('sourcePaneTitle');
      const zoomCtrl = document.getElementById('sourceZoomControls');
      const srcCtrl = document.getElementById('sourceControls');
      if (!media.length) {{
        viewBar.classList.add('hidden');
        layout.classList.remove('mode-parallel', 'mode-ocr', 'mode-source');
        layout.classList.add('mode-none');
        body.innerHTML = ''; zoomCtrl.innerHTML = ''; srcCtrl.innerHTML = '';
        return;
      }}
      viewBar.classList.remove('hidden');
      setViewMode(currentViewMode);
      const pdfs = media.filter(e => isPdfFile(e.file));
      const imgs = media.filter(e => isImgFile(e.file));
      if (pdfs.length && !imgs.length) {{
        const cur = pdfs[Math.min(activePdfIdx, pdfs.length - 1)];
        const pageSpec = document.getElementById('pageRange').value.trim();
        const firstPg = pageSpec.match(/^(\\d+)/);
        const hash = firstPg ? `#page=${{firstPg[1]}}` : '';
        title.textContent = `Source PDF · ${{cur.file.name}}`;
        zoomCtrl.innerHTML = `<a class="view-btn" href="${{cur.objectUrl}}" target="_blank" rel="noopener" style="text-decoration:none;">Open ↗</a>`;
        srcCtrl.innerHTML = pdfs.length > 1
          ? pdfs.map((p, i) => `<button type="button" class="view-btn ${{i === activePdfIdx ? 'active' : ''}}" onclick="selectPdf(${{i}})">${{p.file.name}}</button>`).join('')
          : `<span style="font-size:0.76rem; color:var(--muted);">${{formatBytes(cur.file.size)}}</span>`;
        body.innerHTML = `<iframe class="pdf-frame" src="${{cur.objectUrl}}${{hash}}" title="Source PDF"></iframe>`;
        return;
      }}
      title.textContent = imgs.length && pdfs.length ? `Source (${{pdfs.length}} PDF + ${{imgs.length}} img)` : `Source Images (${{imgs.length}})`;
      zoomCtrl.innerHTML =
        `<button type="button" class="view-btn" onclick="adjustImgZoom(-20)">−</button>` +
        `<span id="zoomPctLabel" style="font-size:0.75rem; color:var(--muted); padding:0 4px;">${{imgZoomPct}}%</span>` +
        `<button type="button" class="view-btn" onclick="adjustImgZoom(20)">+</button>` +
        `<button type="button" class="view-btn" onclick="adjustImgZoom(0)">Fit</button>`;
      srcCtrl.innerHTML = '';
      const parts = [];
      pdfs.forEach(p => parts.push(`<div class="src-img-card"><iframe class="pdf-frame" style="height:560px;" src="${{p.objectUrl}}" title="${{p.file.name}}"></iframe><div class="gallery-cap">PDF · ${{p.file.name}}</div></div>`));
      imgs.forEach((e, i) => parts.push(`<div class="src-img-card"><div style="overflow:auto;"><img src="${{e.objectUrl}}" alt="${{e.file.name}}" style="width:${{imgZoomPct}}%;" /></div><div class="gallery-cap">Page ${{i + 1}} · ${{e.file.name}} (${{formatBytes(e.file.size)}})</div></div>`));
      body.innerHTML = parts.join('');
    }}
    function iconFor(name, type) {{
      if (type && type.startsWith('image/')) return '🖼';
      if (name.toLowerCase().endsWith('.pdf')) return '📄';
      if (name.toLowerCase().endsWith('.json')) return '{{}}';
      return '📝';
    }}
    function renderPreviews() {{
      const strip = document.getElementById('previewStrip');
      const clearBtn = document.getElementById('clearBtn');
      if (!queuedFiles.length) {{ strip.classList.add('hidden'); strip.innerHTML = ''; clearBtn.style.display = 'none'; return; }}
      strip.classList.remove('hidden'); clearBtn.style.display = '';
      strip.innerHTML = queuedFiles.map((e, i) => {{
        const thumb = e.dataUrl ? `<img class="preview-thumb" src="${{e.dataUrl}}" alt="" />` : `<div class="preview-thumb">${{iconFor(e.file.name, e.file.type)}}</div>`;
        return `<div class="preview-item">${{thumb}}<div class="preview-meta"><div class="preview-name" title="${{e.file.name}}">${{e.file.name}}</div><div class="preview-size">${{formatBytes(e.file.size)}}</div></div><button class="preview-remove" onclick="removeFile(${{i}})" title="Remove">×</button></div>`;
      }}).join('');
    }}
    function fileToBase64(file) {{
      return new Promise((resolve, reject) => {{
        const r = new FileReader();
        r.onload = () => {{ const s = String(r.result || ''); const i = s.indexOf(','); resolve(i >= 0 ? s.slice(i + 1) : s); }};
        r.onerror = reject;
        r.readAsDataURL(file);
      }});
    }}
    async function loadSample() {{
      clearAllFiles();
      const txt = await (await fetch('/api/sample')).text();
      document.getElementById('jsonInput').value = txt;
      document.getElementById('jsonDetails').open = true;
      await runParseJson(txt);
    }}
    function renderResponse(data) {{
      lastResult = data;
      const s = data.stats || {{}};
      document.getElementById('statsContainer').innerHTML = [
        ['Pages', s.total_pages ?? 0],
        ['Images', data.figures_count ?? 0],
        ['Tables', data.tables_count ?? 0],
        ['Noise Stripped', s.stripped_noise_blocks ?? 0],
        ['Para Merges', s.cross_page_paragraph_merges ?? 0],
        ['Warnings', data.warnings_count ?? 0],
      ].map(([k, v]) => `<div class="stat-card"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join('');
      document.getElementById('filterBar').classList.toggle('hidden', !data.html_fragment);
      document.getElementById('askBar').classList.toggle('hidden', !data.html_fragment);
      document.getElementById('explainerArea').innerHTML = '';
      document.getElementById('noticeArea').innerHTML = data.notice ? `<div class="notice-banner">${{data.notice}}</div>` : '';
      if (data.translated_html) {{
        document.getElementById('outputArea').innerHTML =
          `<div class="split-grid"><div><h2 class="col-heading">Original Reconstructed</h2>${{data.html_fragment}}</div>` +
          `<div><h2 class="col-heading">Translated (${{data.target_lang}} · ${{data.translation_engine}})</h2>${{data.translated_html}}</div></div>`;
      }} else {{
        document.getElementById('outputArea').innerHTML = data.html_fragment || '';
      }}
      renderSourcePane();
    }}
    async function runParseJson(raw) {{
      const resp = await fetch('/api/parse', {{
        method: 'POST', headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          payload: JSON.parse(raw),
          target_lang: document.getElementById('docTargetLang').value || null
        }})
      }});
      const data = await resp.json();
      if (!resp.ok) {{ alert(data.error || 'Parse failed'); return; }}
      renderResponse(data);
    }}
    async function runProcess() {{
      if (queuedFiles.length > 0) {{
        document.getElementById('noticeArea').innerHTML = '<div class="notice-banner">Processing with PyMuPDF + Gemma 4…</div>';
        const encoded = await Promise.all(queuedFiles.map(async e => ({{
          name: e.file.name, mime_type: e.file.type || 'application/octet-stream', data_b64: await fileToBase64(e.file)
        }})));
        const resp = await fetch('/api/upload', {{
          method: 'POST', headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{
            files: encoded,
            ocr_lang: document.getElementById('ocrLang').value,
            force_ocr: document.getElementById('forceOcr').checked,
            page_range: document.getElementById('pageRange').value.trim() || null,
            target_lang: document.getElementById('docTargetLang').value || null
          }})
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          document.getElementById('noticeArea').innerHTML = `<div class="notice-banner">${{data.error || 'Upload failed'}}</div>`;
          return;
        }}
        renderResponse(data);
        return;
      }}
      const raw = document.getElementById('jsonInput').value.trim();
      if (!raw) {{ alert('Drop a PDF/image/file, paste OCR JSON, or click Load Sample first.'); return; }}
      await runParseJson(raw);
    }}
    async function askExplainer() {{
      const q = document.getElementById('explainQuestion').value.trim();
      document.getElementById('noticeArea').innerHTML = '<div class="notice-banner">Explaining with Gemma 4…</div>';
      const resp = await fetch('/api/explain', {{
        method: 'POST', headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ question: q || null }})
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        document.getElementById('noticeArea').innerHTML = `<div class="notice-banner">${{data.error || 'Explain failed'}}</div>`;
        return;
      }}
      const expArea = document.getElementById('explainerArea');
      if (expArea && data.explainer_html) expArea.innerHTML = data.explainer_html;
      document.getElementById('noticeArea').innerHTML = data.notice ? `<div class="notice-banner">${{data.notice}}</div>` : '';
    }}
    function downloadOutput(fmt) {{
      if (!lastResult) {{ alert('Run Reconstruct first.'); return; }}
      let content = lastResult.markdown;
      let mime = 'text/markdown';
      let fname = 'reconstructed.md';
      if (fmt === 'html') {{ content = lastResult.full_html; mime = 'text/html'; fname = 'reconstructed.html'; }}
      else if (fmt === 'hocr') {{ content = lastResult.hocr || ''; mime = 'application/xhtml+xml'; fname = 'reconstructed.hocr'; }}
      if (!content) {{ alert('No ' + fmt.toUpperCase() + ' output available yet.'); return; }}
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([content], {{ type: mime }}));
      a.download = fname;
      a.click();
    }}
    function swapSandbox() {{
      const s = document.getElementById('sbSource');
      const t = document.getElementById('sbTarget');
      const out = document.getElementById('sbOutput').textContent;
      const prevT = t.value;
      if (s.value !== 'auto') t.value = s.value;
      s.value = prevT;
      if (out) document.getElementById('sbInput').value = out;
      runSandbox();
    }}
    async function runSandbox() {{
      const resp = await fetch('/api/translate', {{
        method: 'POST', headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          text: document.getElementById('sbInput').value,
          source_lang: document.getElementById('sbSource').value,
          target_lang: document.getElementById('sbTarget').value
        }})
      }});
      const data = await resp.json();
      document.getElementById('sbOutput').textContent = data.text || '';
      document.getElementById('sbNotice').textContent =
        `Detected: ${{data.source_lang}} → ${{data.target_lang}} (${{data.engine}})` + (data.notice ? ` · ${{data.notice}}` : '');
    }}
    async function loadModelStatus() {{
      try {{
        const s = await (await fetch('/api/status')).json();
        const dot = s.available ? '#34d399' : '#f59e0b';
        const t = s.tesseract || {{}};
        const tDot = t.available ? '#34d399' : '#f59e0b';
        const tText = t.available
          ? `Tesseract hOCR: <b>${{t.version || 'ready'}}</b> (${{(t.langs || []).join(', ')}})`
          : 'Tesseract hOCR: not found';
        document.getElementById('modelBadge').innerHTML =
          `<span title="${{t.path || ''}}"><strong style="color:${{tDot}}">●</strong> ${{tText}}</span>` +
          `<span title="${{s.detail}}"><strong style="color:${{dot}}">●</strong> Active Model: <b>${{s.model}}</b> — ${{s.detail}}</span>`;
      }} catch (_) {{}}
    }}
    {TABLE_BEAUTIFIER_JS}
    loadModelStatus();
    runSandbox();
  </script>
</body>
</html>
"""


def _build_response_payload(
    doc: ReconstructedDocument,
    target_lang: str | None,
    vlm_client: Any,
    extra_notice: str = "",
    hocr_pages: list[PageDocument] | None = None,
    hocr_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _LAST_DOC.clear()
    if doc.blocks:
        _LAST_DOC.append(doc)
    tr = None
    if target_lang:
        tr = translate_document(doc, target_lang=str(target_lang), vlm_client=vlm_client)
    notices = [n for n in (extra_notice, tr.notice if tr else "") if n]
    exp = explain_document(doc, use_ollama=False) if doc.blocks else None
    src_pages = hocr_pages if hocr_pages else ([PageDocument(page_number=1, blocks=doc.blocks)] if doc.blocks else [])
    hocr_xml = pages_to_hocr(src_pages) if src_pages else ""
    summary = hocr_summary if hocr_summary is not None else summarize_hocr(src_pages)
    return {
        "stats": doc.stats.model_dump(),
        "hocr": hocr_xml,
        "hocr_summary": summary,
        "warnings_count": len(doc.warnings),
        "figures_count": len(exp.figures) if exp else 0,
        "tables_count": len(exp.tables) if exp else 0,
        "markdown": doc.markdown,
        "html_fragment": render_document_fragment(doc),
        "translated_html": render_document_fragment(doc, translation=tr) if tr else None,
        "target_lang": target_lang,
        "translation_engine": tr.engine if tr else None,
        "notice": " · ".join(notices),
        "full_html": render_html(doc, translation=tr),
    }


def _handle_upload_request(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    files = body.get("files") or []
    if not files:
        return HTTPStatus.BAD_REQUEST, {"error": "No files provided."}

    ocr_lang = str(body.get("ocr_lang") or "eng").strip()
    force_ocr = bool(body.get("force_ocr", False))
    page_range = body.get("page_range")
    target_lang = body.get("target_lang")
    cfg = PipelineConfig(vlm_mode="hybrid")
    g4 = maybe_create_gemma4_client(cfg)
    pipe = ReconstructionPipeline(config=cfg, vlm=g4)

    all_pages: list[PageDocument] = []
    notices: list[str] = []
    next_page_num = 1

    for fobj in files:
        name = str(fobj.get("name", "upload"))
        ext = Path(name).suffix.lower()
        mime = _guess_mime(name, fobj.get("mime_type"))
        try:
            data = base64.b64decode(str(fobj.get("data_b64", "")))
        except Exception as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"Invalid file encoding for {name}: {exc}"}

        if ext in _HOCR_EXTS:
            loaded = parse_hocr_to_pages(data.decode("utf-8", errors="replace"))
            for p in loaded:
                p.page_number = next_page_num
                next_page_num += 1
                all_pages.append(p)
            notices.append(f"Loaded hOCR structure from '{name}' ({len(loaded)} page(s)).")
            continue

        if ext == ".json":
            try:
                loaded = load_pages(json.loads(data.decode("utf-8")), adapter="auto")
            except Exception as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON in {name}: {exc}"}
            for p in loaded:
                if len(files) > 1:
                    p.page_number = next_page_num
                    next_page_num += 1
                all_pages.append(p)
            if len(files) == 1 and loaded:
                next_page_num = max(p.page_number for p in loaded) + 1
            continue

        if ext in _TEXT_EXTS:
            loaded = _text_file_to_pages(data.decode("utf-8", errors="replace"), start_page=next_page_num)
            all_pages.extend(loaded)
            next_page_num += len(loaded)
            continue

        if ext == ".pdf":
            try:
                loaded, total_pdf_pages, scanned_pages = extract_pages_from_pdf_bytes(
                    data=data, page_range=page_range, start_page_offset=next_page_num - 1, extract_images=True
                )
                has_text = any(bool(p.blocks) for p in loaded)
                tinfo = get_tesseract_info()
                all_pdf_text = "\n".join(
                    b.text for p in loaded for b in p.blocks if b.label != RegionLabel.FIGURE and b.text
                )
                missing_expected_script = has_text and not text_has_expected_script(all_pdf_text, ocr_lang)
                max_tess_pages = 25

                if (force_ocr or missing_expected_script) and tinfo["available"]:
                    requested_indices = parse_page_range(page_range, total_pdf_pages)
                    tess_indices = requested_indices[:max_tess_pages]
                    _, tess_pages = run_tesseract_hocr_on_pdf_bytes(
                        data, tess_indices, lang=ocr_lang, start_page_offset=next_page_num - 1
                    )
                    all_pages.extend(tess_pages)
                    next_page_num = max((p.page_number for p in all_pages), default=0) + 1
                    reason = "legacy/non-Unicode font detected" if missing_expected_script and not force_ocr else "forced hOCR"
                    notices.append(
                        f"OCR'd {len(tess_pages)} PDF page(s) with {tinfo['version'] or 'Tesseract'} hOCR ({ocr_lang}; {reason})."
                    )
                    if len(requested_indices) > max_tess_pages:
                        notices.append(
                            f"Showing first {max_tess_pages} of {len(requested_indices)} pages — enter a page range (e.g. 26-50) for more."
                        )
                elif has_text:
                    # For mixed PDFs (some pages have Unicode text, some are scanned images),
                    # run Tesseract hOCR on the scanned pages instead of dropping them.
                    if scanned_pages and tinfo["available"]:
                        scanned_set = set(scanned_pages)
                        tess_indices = [p - 1 - (next_page_num - 1) for p in scanned_pages[:max_tess_pages] if p - 1 - (next_page_num - 1) >= 0]
                        _, tess_pages = run_tesseract_hocr_on_pdf_bytes(
                            data, tess_indices, lang=ocr_lang, start_page_offset=next_page_num - 1
                        )
                        by_pnum = {p.page_number: p for p in tess_pages}
                        merged_pages = [by_pnum.get(p.page_number, p) if p.page_number in scanned_set else p for p in loaded]
                        all_pages.extend(merged_pages)
                        next_page_num = max(p.page_number for p in merged_pages) + 1
                        notices.append(
                            f"Extracted {len(loaded) - len(tess_pages)} text page(s) + OCR'd {len(tess_pages)} scanned page(s) with {tinfo['version'] or 'Tesseract'} hOCR ({ocr_lang})."
                        )
                    else:
                        all_pages.extend(loaded)
                        next_page_num = max(p.page_number for p in loaded) + 1
                        notices.append(
                            f"Extracted {len(loaded)} of {total_pdf_pages} PDF pages (context, images & tables)."
                            if len(loaded) < total_pdf_pages
                            else f"Extracted all {total_pdf_pages} pages from '{name}' (context, images & tables)."
                        )
                        if scanned_pages:
                            notices.append(
                                f"{len(scanned_pages)} scanned page(s) have no text layer; start Gemma 4 (Ollama) or install Tesseract for OCR."
                            )
                elif scanned_pages and tinfo["available"]:
                    tess_indices = [p - 1 - (next_page_num - 1) for p in scanned_pages[:max_tess_pages] if p - 1 - (next_page_num - 1) >= 0]
                    _, tess_pages = run_tesseract_hocr_on_pdf_bytes(
                        data, tess_indices, lang=ocr_lang, start_page_offset=next_page_num - 1
                    )
                    all_pages.extend(tess_pages)
                    next_page_num = max((p.page_number for p in all_pages), default=0) + 1
                    used_langs = sorted({str(p.metadata.get("ocr_lang") or ocr_lang) for p in tess_pages})
                    notices.append(f"OCR'd {len(tess_pages)} scanned PDF page(s) with {tinfo['version'] or 'Tesseract'} hOCR ({', '.join(used_langs)}).")
                    if len(scanned_pages) > max_tess_pages:
                        notices.append(
                            f"Showing first {max_tess_pages} of {len(scanned_pages)} scanned pages — enter a page range for more."
                        )
                elif g4 is not None:
                    import pymupdf

                    tmp = pymupdf.open(stream=data, filetype="pdf")
                    for idx in range(min(5, tmp.page_count)):
                        pix = tmp.load_page(idx).get_pixmap(dpi=150)
                        pnum = idx + 1 + (next_page_num - 1)
                        extracted = g4.extract_page_from_bytes(pix.tobytes("png"), "image/png", pnum, f"{name}#p{pnum}")
                        all_pages.extend(_extracted_dicts_to_pages(extracted, fallback_page=pnum))
                    tmp.close()
                    next_page_num = max((p.page_number for p in all_pages), default=0) + 1
                    notices.append(f"Scanned PDF OCR completed with Gemma 4 ({g4.model}).")
                else:
                    notices.append(
                        f"'{name}' appears to be a scanned PDF with no text layer. Start Ollama (`ollama serve` + `ollama signin`) for Gemma 4 Vision OCR."
                    )
            except Exception as exc:
                notices.append(f"PDF extraction failed for '{name}': {exc}")
            continue

        if ext in _IMAGE_EXTS:
            tinfo = get_tesseract_info()
            if tinfo["available"]:
                try:
                    _, tess_pages = run_tesseract_hocr_on_image_bytes(data, lang=ocr_lang, page_number=next_page_num)
                    all_pages.extend(tess_pages)
                    next_page_num += len(tess_pages)
                    used_lang = str(tess_pages[0].metadata.get("ocr_lang") or ocr_lang) if tess_pages else ocr_lang
                    auto_note = f" (auto-detected from {ocr_lang})" if used_lang != ocr_lang else ""
                    notices.append(f"Extracted '{name}' using {tinfo['version'] or 'Tesseract'} hOCR ({used_lang}{auto_note}).")
                except Exception as exc:
                    notices.append(f"Tesseract hOCR failed for '{name}': {exc}")
            elif g4 is not None:
                try:
                    extracted = g4.extract_page_from_bytes(data, mime, next_page_num, name)
                    loaded = _extracted_dicts_to_pages(extracted, fallback_page=next_page_num)
                    all_pages.extend(loaded)
                    next_page_num = max(p.page_number for p in loaded) + 1
                    notices.append(f"Extracted '{name}' via Gemma 4 ({g4.model}).")
                except Exception as exc:
                    notices.append(f"Gemma 4 Vision OCR failed for '{name}': {exc}")
            else:
                notices.append(
                    f"'{name}' previewed beside this panel. Install Tesseract 5.5 or start Ollama (`gemma4:e2b`) for OCR."
                )
            continue

        notices.append(f"Unsupported file skipped: '{name}'.")

    if not all_pages:
        return HTTPStatus.OK, _build_response_payload(
            ReconstructedDocument(), target_lang=None, vlm_client=None, extra_notice=" · ".join(notices)
        )

    # Step 1: Build exact hOCR structural summary BEFORE Gemma 4 E2B refinement
    hocr_summary = summarize_hocr(all_pages)
    # Step 2: If Gemma 4 E2B (Ollama) is live, pass structured hOCR context for grounded fixes
    if g4 is not None:
        all_pages, refine_info = refine_pages_with_gemma4_e2b(all_pages, g4)
        hocr_summary["gemma4_e2b_refinement"] = refine_info
        if refine_info["changes_applied"]:
            notices.append(
                f"Gemma 4 E2B refined {refine_info['changes_applied']} hOCR block(s) "
                f"({refine_info['changes_rejected_guardrail']} unsafe edit(s) blocked)."
            )
    else:
        notices.append(
            f"hOCR structure ready ({hocr_summary['blocks']} blocks, {hocr_summary['words']} words, "
            f"{hocr_summary['avg_confidence_pct']}% conf). Start Ollama with `gemma4:e2b` for AI context refinement."
        )

    doc = pipe.run(all_pages)
    return HTTPStatus.OK, _build_response_payload(
        doc,
        target_lang=target_lang,
        vlm_client=g4,
        extra_notice=" · ".join(notices),
        hocr_pages=all_pages,
        hocr_summary=hocr_summary,
    )


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                self._send(HTTPStatus.OK, _render_app_page().encode("utf-8"), "text/html; charset=utf-8")
                return
            if self.path == "/api/status":
                st = get_gemma4_status()
                st["tesseract"] = get_tesseract_info()
                self._send(HTTPStatus.OK, json.dumps(st).encode("utf-8"), "application/json; charset=utf-8")
                return
            if self.path == "/api/languages":
                payload = {
                    k: {"code": v.code, "name": v.name, "native_name": v.native_name, "category": v.category, "deterministic": v.deterministic}
                    for k, v in LANGUAGES.items()
                }
                self._send(HTTPStatus.OK, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                return
            if self.path == "/api/sample":
                sp = _find_sample_json()
                if sp is not None:
                    self._send(HTTPStatus.OK, sp.read_bytes(), "application/json; charset=utf-8")
                else:
                    self._send(HTTPStatus.NOT_FOUND, b'{"error":"sample not found"}', "application/json")
                return
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length > _MAX_UPLOAD_BYTES:
                self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, json.dumps({"error": "Upload exceeds 100 MB limit."}).encode("utf-8"), "application/json")
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send(HTTPStatus.BAD_REQUEST, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return

            if self.path == "/api/translate":
                cfg = PipelineConfig(vlm_mode="hybrid")
                client = maybe_create_gemma4_client(cfg)
                res = translate_text(
                    text=str(body.get("text", "")),
                    target_lang=str(body.get("target_lang", "braille_en")),
                    source_lang=str(body.get("source_lang", "auto")),
                    vlm_client=client,
                )
                self._send(HTTPStatus.OK, res.model_dump_json().encode("utf-8"), "application/json; charset=utf-8")
                return

            if self.path == "/api/parse":
                try:
                    cfg = PipelineConfig(vlm_mode="hybrid")
                    pipe = ReconstructionPipeline(config=cfg)
                    doc = pipe.run_from_source(body["payload"], adapter="auto")
                    resp = _build_response_payload(doc, target_lang=body.get("target_lang"), vlm_client=pipe.vlm)
                    self._send(HTTPStatus.OK, json.dumps(resp, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                except Exception as exc:
                    self._send(HTTPStatus.BAD_REQUEST, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return

            if self.path == "/api/explain":
                if not _LAST_DOC:
                    self._send(HTTPStatus.BAD_REQUEST, json.dumps({"error": "Reconstruct a document first."}).encode("utf-8"), "application/json")
                    return
                exp = explain_document(
                    _LAST_DOC[0], use_ollama=True, ollama_model=str(body.get("model") or "gemma4:e2b"), question=body.get("question")
                )
                self._send(
                    HTTPStatus.OK,
                    json.dumps({"explanation": exp.model_dump(), "explainer_html": render_explainer_html(exp), "notice": exp.notice}, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if self.path == "/api/upload":
                try:
                    status, resp = _handle_upload_request(body)
                    self._send(status, json.dumps(resp, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                except Exception as exc:
                    self._send(HTTPStatus.BAD_REQUEST, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return

            self._send(HTTPStatus.NOT_FOUND, b'{"error":"unknown endpoint"}', "application/json")

    return _Handler


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _make_handler())


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    httpd = create_server(host=host, port=port)
    print(f"docreconstruct Studio (Gemma 4) running at http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        httpd.server_close()
