"""hOCR (HTML OCR) generator, parser, and Gemma 4 E2B structure-preserving refiner.

Implements the exact hOCR-first pipeline:
1. **Generate hOCR XHTML** (``pages_to_hocr``) from any PDF or ``PageDocument`` list using
   standard classes (``ocr_page``, ``ocr_carea``, ``ocr_par``, ``ocr_line``, ``ocrx_word``)
   and ``title="bbox x0 y0 x1 y1; x_wconf N"`` attributes.
2. **Parse hOCR XHTML** (``parse_hocr_to_pages``) back into canonical ``PageDocument`` +
   ``LayoutBlock`` + ``TextSpan`` objects preserving exact bounding boxes, reading order,
   column areas, and word-level OCR confidence scores.
3. **Gemma 4 E2B Structure-Preserving Refinement** (``refine_pages_with_gemma4_e2b``):
   feeds the compact structured hOCR context (block IDs, labels, bbox, text, confidence)
   to **Gemma 4 E2B** (``gemma4:e2b``), applies approved label/heading/text fixes back
   onto the **exact same hOCR blocks**, and rejects any numeric/currency/date hallucination
   via Stage 5 grounding so coordinates and facts stay 100% intact.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from docreconstruct.models import (
    BBox,
    LayoutBlock,
    PageDocument,
    RegionLabel,
    TextSpan,
)
from docreconstruct.stage5_grounding import extract_critical_values

_BBOX_RE = re.compile(r"\bbbox\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
_WCONF_RE = re.compile(r"\bx_wconf\s+(\d+(?:\.\d+)?)")
_WORD_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)

# Unicode script ranges for Indic OCR language verification
_LANG_SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "tam": (0x0B80, 0x0BFF),
    "hin": (0x0900, 0x097F),
    "san": (0x0900, 0x097F),
    "tel": (0x0C00, 0x0C7F),
    "kan": (0x0C80, 0x0CFF),
}
_OSD_SCRIPT_TO_LANG: dict[str, str] = {
    "tamil": "tam+eng",
    "devanagari": "hin+eng",
    "telugu": "tel+eng",
    "kannada": "kan+eng",
}
_SCRIPT_NAME_RE = re.compile(r"^Script:\s*([A-Za-z]+)", re.MULTILINE)


def text_has_expected_script(text: str, ocr_lang: str) -> bool:
    """Return True if ``text`` contains characters matching the selected Indic ``ocr_lang``."""
    parts = [p.strip().lower() for p in (ocr_lang or "eng").split("+") if p.strip()]
    indic_parts = [p for p in parts if p in _LANG_SCRIPT_RANGES]
    if not indic_parts:
        return True
    for ch in text:
        cp = ord(ch)
        for p in indic_parts:
            lo, hi = _LANG_SCRIPT_RANGES[p]
            if lo <= cp <= hi:
                return True
    return False


def detect_script_lang_from_image_bytes(image_bytes: bytes) -> str | None:
    """Use Tesseract OSD (--psm 0) to detect Indic scripts (Tamil, Hindi, Telugu, Kannada)."""
    exe = find_tesseract_exe()
    if not exe:
        return None
    tessdata = find_tessdata_dir()
    with tempfile.TemporaryDirectory(prefix="docreconstruct_osd_") as tmpdir:
        img_path = Path(tmpdir) / "page.png"
        img_path.write_bytes(image_bytes)
        cmd = [exe]
        if tessdata:
            cmd.extend(["--tessdata-dir", tessdata])
        cmd.extend([str(img_path), "stdout", "--psm", "0"])
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=20)
            out = (proc.stdout or b"").decode("utf-8", errors="replace")
        except Exception:
            return None
    m = _SCRIPT_NAME_RE.search(out)
    if not m:
        return None
    return _OSD_SCRIPT_TO_LANG.get(m.group(1).strip().lower())


def _parse_bbox_from_title(title: str, default: tuple[float, float, float, float] = (0.0, 0.0, 612.0, 792.0)) -> BBox:
    m = _BBOX_RE.search(title)
    if not m:
        return BBox(x0=default[0], y0=default[1], x1=default[2], y1=default[3])
    return BBox(x0=float(m.group(1)), y0=float(m.group(2)), x1=float(m.group(3)), y1=float(m.group(4)))


def _parse_wconf_from_title(title: str) -> float:
    m = _WCONF_RE.search(title)
    if not m:
        return 1.0
    val = float(m.group(1))
    return max(0.0, min(1.0, val / 100.0 if val > 1.0 else val))


# ---------------------------------------------------------------------------
# 0. Real Tesseract 5.5 hOCR Execution
# ---------------------------------------------------------------------------
_WINDOWS_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)
_LOCAL_TESSDATA_DIR = Path(__file__).resolve().parent.parent.parent / "tessdata"


def find_tessdata_dir() -> str | None:
    """Locate tessdata directory (prefers TESSDATA_PREFIX, then repo E:\\ocr\\tessdata)."""
    env_dir = os.environ.get("TESSDATA_PREFIX")
    if env_dir and Path(env_dir).is_dir():
        return env_dir
    if _LOCAL_TESSDATA_DIR.is_dir() and any(_LOCAL_TESSDATA_DIR.glob("*.traineddata")):
        return str(_LOCAL_TESSDATA_DIR)
    return None


def find_tesseract_exe() -> str | None:
    """Locate the Tesseract executable (checks TESSERACT_CMD, PATH, and standard Windows dirs)."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd
    which = shutil.which("tesseract")
    if which:
        return which
    for cand in _WINDOWS_TESSERACT_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return None


def get_tesseract_info() -> dict[str, Any]:
    """Return installed Tesseract executable path, tessdata dir, version string, and installed languages."""
    exe = find_tesseract_exe()
    if not exe:
        return {"available": False, "path": None, "tessdata_dir": None, "version": None, "langs": []}
    tessdata = find_tessdata_dir()
    version = ""
    langs: list[str] = []
    try:
        v = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=5)
        first = (v.stdout or v.stderr).splitlines()
        version = first[0].strip() if first else ""
    except Exception:
        pass
    try:
        lang_cmd = [exe]
        if tessdata:
            lang_cmd.extend(["--tessdata-dir", tessdata])
        lang_cmd.append("--list-langs")
        lg = subprocess.run(lang_cmd, capture_output=True, text=True, timeout=5)
        for ln in (lg.stdout or "").splitlines()[1:]:
            tok = ln.strip()
            if tok:
                langs.append(tok)
    except Exception:
        pass
    return {"available": True, "path": exe, "tessdata_dir": tessdata, "version": version, "langs": langs}


def run_tesseract_hocr_on_image_bytes(
    image_bytes: bytes,
    lang: str | None = None,
    psm: int = 3,
    page_number: int = 1,
    dpi: int = 300,
    oem: int = 1,
    timeout: int = 120,
) -> tuple[str, list[PageDocument]]:
    """Run real Tesseract 5.5 hOCR (LSTM ``--oem 1``) on image bytes and return ``(hocr_xhtml, parsed_pages)``."""
    exe = find_tesseract_exe()
    if not exe:
        raise RuntimeError(
            "Tesseract is not installed. Install Tesseract 5.5 with: "
            "winget install --id tesseract-ocr.tesseract"
        )
    tessdata = find_tessdata_dir()
    chosen_lang = (lang or os.environ.get("TESSERACT_LANG") or "eng").strip()
    with tempfile.TemporaryDirectory(prefix="docreconstruct_tess_") as tmpdir:
        img_path = Path(tmpdir) / f"page_{page_number}.png"
        img_path.write_bytes(image_bytes)
        cmd = [exe]
        if tessdata:
            cmd.extend(["--tessdata-dir", tessdata])
        cmd.extend([
            str(img_path),
            "stdout",
            "-l", chosen_lang,
            "--oem", str(oem),
            "--psm", str(psm),
            "--dpi", str(dpi),
            "-c", "tessedit_create_hocr=1",
            "hocr",
        ])
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tesseract failed (exit {proc.returncode}): {err}")
        hocr_xml = proc.stdout.decode("utf-8", errors="replace")

    pages = parse_hocr_to_pages(hocr_xml)
    # Smart auto-retry: if default "eng" yields very low confidence on a non-Latin page
    # (e.g. user dropped a Tamil/Hindi/Telugu/Kannada image without switching OCR Language),
    # probe script via Tesseract OSD and re-run with the detected Indic pack.
    span_list = [sp for p in pages for b in p.blocks for sp in b.spans]
    avg_conf = (sum(sp.confidence for sp in span_list) / len(span_list)) if span_list else 0.0
    if chosen_lang == "eng" and (not pages or not any(p.blocks for p in pages) or avg_conf < 0.55):
        detected_lang = detect_script_lang_from_image_bytes(image_bytes)
        if detected_lang and detected_lang != chosen_lang:
            avail = set(get_tesseract_info().get("langs") or [])
            needed = [p for p in detected_lang.split("+")]
            if all(p in avail for p in needed):
                alt_xml, alt_pages = run_tesseract_hocr_on_image_bytes(
                    image_bytes,
                    lang=detected_lang,
                    psm=psm,
                    page_number=page_number,
                    dpi=dpi,
                    oem=oem,
                    timeout=timeout,
                )
                alt_conf = (
                    sum(sp.confidence for p in alt_pages for b in p.blocks for sp in b.spans)
                    / max(1, sum(len(b.spans) for p in alt_pages for b in p.blocks))
                    if any(b.spans for p in alt_pages for b in p.blocks)
                    else 0.0
                )
                if alt_pages and any(p.blocks for p in alt_pages) and alt_conf > avg_conf + 0.12:
                    return alt_xml, alt_pages

    for idx, p in enumerate(pages):
        p.page_number = page_number + idx
        p.metadata["ocr_engine"] = "tesseract_hocr"
        p.metadata["ocr_lang"] = chosen_lang
        for b in p.blocks:
            b.page = p.page_number
            b.source_pages = [p.page_number]
    return hocr_xml, pages


def run_tesseract_hocr_on_pdf_bytes(
    pdf_bytes: bytes,
    page_indices: list[int],
    lang: str | None = None,
    psm: int = 3,
    dpi: int = 300,
    start_page_offset: int = 0,
) -> tuple[str, list[PageDocument]]:
    """Render selected PDF pages at 300 DPI and run real Tesseract 5.5 hOCR on each page."""
    import pymupdf

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    all_pages: list[PageDocument] = []
    xml_parts: list[str] = []
    try:
        for idx in page_indices:
            pix = doc.load_page(idx).get_pixmap(dpi=dpi)
            pnum = idx + 1 + start_page_offset
            hxml, parsed = run_tesseract_hocr_on_image_bytes(
                pix.tobytes("png"),
                lang=lang,
                psm=psm,
                page_number=pnum,
                dpi=dpi,
            )
            xml_parts.append(hxml)
            all_pages.extend(parsed)
    finally:
        doc.close()
    combined_hocr = pages_to_hocr(all_pages, title="Tesseract hOCR") if all_pages else (xml_parts[0] if xml_parts else "")
    return combined_hocr, all_pages


# ---------------------------------------------------------------------------
# 1. hOCR XHTML Generator
# ---------------------------------------------------------------------------
def pages_to_hocr(pages: list[PageDocument], title: str = "docreconstruct hOCR") -> str:
    """Serialize PageDocuments into valid standard hOCR XHTML."""
    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"',
        '  "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">',
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">',
        "<head>",
        f"  <title>{html.escape(title)}</title>",
        '  <meta http-equiv="Content-Type" content="text/html;charset=utf-8" />',
        '  <meta name="ocr-system" content="docreconstruct-hocr+gemma4:e2b" />',
        '  <meta name="ocr-capabilities" content="ocr_page ocr_carea ocr_par ocr_line ocrx_word" />',
        "</head>",
        "<body>",
    ]

    for page in sorted(pages, key=lambda p: p.page_number):
        pw, ph = int(round(page.width)), int(round(page.height))
        lines.append(
            f'  <div class="ocr_page" id="page_{page.page_number}" title="bbox 0 0 {pw} {ph}; ppageno {page.page_number - 1}">'
        )
        # Group blocks by column index into ocr_carea regions
        by_col: dict[int, list[LayoutBlock]] = {}
        for blk in page.blocks:
            col_key = blk.column_index if blk.column_index is not None else 0
            by_col.setdefault(col_key, []).append(blk)

        for carea_idx, (_, col_blocks) in enumerate(sorted(by_col.items()), start=1):
            if not col_blocks:
                continue
            cx0 = int(round(min(b.bbox.x0 for b in col_blocks)))
            cy0 = int(round(min(b.bbox.y0 for b in col_blocks)))
            cx1 = int(round(max(b.bbox.x1 for b in col_blocks)))
            cy1 = int(round(max(b.bbox.y1 for b in col_blocks)))
            lines.append(
                f'    <div class="ocr_carea" id="block_{page.page_number}_{carea_idx}" title="bbox {cx0} {cy0} {cx1} {cy1}">'
            )

            for p_idx, blk in enumerate(col_blocks, start=1):
                if blk.label == RegionLabel.FIGURE:
                    continue
                bx0, by0, bx1, by1 = (
                    int(round(blk.bbox.x0)),
                    int(round(blk.bbox.y0)),
                    int(round(blk.bbox.x1)),
                    int(round(blk.bbox.y1)),
                )
                role = html.escape(blk.label.value)
                lines.append(
                    f'      <p class="ocr_par" id="{html.escape(blk.id)}" data-label="{role}" title="bbox {bx0} {by0} {bx1} {by1}">'
                )

                # Emit word-level spans when present; otherwise synthesize clean line/words from text
                if blk.spans:
                    lines.append(
                        f'        <span class="ocr_line" id="{html.escape(blk.id)}_l1" title="bbox {bx0} {by0} {bx1} {by1}">'
                    )
                    for w_idx, sp in enumerate(blk.spans, start=1):
                        sx0, sy0, sx1, sy1 = (
                            int(round(sp.bbox.x0)),
                            int(round(sp.bbox.y0)),
                            int(round(sp.bbox.x1)),
                            int(round(sp.bbox.y1)),
                        )
                        wc = int(round(max(0.0, min(1.0, sp.confidence)) * 100))
                        lines.append(
                            f'          <span class="ocrx_word" id="{html.escape(blk.id)}_w{w_idx}" '
                            f'title="bbox {sx0} {sy0} {sx1} {sy1}; x_wconf {wc}">{html.escape(sp.text)}</span>'
                        )
                    lines.append("        </span>")
                else:
                    text_src = blk.text.strip()
                    if not text_src and blk.table is not None:
                        text_src = "\n".join(" | ".join(row) for row in blk.table.to_matrix())
                    for l_idx, ln in enumerate(text_src.splitlines() or [""], start=1):
                        ln_s = ln.strip()
                        if not ln_s:
                            continue
                        lines.append(
                            f'        <span class="ocr_line" id="{html.escape(blk.id)}_l{l_idx}" title="bbox {bx0} {by0} {bx1} {by1}">'
                        )
                        wc = int(round(max(0.0, min(1.0, blk.confidence)) * 100))
                        for w_idx, tok in enumerate(ln_s.split(), start=1):
                            lines.append(
                                f'          <span class="ocrx_word" id="{html.escape(blk.id)}_l{l_idx}_w{w_idx}" '
                                f'title="bbox {bx0} {by0} {bx1} {by1}; x_wconf {wc}">{html.escape(tok)}</span>'
                            )
                        lines.append("        </span>")
                lines.append("      </p>")

            lines.append("    </div>")
        lines.append("  </div>")

    lines.extend(["</body>", "</html>", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. hOCR XHTML Parser -> canonical PageDocument list
# ---------------------------------------------------------------------------
class _HOCRParser(HTMLParser):
    """Lightweight stdlib parser for standard hOCR XHTML documents."""

    def __init__(self) -> None:
        super().__init__()
        self.pages: list[PageDocument] = []
        self._stack: list[str] = []  # track element types pushed
        self._cur_page: PageDocument | None = None
        self._page_counter = 0
        self._carea_counter = 0
        self._par_id: str | None = None
        self._par_label: str | None = None
        self._par_bbox: BBox | None = None
        self._par_lines: list[list[str]] = []
        self._par_spans: list[TextSpan] = []
        self._cur_line_words: list[str] = []
        self._in_word = False
        self._cur_word_bbox: BBox | None = None
        self._cur_word_conf = 1.0
        self._cur_word_text: list[str] = []
        self._par_raw_text: list[str] = []

    def _classes(self, attrs: dict[str, str]) -> set[str]:
        return set(attrs.get("class", "").lower().split())

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = {k.lower(): (v or "") for k, v in attrs_list}
        classes = self._classes(attrs)
        title = attrs.get("title", "")

        if "ocr_page" in classes:
            self._page_counter += 1
            bbox = _parse_bbox_from_title(title, (0.0, 0.0, 612.0, 792.0))
            self._cur_page = PageDocument(
                page_number=self._page_counter,
                width=max(1.0, bbox.x1 - bbox.x0),
                height=max(1.0, bbox.y1 - bbox.y0),
            )
            self._carea_counter = 0
            self.pages.append(self._cur_page)
            self._stack.append("page")
            return

        if "ocr_carea" in classes:
            self._carea_counter += 1
            self._stack.append("carea")
            return

        if "ocr_par" in classes or "ocr_header" in classes or "ocr_caption" in classes or "ocr_footer" in classes:
            if self._cur_page is None:
                self._page_counter += 1
                self._cur_page = PageDocument(page_number=self._page_counter)
                self.pages.append(self._cur_page)
            self._par_id = attrs.get("id") or f"p{self._cur_page.page_number}_hocr_{len(self._cur_page.blocks)}"
            data_lbl = attrs.get("data-label", "").lower()
            if data_lbl:
                self._par_label = data_lbl
            elif "ocr_header" in classes:
                self._par_label = "header"
            elif "ocr_caption" in classes:
                self._par_label = "caption"
            elif "ocr_footer" in classes:
                self._par_label = "footer"
            else:
                self._par_label = "paragraph"
            self._par_bbox = _parse_bbox_from_title(title, (50.0, 80.0, 560.0, 120.0))
            self._par_lines = []
            self._par_spans = []
            self._par_raw_text = []
            self._stack.append("par")
            return

        if "ocr_line" in classes or "ocr_textfloat" in classes:
            self._cur_line_words = []
            self._stack.append("line")
            return

        if "ocrx_word" in classes or "ocr_word" in classes:
            self._in_word = True
            self._cur_word_bbox = _parse_bbox_from_title(title, (50.0, 80.0, 120.0, 96.0))
            self._cur_word_conf = _parse_wconf_from_title(title)
            self._cur_word_text = []
            self._stack.append("word")
            return

        self._stack.append(tag.lower())

    def handle_data(self, data: str) -> None:
        if self._in_word:
            self._cur_word_text.append(data)
        elif "par" in self._stack and data.strip():
            self._par_raw_text.append(data.strip())

    def _flush_par(self) -> None:
        if self._cur_page is None or self._par_bbox is None:
            return
        line_strs = [" ".join(lw).strip() for lw in self._par_lines if any(w.strip() for w in lw)]
        text = "\n".join(line_strs).strip()
        if not text and self._par_raw_text:
            text = " ".join(self._par_raw_text).strip()
        if not text:
            return
        try:
            lbl = RegionLabel(self._par_label or "paragraph")
        except ValueError:
            lbl = RegionLabel.PARAGRAPH
        avg_conf = (
            sum(s.confidence for s in self._par_spans) / len(self._par_spans)
            if self._par_spans
            else 1.0
        )
        # Keep tight union bbox when word spans exist
        bbox = self._par_bbox
        self._cur_page.blocks.append(
            LayoutBlock(
                id=self._par_id or f"p{self._cur_page.page_number}_hocr_{len(self._cur_page.blocks)}",
                page=self._cur_page.page_number,
                label=lbl,
                text=text,
                raw_text=text,
                bbox=bbox,
                confidence=round(avg_conf, 3),
                spans=list(self._par_spans),
                column_index=max(0, self._carea_counter - 1),
            )
        )
        self._par_id = None
        self._par_bbox = None
        self._par_lines = []
        self._par_spans = []
        self._par_raw_text = []

    def handle_endtag(self, tag: str) -> None:
        if not self._stack:
            return
        top = self._stack.pop()
        if top == "word":
            wt = "".join(self._cur_word_text).strip().rstrip("\u200c\u200d")
            if wt:
                self._cur_line_words.append(wt)
                if self._cur_word_bbox is not None:
                    self._par_spans.append(
                        TextSpan(text=wt, bbox=self._cur_word_bbox, confidence=self._cur_word_conf)
                    )
            self._in_word = False
            self._cur_word_text = []
            self._cur_word_bbox = None
        elif top == "line":
            if self._cur_line_words:
                self._par_lines.append(list(self._cur_line_words))
                self._cur_line_words = []
        elif top == "par":
            if self._cur_line_words:
                self._par_lines.append(list(self._cur_line_words))
                self._cur_line_words = []
            self._flush_par()


def parse_hocr_to_pages(hocr_content: str) -> list[PageDocument]:
    """Parse standard hOCR XHTML string into canonical PageDocuments."""
    parser = _HOCRParser()
    parser.feed(hocr_content)
    return parser.pages


def load_hocr_file(path: str | Path) -> list[PageDocument]:
    return parse_hocr_to_pages(Path(path).read_text(encoding="utf-8", errors="replace"))


def summarize_hocr(pages: list[PageDocument]) -> dict[str, Any]:
    """Return compact structural metrics for the hOCR layer."""
    total_blocks = 0
    total_words = 0
    conf_sum = 0.0
    conf_cnt = 0
    for p in pages:
        for b in p.blocks:
            total_blocks += 1
            if b.spans:
                total_words += len(b.spans)
                for sp in b.spans:
                    conf_sum += sp.confidence
                    conf_cnt += 1
            else:
                total_words += len(b.text.split())
                conf_sum += b.confidence
                conf_cnt += 1
    avg_conf = round((conf_sum / conf_cnt) * 100.0, 1) if conf_cnt else 100.0
    return {
        "pages": len(pages),
        "blocks": total_blocks,
        "words": total_words,
        "avg_confidence_pct": avg_conf,
    }


# ---------------------------------------------------------------------------
# 3. Gemma 4 E2B Structure-Preserving hOCR Refiner
# ---------------------------------------------------------------------------
def _safe_correction(orig: str, revised: str) -> bool:
    """Allow Gemma 4 E2B OCR fixes while blocking hallucinated numbers/currencies/dates."""
    if not revised.strip():
        return False
    # Never let Gemma 4 alter exact numbers, currencies, percentages, or dates!
    if extract_critical_values(orig) != extract_critical_values(revised):
        return False
    # Guard against runaway paraphrasing or summarization
    orig_len = max(1, len(orig.split()))
    rev_len = len(revised.split())
    if rev_len > orig_len * 1.45 + 6 or rev_len < max(1, int(orig_len * 0.55)):
        return False
    return True


def refine_pages_with_gemma4_e2b(
    pages: list[PageDocument],
    client: Any,
    max_pages: int = 8,
) -> tuple[list[PageDocument], dict[str, Any]]:
    """Send compact hOCR block context to Gemma 4 E2B and apply safe, grounded fixes in-place.

    Keeps EVERY bounding box, column area, table structure, and image untouched.
    """
    applied_changes = 0
    rejected_changes = 0
    pages_refined = 0

    for page in pages[:max_pages]:
        text_blocks = [
            b for b in page.blocks
            if b.label not in (RegionLabel.TABLE, RegionLabel.FIGURE) and b.text.strip()
        ]
        if not text_blocks:
            continue
        compact = [
            {
                "id": b.id,
                "label": b.label.value,
                "bbox": [round(b.bbox.x0), round(b.bbox.y0), round(b.bbox.x1), round(b.bbox.y1)],
                "wconf": int(round(b.confidence * 100)),
                "text": b.text[:500],
            }
            for b in text_blocks[:30]
        ]
        prompt = (
            f"You are given structured hOCR blocks for Page {page.page_number}.\n"
            "Fix ONLY obvious OCR spacing/character errors (like broken words or ligature glitches) "
            "and correct each block's `label` using: title, heading, paragraph, list_item, caption, "
            "footnote, sidebar, header, footer, page_number.\n"
            "STRICT RULES:\n"
            "- Return ONLY JSON: {\"blocks\": [{\"id\": \"...\", \"label\": \"...\", \"text\": \"...\"}]}\n"
            "- Keep EVERY number, currency, percentage, date, and proper name EXACT.\n"
            "- Do NOT summarize, paraphrase, merge, or drop blocks.\n"
            f"hOCR blocks:\n{json.dumps(compact, ensure_ascii=False)}"
        )
        try:
            raw = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are a precise hOCR post-correction assistant powered by Gemma 4 E2B. "
                            "Respond ONLY with valid JSON preserving every source fact and number."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                json_mode=True,
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
            parsed = json.loads(cleaned)
            updates = parsed.get("blocks", []) if isinstance(parsed, dict) else []
        except Exception:
            continue

        by_id = {b.id: b for b in text_blocks}
        touched = False
        for upd in updates:
            if not isinstance(upd, dict):
                continue
            bid = str(upd.get("id", ""))
            blk = by_id.get(bid)
            if blk is None:
                continue
            new_lbl_raw = str(upd.get("label", "")).strip().lower()
            if new_lbl_raw:
                try:
                    new_lbl = RegionLabel(new_lbl_raw)
                    if new_lbl not in (RegionLabel.TABLE, RegionLabel.FIGURE) and new_lbl != blk.label:
                        blk.label = new_lbl
                        touched = True
                        applied_changes += 1
                except ValueError:
                    pass
            new_txt = upd.get("text")
            if isinstance(new_txt, str) and new_txt.strip() and new_txt.strip() != blk.text.strip():
                if _safe_correction(blk.text, new_txt):
                    blk.text = new_txt.strip()
                    blk.raw_text = new_txt.strip()
                    blk.metadata["gemma4_e2b_refined"] = True
                    touched = True
                    applied_changes += 1
                else:
                    rejected_changes += 1
        if touched:
            pages_refined += 1

    return pages, {
        "pages_refined": pages_refined,
        "changes_applied": applied_changes,
        "changes_rejected_guardrail": rejected_changes,
    }
