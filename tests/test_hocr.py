"""Tests for hOCR generation, parsing, Gemma 4 E2B structure-preserving refinement, and /api/upload."""

import base64
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from docreconstruct.gemma4_client import Gemma4Client
from docreconstruct.hocr import (
    pages_to_hocr,
    parse_hocr_to_pages,
    refine_pages_with_gemma4_e2b,
    summarize_hocr,
)
from docreconstruct.models import BBox, LayoutBlock, PageDocument, PipelineConfig, RegionLabel, TextSpan
from docreconstruct.pdf_extractor import extract_pages_from_pdf_bytes
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.server import create_server


def test_hocr_roundtrip_preserves_bboxes_and_wconf() -> None:
    pages = [
        PageDocument(
            page_number=1,
            width=612,
            height=792,
            blocks=[
                LayoutBlock(
                    id="p1_h",
                    page=1,
                    label=RegionLabel.TITLE,
                    text="Audit Report",
                    bbox=BBox(x0=50, y0=40, x1=400, y1=80),
                    column_index=0,
                    spans=[
                        TextSpan(text="Audit", bbox=BBox(x0=50, y0=40, x1=160, y1=80), confidence=0.98),
                        TextSpan(text="Report", bbox=BBox(x0=175, y0=40, x1=320, y1=80), confidence=0.92),
                    ],
                ),
                LayoutBlock(
                    id="p1_b",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="Total revenue $1,250.",
                    bbox=BBox(x0=50, y0=120, x1=480, y1=150),
                    column_index=0,
                    spans=[
                        TextSpan(text="Total", bbox=BBox(x0=50, y0=120, x1=100, y1=145), confidence=0.99),
                        TextSpan(text="revenue", bbox=BBox(x0=108, y0=120, x1=190, y1=145), confidence=0.96),
                        TextSpan(text="$1,250.", bbox=BBox(x0=198, y0=120, x1=280, y1=145), confidence=0.95),
                    ],
                ),
            ],
        )
    ]

    xml = pages_to_hocr(pages, title="Roundtrip")
    assert 'class="ocr_page"' in xml
    assert 'class="ocr_carea"' in xml
    assert 'class="ocr_par"' in xml
    assert 'class="ocr_line"' in xml
    assert 'class="ocrx_word"' in xml
    assert "x_wconf 98" in xml

    parsed = parse_hocr_to_pages(xml)
    assert len(parsed) == 1
    assert len(parsed[0].blocks) == 2
    assert parsed[0].blocks[0].label == RegionLabel.TITLE
    assert parsed[0].blocks[0].bbox == BBox(x0=50, y0=40, x1=400, y1=80)
    assert parsed[0].blocks[0].spans[0].confidence == 0.98
    assert parsed[0].blocks[1].text == "Total revenue $1,250."
    summary = summarize_hocr(parsed)
    assert summary["words"] == 5
    assert summary["avg_confidence_pct"] >= 95.0


def test_gemma4_e2b_refines_hocr_and_blocks_numeric_hallucination() -> None:
    pages = [
        PageDocument(
            page_number=1,
            width=612,
            height=792,
            blocks=[
                LayoutBlock(
                    id="b1",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="Section One Overview",
                    bbox=BBox(x0=50, y0=60, x1=420, y1=90),
                ),
                LayoutBlock(
                    id="b2",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="Total amount collected was $1,250.00 on 2026-05-01.",
                    bbox=BBox(x0=50, y0=120, x1=520, y1=160),
                ),
            ],
        )
    ]

    class _MockGemmaE2B(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            reply = {
                "blocks": [
                    # Valid label improvement!
                    {"id": "b1", "label": "heading", "text": "Section One Overview"},
                    # Hallucinated currency amount ($9,999.00 instead of $1,250.00) -> MUST BE BLOCKED!
                    {"id": "b2", "label": "paragraph", "text": "Total amount collected was $9,999.00 on 2026-05-01."},
                ]
            }
            raw = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockGemmaE2B)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = Gemma4Client(config=PipelineConfig(gemma4_model="gemma4:e2b", gemma4_api_base=f"http://127.0.0.1:{port}/v1"))
        refined, info = refine_pages_with_gemma4_e2b(pages, client)
        assert info["pages_refined"] == 1
        assert info["changes_applied"] == 1  # heading label accepted
        assert info["changes_rejected_guardrail"] == 1  # $9,999 hallucination blocked!
        assert refined[0].blocks[0].label == RegionLabel.HEADING
        assert refined[0].blocks[0].bbox == BBox(x0=50, y0=60, x1=420, y1=90)
        assert "$1,250.00" in refined[0].blocks[1].text
    finally:
        srv.shutdown()
        srv.server_close()


def test_pdf_to_hocr_and_hocr_upload_endpoint() -> None:
    import pymupdf

    pdf = pymupdf.open()
    pg = pdf.new_page(width=612, height=792)
    pg.insert_text((50, 80), "Quarterly Summary", fontsize=18)
    pg.insert_text((50, 120), "Compliance reached 94.2% across all units.", fontsize=11)
    pdf_bytes = pdf.tobytes()
    pdf.close()

    pages, _, _ = extract_pages_from_pdf_bytes(pdf_bytes)
    hocr_xml = pages_to_hocr(pages)
    re_parsed = parse_hocr_to_pages(hocr_xml)
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(re_parsed)
    assert "94.2%" in doc.markdown

    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            html_body = resp.read().decode("utf-8")
            assert "Export hOCR" in html_body
            assert "Gemma 4 E2B" in html_body

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/upload",
            data=json.dumps({
                "files": [{
                    "name": "doc.hocr",
                    "mime_type": "application/xhtml+xml",
                    "data_b64": base64.b64encode(hocr_xml.encode("utf-8")).decode("ascii"),
                }]
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["hocr_summary"]["words"] > 0
            assert 'class="ocr_page"' in data["hocr"]
            assert "94.2%" in data["markdown"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_real_tesseract_hocr_on_rendered_image() -> None:
    import pytest
    import pymupdf

    from docreconstruct.hocr import get_tesseract_info, run_tesseract_hocr_on_image_bytes

    tinfo = get_tesseract_info()
    if not tinfo["available"]:
        pytest.skip("Tesseract not installed")

    pdf = pymupdf.open()
    pg = pdf.new_page(width=600, height=200)
    pg.insert_text((40, 90), "Tesseract hOCR Test 2026", fontsize=26)
    png_bytes = pg.get_pixmap(dpi=200).tobytes("png")
    pdf.close()

    hocr_xml, pages = run_tesseract_hocr_on_image_bytes(png_bytes, lang="eng", psm=6)
    assert "ocr_page" in hocr_xml
    assert "ocrx_word" in hocr_xml
    assert "x_wconf" in hocr_xml
    assert len(pages) == 1
    combined = " ".join(b.text for b in pages[0].blocks)
    assert "Tesseract" in combined
    assert "2026" in combined


def test_tesseract_indic_language_packs_configured() -> None:
    import pytest

    from docreconstruct.hocr import get_tesseract_info

    tinfo = get_tesseract_info()
    if not tinfo["available"]:
        pytest.skip("Tesseract not installed")
    for code in ("eng", "hin", "tam", "tel", "kan", "san"):
        assert code in tinfo["langs"], f"Missing Tesseract pack: {code}"


def test_unicode_indic_helpers_preserve_tamil_tokens() -> None:
    from docreconstruct.hocr import text_has_expected_script
    from docreconstruct.pdf_extractor import _block_has_uncaptured_words
    from docreconstruct.stage4_tables import _norm_header_cell
    from docreconstruct.stage5_grounding import verify_vlm_text_against_source

    sample = "தமிழ்நாடு அரசு அறிக்கை 2026"
    assert text_has_expected_script(sample, "tam+eng") is True
    assert text_has_expected_script("jkpopy; garbled ascii 2026", "tam+eng") is False
    assert text_has_expected_script("Plain English", "eng") is True

    # Tamil text overlapping a table must NOT be treated as empty/drop-safe
    assert _block_has_uncaptured_words("தமிழ்நாடு அரசு வருமானம் அறிக்கை", set()) is True

    # Tamil column headers must NOT collapse to empty string
    assert _norm_header_cell("வருமானம்") == "வருமானம்"

    # Stage 5 grounding catches fabricated Tamil tokens
    ok, _ = verify_vlm_text_against_source(sample, sample)
    assert ok is True
    bad, _ = verify_vlm_text_against_source(sample, "தமிழ்நாடு அரசு அறிக்கை 2026 போலி")
    assert bad is False
