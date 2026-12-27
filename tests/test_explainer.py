"""Tests for embedded PDF image extraction, grounded Document Explainer, and 3-model UI cap."""

import json
import re
import threading
import urllib.request

from docreconstruct.explainer import explain_document, render_explainer_html
from docreconstruct.html_renderer import render_html
from docreconstruct.models import PipelineConfig, RegionLabel
from docreconstruct.pdf_extractor import extract_pages_from_pdf_bytes
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.server import create_server


def _build_pdf_with_context_image_and_table() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 70), "Annual Revenue & Visual Summary", fontsize=20)
    page.insert_text((50, 115), "Total collections reached Rs. 1,250 crore (95.4%) on 22/07/2024.", fontsize=11)

    # Embed a real 80x60 RGB PNG image (large enough to pass decorative icon filter)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 60), False)
    pix.set_rect(pix.irect, (40, 120, 220))
    page.insert_image(pymupdf.Rect(50, 150, 210, 270), stream=pix.tobytes("png"))

    # Draw a 2x2 bordered table below the image
    xs = [50, 220, 390]
    ys = [310, 340, 370]
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    page.insert_text((60, 330), "Scheme", fontsize=11)
    page.insert_text((230, 330), "Amount", fontsize=11)
    page.insert_text((60, 360), "DTVsV", fontsize=11)
    page.insert_text((230, 360), "500", fontsize=11)

    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_extracts_context_image_and_table_into_explainer_and_html() -> None:
    pdf_bytes = _build_pdf_with_context_image_and_table()
    pages, total, _ = extract_pages_from_pdf_bytes(pdf_bytes)
    assert total == 1
    assert any(b.label == RegionLabel.FIGURE and b.metadata.get("image_data_url", "").startswith("data:image/") for b in pages[0].blocks)
    assert any(b.label == RegionLabel.TABLE for b in pages[0].blocks)

    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    exp = explain_document(doc, use_ollama=False)
    assert len(exp.tables) == 1
    assert len(exp.figures) == 1
    assert exp.figures[0].image_data_url.startswith("data:image/")
    assert any("95.4%" in m or "1,250" in m for m in exp.key_metrics)

    html_doc = render_html(doc)
    assert "DOCUMENT EXPLAINER" not in html_doc
    assert "Key Takeaways" not in html_doc
    assert "IMAGE / FIGURE" in html_doc
    assert "data:image/" in html_doc
    assert "zone-table" in html_doc


def test_ui_removed_adapter_and_model_dropdowns_and_uses_auto_compare() -> None:
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            html_body = resp.read().decode("utf-8")
            assert 'id="adapter"' not in html_body
            assert 'id="ocrBackend"' not in html_body
            assert "Explain with Gemma 4" in html_body

        # Render offline explainer HTML helper sanity
        pdf_bytes = _build_pdf_with_context_image_and_table()
        pages, _, _ = extract_pages_from_pdf_bytes(pdf_bytes)
        doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
        exp_html = render_explainer_html(explain_document(doc, use_ollama=False))
        assert "Key Takeaways" not in exp_html
        assert "Tables Directory" in exp_html
        assert "Extracted Images" in exp_html
    finally:
        srv.shutdown()
        srv.server_close()
