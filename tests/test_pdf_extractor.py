"""Tests for local PyMuPDF extraction on dropped native PDFs (zero API key)."""

import base64
import json
import threading
import urllib.request

from docreconstruct.models import PipelineConfig
from docreconstruct.pdf_extractor import (
    _block_has_uncaptured_words,
    clean_extracted_table_rows,
    extract_pages_from_pdf_bytes,
    parse_page_range,
)
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.server import create_server


def _build_sample_pdf_bytes() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    # Page 1: header, cross-page incomplete paragraph, footer, page number
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((50, 35), "CAG Audit Report 2026", fontsize=10)
    p1.insert_text((50, 110), "Chapter 1 Overview", fontsize=18)
    p1.insert_text((50, 160), "The assessment examined taxpayer compliance across", fontsize=11)
    p1.insert_text((50, 755), "Government Audit Confidential", fontsize=9)
    p1.insert_text((510, 755), "Page 1 of 2", fontsize=9)

    # Page 2: header, continuation, real bordered table, footer, page number
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((50, 35), "CAG Audit Report 2026", fontsize=10)
    p2.insert_text((50, 110), "all regional offices during the fiscal year.", fontsize=11)
    # Draw simple 2x2 bordered table
    x_cols = [50, 220, 390]
    y_rows = [180, 210, 240]
    for y in y_rows:
        p2.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        p2.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    p2.insert_text((60, 200), "Zone", fontsize=11)
    p2.insert_text((230, 200), "Cases", fontsize=11)
    p2.insert_text((60, 230), "North", fontsize=11)
    p2.insert_text((230, 230), "142", fontsize=11)
    p2.insert_text((50, 755), "Government Audit Confidential", fontsize=9)
    p2.insert_text((510, 755), "Page 2 of 2", fontsize=9)

    data = doc.tobytes()
    doc.close()
    return data


def test_parse_page_range() -> None:
    assert parse_page_range(None, 10) == list(range(10))
    assert parse_page_range("1-3,5", 10) == [0, 1, 2, 4]
    assert parse_page_range("148-999", 150) == [147, 148, 149]


def test_local_pdf_extraction_and_reconstruction() -> None:
    pdf_bytes = _build_sample_pdf_bytes()
    pages, total, scanned = extract_pages_from_pdf_bytes(pdf_bytes)
    assert total == 2
    assert len(pages) == 2
    assert scanned == []

    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.stripped_noise_blocks >= 4
    assert doc.stats.cross_page_paragraph_merges == 1
    assert "taxpayer compliance across all regional offices" in doc.markdown
    assert "Zone" in doc.markdown
    assert "142" in doc.markdown


def test_upload_endpoint_parses_pdf_without_api_key() -> None:
    pdf_bytes = _build_sample_pdf_bytes()
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/upload",
            data=json.dumps({
                "files": [{
                    "name": "audit_sample.pdf",
                    "mime_type": "application/pdf",
                    "data_b64": base64.b64encode(pdf_bytes).decode("ascii"),
                }],
                "vlm_mode": "off",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["stats"]["total_pages"] == 2
            assert "Extracted" in data["notice"]
            assert "STRIPPED HEADERS" in data["html_fragment"]
            assert "zone-table" in data["html_fragment"]
            assert "STRIPPED FOOTERS" in data["html_fragment"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_clean_table_fixes_phantom_columns_caption_and_split_rows() -> None:
    # Exact structural replica of the user's 10-column fragmented Table 1.3 screenshot!
    raw_rows = [
        ["", "Table 1.3: DTVsV Scheme, 2020 vis-a-vis DTVsV Scheme, 2024", "", "", "", "", "", "", "", ""],
        ["", "Sl.", "", "Categories", "DTVsV Scheme, 2020", "", "", "DTVsV Scheme, 2024", "DTVsV Scheme, 2024", ""],
        ["", "No.", "", "", "", "", "", "", "", ""],
        ["1.", "", "", "Specified Date on which the appeal is pending", "31/01/2020", "", "", "22/07/2024", "", ""],
        ["2.", "", "", "Eligibility", "In additoi n to all other provisions, if the assessee...", "", "", "", "In additoi n to all other provisions, if", ""],
        ["", "", "", "", "", "", "", "", "the assessee", ""],
    ]
    caption, cleaned = clean_extracted_table_rows(raw_rows)

    # Caption pulled OUT of thead so the real header row becomes row 0!
    assert caption is not None
    assert caption.startswith("Table 1.3:")
    # Collapsed cleanly from 10 phantom columns down to the 4 real columns!
    assert len(cleaned[0]) == 4
    assert cleaned[0][0] == "Sl. No."
    assert cleaned[0][1] == "Categories"
    assert cleaned[0][2] == "DTVsV Scheme, 2020"
    assert cleaned[0][3] == "DTVsV Scheme, 2024"
    # Continuation row folded cleanly onto row 2!
    assert cleaned[1] == ["1.", "Specified Date on which the appeal is pending", "31/01/2020", "22/07/2024"]
    assert cleaned[2][0] == "2."
    assert cleaned[2][3] == "In additoi n to all other provisions, if the assessee"


def test_uncaptured_words_guard_prevents_silent_data_loss() -> None:
    captured = {"zone", "cases", "north", "142"}
    # Already in table -> safe to deduplicate
    assert _block_has_uncaptured_words("North 142 cases", captured) is False
    # Missing words from clipped table -> MUST NOT be dropped!
    assert _block_has_uncaptured_words("South region recovered 88 crore penalty", captured) is True


def test_vector_line_and_dot_charts_render_as_images_not_axis_ticks() -> None:
    import pymupdf

    from docreconstruct.models import RegionLabel

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Narrative paragraph above
    page.insert_text(
        (50, 75),
        "4.10. Uneven monsoon-induced supply disruptions caused price pressures across vegetables.",
        fontsize=10,
    )

    # Chart IV.7: vector line chart with outer border, diagonal line plot, and x/y ticks
    page.draw_rect(pymupdf.Rect(50, 120, 520, 310), color=(0.6, 0.2, 0.2), width=1.2)
    page.insert_text((70, 138), "Chart IV.7: Headline and food inflation", fontsize=10)
    # Axes
    page.draw_line((100, 160), (100, 270))
    page.draw_line((100, 270), (480, 270))
    # Diagonal line graph series
    pts = [(110, 250), (170, 220), (230, 235), (290, 195), (350, 210), (410, 175), (465, 190)]
    for i in range(len(pts) - 1):
        page.draw_line(pts[i], pts[i + 1], color=(0.8, 0.1, 0.1), width=1.5)
    # Axis tick labels (MUST be absorbed into chart image, NOT dumped as paragraphs!)
    for y_lbl, y_pos in (("8", 170), ("6", 200), ("4", 230), ("2", 260)):
        page.insert_text((82, y_pos), y_lbl, fontsize=8)
    for x_lbl, x_pos in (("Apr-24", 110), ("Jun-24", 230), ("Aug-24", 350), ("Dec-24", 450)):
        page.insert_text((x_pos, 285), x_lbl, fontsize=8)
    page.insert_text((65, 302), "Source: CSO, MoSPI", fontsize=7)

    # Chart IV.10: vector scatter/dot plot with green dots + purple trend line + ticks
    page.draw_rect(pymupdf.Rect(50, 360, 520, 590), color=(0.6, 0.2, 0.2), width=1.2)
    page.insert_text((70, 378), "Chart IV.10: Extreme weather events driving inflation", fontsize=10)
    page.draw_line((100, 405), (100, 545))
    page.draw_line((100, 545), (480, 545))
    # 20 vector scatter dots (circles)
    for i in range(20):
        cx = 120 + (i * 17) % 330
        cy = 420 + (i * 23) % 110
        page.draw_circle((cx, cy), 3.0, color=(0.1, 0.6, 0.2), fill=(0.1, 0.6, 0.2))
    # Trend line
    page.draw_line((115, 525), (465, 435), color=(0.5, 0.1, 0.6), width=1.5)
    for y_lbl, y_pos in (("70", 415), ("60", 440), ("50", 465), ("40", 490), ("Rs/Kg", 515), ("30", 535)):
        page.insert_text((72, y_pos), y_lbl, fontsize=8)

    # Narrative paragraph below
    page.insert_text(
        (50, 640),
        "4.15. Furthermore, the fall in onion and tomato production pushed volatility higher.",
        fontsize=10,
    )

    pdf_bytes = doc.tobytes()
    doc.close()

    pages, _, _ = extract_pages_from_pdf_bytes(pdf_bytes)
    blocks = pages[0].blocks
    fig_blocks = [b for b in blocks if b.label == RegionLabel.FIGURE]
    text_joined = "\n".join(b.text for b in blocks if b.label != RegionLabel.FIGURE)

    # Both vector charts rendered as crisp PNG images!
    assert len(fig_blocks) == 2
    assert all(b.metadata.get("image_data_url", "").startswith("data:image/png;base64,") for b in fig_blocks)
    assert all(b.metadata.get("is_vector_chart") is True for b in fig_blocks)
    assert any("Chart IV.7" in b.text for b in fig_blocks)
    assert any("Chart IV.10" in b.text for b in fig_blocks)

    # Axis ticks suppressed from loose paragraph text!
    assert "Apr-24" not in text_joined
    assert "Rs/Kg" not in text_joined
    # Narrative prose before & after preserved 100%!
    assert "4.10. Uneven monsoon-induced" in text_joined
    assert "4.15. Furthermore, the fall" in text_joined
