"""Tests for color-coded HTML renderer, side-by-side translation, and web server API."""

import json
import threading
import urllib.request
from pathlib import Path

from docreconstruct.cli import main as cli_main
from docreconstruct.html_renderer import render_html
from docreconstruct.models import PipelineConfig
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.server import create_server
from docreconstruct.translator import translate_document


def test_html_renderer_has_distinct_color_zones_and_translation() -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_multipage.json"
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run_from_source(sample)
    tr = translate_document(doc, target_lang="braille_en", source_lang="en")
    out = render_html(doc, translation=tr, title="Demo Report")

    assert "zone-header" in out
    assert "zone-context" in out
    assert "zone-table" in out
    assert "zone-footer" in out
    assert "zone-footnote" in out
    assert "zone-warning" in out
    assert "marker-illegible" in out
    assert "split-grid" in out
    assert "empty-cell" in out
    assert "Braille (English Grade-1)" in out


def test_cli_html_export(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_multipage.json"
    out_html = tmp_path / "report.html"
    rc = cli_main([
        "parse", str(sample),
        "-o", str(out_html),
        "--format", "html",
        "--vlm-mode", "off",
        "--target-lang", "unicode",
    ])
    assert rc == 0
    content = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "STRIPPED HEADERS" in content
    assert "STRIPPED FOOTERS" in content
    assert "U+" in content


def test_web_server_endpoints() -> None:
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "docreconstruct Studio" in html_body
            assert "Blind Language (Braille)" in html_body

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/translate",
            data=json.dumps({"text": "Hello", "source_lang": "en", "target_lang": "braille_en"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["engine"] == "deterministic"
            assert any(0x2800 <= ord(c) <= 0x28FF for c in data["text"])
    finally:
        srv.shutdown()
        srv.server_close()
