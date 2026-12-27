"""Tests for drag-and-drop image & file uploads (/api/upload)."""

import base64
import json
import threading
import urllib.request
from pathlib import Path

from docreconstruct.server import create_server


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_dropzone_rendered_and_uploads_json_md_and_image() -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_multipage.json"
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Verify UI includes drag-and-drop dropzone accepting images & files
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert 'id="dropzone"' in html_body
            assert "Drop PDF, images, or files here" in html_body
            assert "image/*" in html_body
            assert ".pdf" in html_body
            assert ".json" in html_body
            assert 'id="parallelLayout"' in html_body
            assert 'id="sourcePane"' in html_body
            assert "Parallel (Source | OCR)" in html_body
            assert "pdf-frame" in html_body

        # 2. Upload OCR JSON file
        status, data = _post_json(
            f"http://127.0.0.1:{port}/api/upload",
            {
                "files": [
                    {
                        "name": "sample_multipage.json",
                        "mime_type": "application/json",
                        "data_b64": base64.b64encode(sample.read_bytes()).decode("ascii"),
                    }
                ],
                "vlm_mode": "off",
            },
        )
        assert status == 200
        assert data["stats"]["total_pages"] == 3
        assert "STRIPPED HEADERS" in data["html_fragment"]
        assert "STRIPPED FOOTERS" in data["html_fragment"]

        # 3. Upload Markdown/text file with table + Braille translation
        md_bytes = (
            "# Sample Title\n\n"
            "Some body text.\n\n"
            "| Name | Score |\n| --- | --- |\n| Alice | 98% |\n"
        ).encode("utf-8")
        status, data_md = _post_json(
            f"http://127.0.0.1:{port}/api/upload",
            {
                "files": [
                    {
                        "name": "notes.md",
                        "mime_type": "text/markdown",
                        "data_b64": base64.b64encode(md_bytes).decode("ascii"),
                    }
                ],
                "vlm_mode": "off",
                "target_lang": "braille_en",
            },
        )
        assert status == 200
        assert "zone-table" in data_md["html_fragment"]
        assert data_md["translated_html"] is not None

        # 4. Upload PNG image in offline mode -> clean guidance notice, no crash
        png_1x1 = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        status, data_img = _post_json(
            f"http://127.0.0.1:{port}/api/upload",
            {
                "files": [
                    {
                        "name": "page1.png",
                        "mime_type": "image/png",
                        "data_b64": base64.b64encode(png_1x1).decode("ascii"),
                    }
                ],
                "vlm_mode": "off",
            },
        )
        assert status == 200
        assert "tesseract" in data_img["notice"].lower() or "gemma 4" in data_img["notice"].lower()
    finally:
        srv.shutdown()
        srv.server_close()
