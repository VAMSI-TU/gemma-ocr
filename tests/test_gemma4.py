"""Tests for the single-model Gemma 4 client, status API, and Vision/translate/explain flows."""

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from docreconstruct.gemma4_client import Gemma4Client, get_gemma4_status
from docreconstruct.models import BBox, LayoutBlock, PipelineConfig, RegionLabel
from docreconstruct.server import create_server


def test_gemma4_client_cloud_and_vision_and_translate() -> None:
    captured: list[dict] = []

    class _MockGemma4(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append(body)
            user_content = body["messages"][-1]["content"]
            prompt = user_content[0]["text"] if isinstance(user_content, list) else user_content

            if "Extract EVERY visible region" in prompt:
                reply = json.dumps({
                    "blocks": [
                        {"page": 1, "label": "heading", "text": "Gemma 4 Heading", "bbox": [50, 60, 500, 95]},
                        {"page": 1, "label": "paragraph", "text": "Extracted by Gemma 4.", "bbox": [50, 120, 500, 170]},
                    ]
                })
            elif "Translate each string" in prompt:
                reply = json.dumps({"items": ["नमस्ते $100"]}, ensure_ascii=False)
            elif "Decide whether Page N tail" in prompt:
                reply = json.dumps({"action": "merge_paragraph", "confidence": 0.94, "reason": "continuation"})
            else:
                reply = "Plain Gemma 4 explanation."

            raw = json.dumps({"choices": [{"message": {"content": reply}}]}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockGemma4)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg = PipelineConfig(gemma4_model="gemma4:cloud", gemma4_api_base=f"http://127.0.0.1:{port}/v1")
        client = Gemma4Client(config=cfg)

        # Vision OCR — and :cloud omits response_format per Ollama cloud docs!
        blocks = client.extract_page_from_bytes(b"\x89PNG", "image/png", 1, "scan.png")
        assert len(blocks) == 2
        assert blocks[1]["text"] == "Extracted by Gemma 4."
        assert "response_format" not in captured[-1]

        # Multilingual translation
        tr = client.translate_texts(["Hello $100"], "en", "hi")
        assert tr == ["नमस्ते $100"]

        # Boundary adjudication
        b1 = LayoutBlock(id="a", page=1, label=RegionLabel.PARAGRAPH, text="Ends with", bbox=BBox(x0=0, y0=0, x1=10, y1=10))
        b2 = LayoutBlock(id="b", page=2, label=RegionLabel.PARAGRAPH, text="more text.", bbox=BBox(x0=0, y0=0, x1=10, y1=10))
        dec = client.adjudicate_boundary(1, [b1], 2, [b2])
        assert dec.action == "merge_paragraph"
        assert dec.confidence == 0.94

        # Plain explanation chat
        txt = client.chat([{"role": "user", "content": "Explain"}])
        assert txt == "Plain Gemma 4 explanation."
    finally:
        srv.shutdown()
        srv.server_close()


def test_gemma4_status_and_clean_ui() -> None:
    st = get_gemma4_status()
    assert st["model"] == "gemma4:e2b"
    assert "detail" in st

    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status") as resp:
            assert resp.status == 200
            info = json.loads(resp.read().decode("utf-8"))
            assert "gemma4" in info["model"].lower()

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            html_body = resp.read().decode("utf-8")
            assert "Gemma 4" in html_body
            assert 'id="adapter"' not in html_body
            assert 'id="ocrBackend"' not in html_body
            assert "Explain with Gemma 4" in html_body
            assert "Qwen" not in html_body
            assert "Chandra" not in html_body
            assert "IndicOCR" not in html_body
    finally:
        srv.shutdown()
        srv.server_close()
