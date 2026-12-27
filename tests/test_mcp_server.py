"""Tests for the docreconstruct Gemma 4 MCP server tools."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from docreconstruct.mcp_server import (
    create_mcp_server,
    tool_gemma4_chat,
    tool_list_supported_languages,
    tool_model_status,
    tool_parse_document,
    tool_translate_text_or_code,
)


def test_mcp_status_and_languages() -> None:
    st = tool_model_status()
    assert "gemma4" in st["model"].lower()
    langs = tool_list_supported_languages()
    assert {"en", "hi", "ta", "sa", "te", "kn", "braille_en", "braille_bharati", "unicode", "morse"} <= set(langs.keys())


def test_mcp_translate_braille_and_unicode_offline() -> None:
    br = tool_translate_text_or_code("Hello 2026", target_lang="braille_en", source_lang="en")
    assert br["engine"] == "deterministic"
    assert any(0x2800 <= ord(c) <= 0x28FF for c in br["text"])
    assert tool_translate_text_or_code("Hi", target_lang="unicode", source_lang="en")["text"] == "U+0048 U+0069"


def test_mcp_parse_document_html_export(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_multipage.json"
    out_html = tmp_path / "gemma4_report.html"
    res = tool_parse_document(str(sample), output_format="html", output_path=str(out_html))
    assert res["saved_to"] is not None
    assert out_html.is_file()
    html_txt = out_html.read_text(encoding="utf-8")
    assert "DOCUMENT EXPLAINER" not in html_txt
    assert "Key Takeaways" not in html_txt
    assert "STRIPPED HEADERS" in html_txt
    assert "copyTableAs" in html_txt


def test_mcp_gemma4_chat_and_server_registration() -> None:
    class _MockOllama(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            raw = json.dumps({"choices": [{"message": {"content": "Hello from Gemma 4!"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllama)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        out = tool_gemma4_chat("Say hello", model="gemma4:e2b", api_base=f"http://127.0.0.1:{port}/v1")
        assert out["reply"] == "Hello from Gemma 4!"
        assert create_mcp_server() is not None
    finally:
        srv.shutdown()
        srv.server_close()
