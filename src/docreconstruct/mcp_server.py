"""Model Context Protocol (MCP) server for docreconstruct (Gemma 4 edition).

Exposes the 5-stage document parser, grounded Document Explainer, beautified HTML
exporter, multilingual / Braille / unique-code translator, and **Gemma 4** chat/vision
over standard MCP stdio transport.
"""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import Any

from docreconstruct.explainer import explain_document
from docreconstruct.gemma4_client import Gemma4Client, get_gemma4_status, maybe_create_gemma4_client
from docreconstruct.hocr import load_hocr_file, pages_to_hocr, refine_pages_with_gemma4_e2b, summarize_hocr
from docreconstruct.html_renderer import render_html
from docreconstruct.models import PipelineConfig
from docreconstruct.pdf_extractor import extract_pages_from_pdf
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.translator import LANGUAGES, translate_document, translate_text


def tool_model_status() -> dict[str, Any]:
    """Return live readiness of the single Gemma 4 model."""
    return get_gemma4_status()


def tool_list_supported_languages() -> dict[str, dict[str, Any]]:
    """Return all supported natural languages, Braille modes, and unique codes."""
    return {
        k: {
            "code": v.code,
            "name": v.name,
            "native_name": v.native_name,
            "category": v.category,
            "offline_deterministic": v.deterministic,
        }
        for k, v in LANGUAGES.items()
    }


def tool_translate_text_or_code(
    text: str,
    target_lang: str,
    source_lang: str = "auto",
    model: str | None = None,
) -> dict[str, Any]:
    """Translate text using Gemma 4 (for en/hi/ta/sa/te/kn) or offline Braille/unique codes."""
    cfg = PipelineConfig(vlm_mode="hybrid")
    if model:
        cfg.gemma4_model = model
    client = maybe_create_gemma4_client(cfg)
    res = translate_text(
        text=text,
        target_lang=target_lang,
        source_lang=source_lang,
        vlm_client=client,
    )
    return res.model_dump()


def tool_parse_document(
    file_path: str,
    page_range: str | None = None,
    output_format: str = "md",
    output_path: str | None = None,
    target_lang: str | None = None,
    explain: bool = False,
) -> dict[str, Any]:
    """Parse a PDF or OCR JSON file into unified context, embedded images, tables, and optional explanation."""
    path = Path(file_path)
    if not path.is_file():
        return {"error": f"File not found: {file_path}"}

    cfg = PipelineConfig(vlm_mode="hybrid")
    pipe = ReconstructionPipeline(config=cfg)

    if path.suffix.lower() in (".hocr", ".xhtml"):
        pages = load_hocr_file(path)
        hocr_summary = summarize_hocr(pages)
        if pipe.vlm is not None:
            pages, refine_info = refine_pages_with_gemma4_e2b(pages, pipe.vlm)
            hocr_summary["gemma4_e2b_refinement"] = refine_info
        doc = pipe.run(pages)
        extra_meta = {"hocr": hocr_summary}
    elif path.suffix.lower() == ".pdf":
        pages, total_pages, scanned_pages = extract_pages_from_pdf(path, page_range=page_range)
        hocr_summary = summarize_hocr(pages)
        if pipe.vlm is not None:
            pages, refine_info = refine_pages_with_gemma4_e2b(pages, pipe.vlm)
            hocr_summary["gemma4_e2b_refinement"] = refine_info
        doc = pipe.run(pages)
        extra_meta = {
            "total_pdf_pages": total_pages,
            "scanned_pages_without_text": scanned_pages,
            "hocr": hocr_summary,
        }
    else:
        doc = pipe.run_from_source(path, adapter="auto")
        extra_meta = {"hocr": summarize_hocr([])}

    tr = None
    if target_lang:
        tr = translate_document(doc, target_lang=target_lang, vlm_client=pipe.vlm)

    exp = explain_document(doc, use_ollama=explain, ollama_model=cfg.gemma4_model)

    if output_format == "hocr":
        rendered = pages_to_hocr(
            [PageDocument(page_number=1, blocks=doc.blocks)] if not path.suffix.lower() in (".pdf", ".hocr", ".xhtml") else pages,
            title=path.stem,
        )
    elif output_format == "html":
        rendered = render_html(doc, translation=tr, title=path.stem)
    elif output_format == "json":
        payload = doc.model_dump()
        if tr is not None:
            payload["translation"] = tr.model_dump()
        payload["explanation"] = exp.model_dump()
        rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    else:
        rendered = doc.markdown

    saved_to: str | None = None
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
        saved_to = str(out_p.resolve())

    return {
        "file": str(path.resolve()),
        "format": output_format,
        "saved_to": saved_to,
        "stats": doc.stats.model_dump(),
        "explanation": exp.model_dump(),
        "warnings_count": len(doc.warnings),
        "content": rendered if saved_to is None else f"Saved {len(rendered)} chars to {saved_to}",
        **extra_meta,
    }


def tool_gemma4_chat(
    prompt: str,
    model: str | None = None,
    api_base: str | None = None,
    system_prompt: str | None = None,
    image_path: str | None = None,
) -> dict[str, Any]:
    """Send a prompt (and optional image) to Gemma 4 (Ollama :cloud, hosted API, or local)."""
    client = Gemma4Client(model=model, api_base=api_base)
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if image_path:
        p = Path(image_path)
        if not p.is_file():
            return {"error": f"Image not found: {image_path}"}
        mime = mimetypes.guess_type(str(p))[0] or "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        )
    else:
        messages.append({"role": "user", "content": prompt})

    reply = client.chat(messages, json_mode=False)
    return {"model": client.model, "api_base": client.api_base, "reply": reply}


def create_mcp_server() -> Any:
    """Build and return the MCP server instance (supports both mcp 2.x MCPServer and 1.x FastMCP)."""
    try:
        try:
            from mcp.server.mcpserver import MCPServer as _ServerCls
        except ImportError:
            from mcp.server.fastmcp import FastMCP as _ServerCls  # type: ignore[assignment]
    except ImportError as exc:
        raise RuntimeError(
            "MCP SDK is not installed. Install with: uv sync --extra mcp"
        ) from exc

    mcp = _ServerCls(
        name="docreconstruct-gemma4",
        instructions=(
            "Single-model Gemma 4 document parser, explainer, beautified tables, "
            "embedded image extractor, and multilingual/Braille/code translator."
        ),
    )

    @mcp.tool()
    def model_status() -> dict[str, Any]:
        """Return live readiness of the Gemma 4 model."""
        return tool_model_status()

    @mcp.tool()
    def list_supported_languages() -> dict[str, dict[str, Any]]:
        """List all supported languages (en, hi, ta, sa, te, kn), Braille modes, and unique codes."""
        return tool_list_supported_languages()

    @mcp.tool()
    def translate_text_or_code(
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Translate text via Gemma 4 or offline Braille / unique codes."""
        return tool_translate_text_or_code(text, target_lang, source_lang=source_lang, model=model)

    @mcp.tool()
    def parse_document(
        file_path: str,
        page_range: str | None = None,
        output_format: str = "md",
        output_path: str | None = None,
        target_lang: str | None = None,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Parse a PDF or OCR JSON file into context, images, beautified tables, and optional explanation."""
        return tool_parse_document(
            file_path=file_path,
            page_range=page_range,
            output_format=output_format,
            output_path=output_path,
            target_lang=target_lang,
            explain=explain,
        )

    @mcp.tool()
    def gemma4_chat(
        prompt: str,
        model: str | None = None,
        api_base: str | None = None,
        system_prompt: str | None = None,
        image_path: str | None = None,
    ) -> dict[str, Any]:
        """Send a prompt (and optional image) to Gemma 4."""
        return tool_gemma4_chat(
            prompt=prompt,
            model=model,
            api_base=api_base,
            system_prompt=system_prompt,
            image_path=image_path,
        )

    return mcp


def run_mcp_stdio() -> None:
    create_mcp_server().run(transport="stdio")


if __name__ == "__main__":
    run_mcp_stdio()
