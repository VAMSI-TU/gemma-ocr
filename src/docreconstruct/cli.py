"""Command-line interface for docreconstruct (Gemma 4 edition)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docreconstruct.gemma4_client import Gemma4Client, maybe_create_gemma4_client
from docreconstruct.hocr import (
    load_hocr_file,
    pages_to_hocr,
    refine_pages_with_gemma4_e2b,
    run_tesseract_hocr_on_image_bytes,
    run_tesseract_hocr_on_pdf_bytes,
)
from docreconstruct.html_renderer import render_html
from docreconstruct.models import PipelineConfig
from docreconstruct.pdf_extractor import extract_pages_from_pdf, parse_page_range
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.server import _extracted_dicts_to_pages, serve
from docreconstruct.translator import LANGUAGES, translate_document, translate_text

_LANG_CHOICES = ["auto", *LANGUAGES.keys()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="docreconstruct",
        description="Single-model Gemma 4 document parser, explainer, beautified tables & translator.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    parse_cmd = sub.add_parser("parse", help="Reconstruct a PDF or OCR JSON file into Markdown, HTML, or JSON.")
    parse_cmd.add_argument("input", type=Path, help="Input PDF or OCR/layout JSON file.")
    parse_cmd.add_argument("-o", "--output", type=Path, default=None, help="Output file path (stdout if omitted).")
    parse_cmd.add_argument("--format", choices=["md", "html", "json", "hocr"], default="md", help="Output format.")
    parse_cmd.add_argument("--adapter", choices=["auto", "generic", "paddle", "surya", "docling", "cloud_ocr"], default="auto")
    parse_cmd.add_argument("--vlm-mode", choices=["always", "hybrid", "off"], default="hybrid")
    parse_cmd.add_argument("--model", default="gemma4:e2b", help="Gemma 4 model tag (default: gemma4:e2b).")
    parse_cmd.add_argument("--api-base", default="http://localhost:11434/v1", help="Ollama OpenAI-compatible API base.")
    parse_cmd.add_argument("--pages", default=None, help="Optional PDF page range (e.g. '1-20' or '1-5,10').")
    parse_cmd.add_argument("--tesseract-hocr", action="store_true", help="Force real Tesseract 5.5 hOCR extraction on PDF/image input.")
    parse_cmd.add_argument("--tess-lang", default="eng", help="Tesseract language code (e.g. eng, hin, tam, tel, kan, san).")
    parse_cmd.add_argument("--batch-size", type=int, default=10)
    parse_cmd.add_argument("--no-page-comments", action="store_true")
    parse_cmd.add_argument("--illegible-conf", type=float, default=0.35)
    parse_cmd.add_argument("--uncertain-conf", type=float, default=0.65)
    parse_cmd.add_argument("--source-lang", choices=_LANG_CHOICES, default="auto")
    parse_cmd.add_argument("--target-lang", choices=list(LANGUAGES.keys()), default=None)

    tr_cmd = sub.add_parser("translate", help="Translate text via Gemma 4 or offline Braille / unique codes.")
    tr_cmd.add_argument("text")
    tr_cmd.add_argument("--from", dest="source_lang", choices=_LANG_CHOICES, default="auto")
    tr_cmd.add_argument("--to", dest="target_lang", choices=list(LANGUAGES.keys()), required=True)
    tr_cmd.add_argument("--model", default="gemma4:e2b")

    srv_cmd = sub.add_parser("serve", help="Launch the modern docreconstruct Studio web UI (Gemma 4).")
    srv_cmd.add_argument("--host", default="127.0.0.1")
    srv_cmd.add_argument("--port", type=int, default=8765)

    sub.add_parser("mcp", help="Run the docreconstruct Gemma 4 MCP stdio server.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "parse":
        if not args.input.is_file():
            print(f"Error: input file not found: {args.input}", file=sys.stderr)
            return 2

        config = PipelineConfig(
            vlm_mode=args.vlm_mode,
            gemma4_model=args.model,
            gemma4_api_base=args.api_base,
            batch_size=args.batch_size,
            output_page_comments=not args.no_page_comments,
            illegible_confidence=args.illegible_conf,
            uncertain_confidence=args.uncertain_conf,
        )
        pipeline = ReconstructionPipeline(config=config)
        raw_pages = []
        if args.input.suffix.lower() in (".hocr", ".xhtml"):
            raw_pages = load_hocr_file(args.input)
            if pipeline.vlm is not None:
                raw_pages, _ = refine_pages_with_gemma4_e2b(raw_pages, pipeline.vlm)
            doc = pipeline.run(raw_pages)
        elif args.input.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
            _, raw_pages = run_tesseract_hocr_on_image_bytes(args.input.read_bytes(), lang=args.tess_lang)
            if pipeline.vlm is not None:
                raw_pages, _ = refine_pages_with_gemma4_e2b(raw_pages, pipeline.vlm)
            doc = pipeline.run(raw_pages)
        elif args.input.suffix.lower() == ".pdf":
            if args.tesseract_hocr:
                import pymupdf

                pdf_bytes = args.input.read_bytes()
                tmp = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                indices = parse_page_range(args.pages, tmp.page_count)
                tmp.close()
                _, pdf_pages = run_tesseract_hocr_on_pdf_bytes(pdf_bytes, indices, lang=args.tess_lang)
            else:
                pdf_pages, _, scanned_pages = extract_pages_from_pdf(args.input, page_range=args.pages)
            if not any(bool(p.blocks) for p in pdf_pages) and args.vlm_mode != "off":
                import pymupdf

                pdf_bytes = args.input.read_bytes()
                tmp = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                indices = parse_page_range(args.pages, tmp.page_count)
                g4 = Gemma4Client(config=config)
                pdf_pages = []
                for idx in indices:
                    pix = tmp.load_page(idx).get_pixmap(dpi=150)
                    extracted = g4.extract_page_from_bytes(
                        data=pix.tobytes("png"),
                        mime_type="image/png",
                        page_number=idx + 1,
                        filename=f"{args.input.name}#p{idx + 1}",
                    )
                    pdf_pages.extend(_extracted_dicts_to_pages(extracted, fallback_page=idx + 1))
                tmp.close()
            raw_pages = pdf_pages
            if pipeline.vlm is not None:
                raw_pages, _ = refine_pages_with_gemma4_e2b(raw_pages, pipeline.vlm)
            doc = pipeline.run(raw_pages)
        else:
            doc = pipeline.run_from_source(args.input, adapter=args.adapter)

        translation = None
        if args.target_lang:
            translation = translate_document(
                doc,
                target_lang=args.target_lang,
                source_lang=args.source_lang,
                vlm_client=pipeline.vlm,
            )

        if args.format == "hocr":
            from docreconstruct.models import PageDocument

            content = pages_to_hocr(raw_pages or [PageDocument(page_number=1, blocks=doc.blocks)], title=args.input.stem)
        elif args.format == "html":
            content = render_html(doc, translation=translation, title=args.input.stem)
        elif args.format == "json":
            if translation is not None:
                payload = doc.model_dump()
                payload["translation"] = translation.model_dump()
                content = json.dumps(payload, indent=2, ensure_ascii=False)
            else:
                content = doc.model_dump_json(indent=2)
        else:
            content = doc.markdown

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content, encoding="utf-8")
        else:
            sys.stdout.buffer.write(content.encode("utf-8"))
        return 0

    if args.command == "translate":
        cfg = PipelineConfig(vlm_mode="hybrid", gemma4_model=args.model)
        client = maybe_create_gemma4_client(cfg)
        res = translate_text(
            args.text,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            vlm_client=client,
        )
        sys.stdout.buffer.write((res.text + "\n").encode("utf-8"))
        if res.notice:
            print(f"Note: {res.notice}", file=sys.stderr)
        return 0

    if args.command == "serve":
        serve(host=args.host, port=args.port)
        return 0

    if args.command == "mcp":
        from docreconstruct.mcp_server import run_mcp_stdio

        run_mcp_stdio()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
