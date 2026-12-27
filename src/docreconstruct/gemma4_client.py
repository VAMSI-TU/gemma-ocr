"""Single-model Gemma 4 client (via Ollama :cloud, hosted API, or local).

Replaces all previous multi-model adapters (Gemini, Qwen-VL, Chandra 2, IndicOCR)
with one clean, unified **Gemma 4** backend supporting:
- Vision OCR on dropped images and scanned PDF pages
- Cross-page boundary & de-hyphenation adjudication
- Table reconstruction
- Grounded Document Explanation (context + images + tables)
- Multilingual translation (en, hi, ta, sa, te, kn)

Defaults:
- ``GEMMA4_MODEL``: ``gemma4:e2b`` (local default; or ``gemma4:cloud`` / ``gemma4:31b`` on ``ollama.com``)
- ``GEMMA4_API_BASE``: ``http://localhost:11434/v1`` (local Ollama server after ``ollama signin``)
  or ``https://ollama.com/v1`` with ``OLLAMA_API_KEY``
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from docreconstruct.models import LayoutBlock, PipelineConfig, RegionLabel

SYSTEM_INSTRUCTION = """You are a high-precision Layout-Aware Document Parsing & Reconstruction Agent powered by Gemma 4.
Follow these strict rules:
1. Classify every region as one of: title, heading, paragraph, list_item, table, figure, caption, footnote, sidebar, header, footer, page_number.
2. NEVER merge header, footer, page_number, footnote, caption, or sidebar text into body paragraphs.
3. Merge a paragraph across a page boundary ONLY if the last block of Page N is paragraph/list_item lacking terminal punctuation (., !, ?, :) or ending with an explicit continuation cue, AND the first block of Page N+1 directly continues the thought.
4. De-hyphenate line/page-break hyphens (algo- + rithm -> algorithm) ONLY for standard non-hyphenated words. Preserve intentional compound hyphens (end-to-end, self-attention).
5. Output VERBATIM text from the source. DO NOT paraphrase, summarize, autocorrect intentional typos, or invent/autofill blurry or empty cells. Use [ILLEGIBLE] if unreadable."""


class BlockClassificationResult(BaseModel):
    block_id: str
    label: RegionLabel
    heading_level: int | None = None
    confidence: float = 1.0


class BoundaryDecision(BaseModel):
    """Structured Gemma 4 decision for a compact Page N / Page N+1 seam."""

    action: Literal["merge_paragraph", "merge_table", "keep_separate"]
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    drop_duplicate_header: bool = False
    dehyphenate: bool | None = None
    reason: str = ""


class ReconstructedTableProposal(BaseModel):
    rows: list[list[str]] = Field(default_factory=list)
    header_rows: int = 1
    notes: str = ""


class VLMUsage(BaseModel):
    input_chars: int = 0
    output_chars: int = 0


class VLMAdjudicator(Protocol):
    """Minimal protocol implemented by Gemma4Client (and mock test doubles)."""

    last_usage: VLMUsage

    def classify_page_blocks(
        self,
        page_number: int,
        blocks: list[LayoutBlock],
        image_path: str | None = None,
    ) -> list[BlockClassificationResult]: ...

    def adjudicate_boundary(
        self,
        page_n: int,
        tail_blocks: list[LayoutBlock],
        page_next: int,
        head_blocks: list[LayoutBlock],
        tail_image_path: str | None = None,
        head_image_path: str | None = None,
    ) -> BoundaryDecision: ...

    def adjudicate_dehyphenation(self, left_token: str, right_token: str, context: str) -> bool: ...

    def reconstruct_table(
        self,
        block: LayoutBlock,
        image_path: str | None = None,
    ) -> ReconstructedTableProposal | None: ...

    def translate_texts(
        self,
        texts: list[str],
        source_lang: str,
        target_lang: str,
    ) -> list[str]: ...


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def probe_ollama_endpoint(base_url: str, timeout: float = 0.7) -> bool:
    """Fast reachability check for the Ollama endpoint."""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except Exception:
        return False


class Gemma4Client:
    """Unified Gemma 4 client over Ollama's OpenAI-compatible API (local or :cloud)."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        model: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.config = config or PipelineConfig()
        self.api_base = (
            api_base
            or os.environ.get("GEMMA4_API_BASE")
            or os.environ.get("OLLAMA_API_BASE")
            or self.config.gemma4_api_base
        ).rstrip("/")
        self.model = (
            model
            or os.environ.get("GEMMA4_MODEL")
            or os.environ.get("OLLAMA_MODEL")
            or self.config.gemma4_model
        )
        # Direct ollama.com cloud API uses bare name (e.g. gemma4:31b) with Bearer key.
        self.api_key = api_key or os.environ.get(self.config.gemma4_api_key_env) or "ollama"
        self.timeout = timeout
        self.last_usage = VLMUsage()

    def _is_cloud_target(self) -> bool:
        return self.model.endswith(":cloud") or "ollama.com" in self.api_base.lower()

    def chat(self, messages: list[dict[str, Any]], json_mode: bool = False) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
        }
        # Ollama cloud docs explicitly note cloud models do not support response_format.
        if json_mode and not self._is_cloud_target():
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Gemma 4 ({self.model}) at {self.api_base} ({exc}). "
                "Start Ollama (`ollama serve` and `ollama pull gemma4:e2b` with OLLAMA_MODELS on E:\\), "
                "or set GEMMA4_MODEL=gemma4:cloud after `ollama signin`."
            ) from exc

        content = str(body["choices"][0]["message"]["content"])
        in_chars = sum(len(str(m.get("content", ""))) for m in messages)
        self.last_usage = VLMUsage(input_chars=in_chars, output_chars=len(content))
        return content

    def _chat_json(
        self,
        prompt: str,
        image_bytes: bytes | None = None,
        mime_type: str = "image/png",
    ) -> dict[str, Any]:
        if image_bytes is not None:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
            ]
        else:
            user_content = prompt
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION + "\nRespond ONLY with valid JSON."},
            {"role": "user", "content": user_content},
        ]
        raw = self.chat(messages, json_mode=True)
        return json.loads(_strip_json_fences(raw))

    def classify_page_blocks(
        self,
        page_number: int,
        blocks: list[LayoutBlock],
        image_path: str | None = None,
    ) -> list[BlockClassificationResult]:
        compact = [
            {"block_id": b.id, "label": b.label.value, "text": b.text[:200]}
            for b in blocks
        ]
        prompt = (
            f"Classify every block on Page {page_number} into one of the 12 region labels. "
            'Return {"items": [{"block_id": "...", "label": "...", "heading_level": null, "confidence": 1.0}]}.\n'
            f"Blocks: {json.dumps(compact, ensure_ascii=False)}"
        )
        data = self._chat_json(prompt)
        return [BlockClassificationResult(**it) for it in data.get("items", [])]

    def adjudicate_boundary(
        self,
        page_n: int,
        tail_blocks: list[LayoutBlock],
        page_next: int,
        head_blocks: list[LayoutBlock],
        tail_image_path: str | None = None,
        head_image_path: str | None = None,
    ) -> BoundaryDecision:
        prompt = (
            'Decide whether Page N tail continues into Page N+1 head. Return JSON: '
            '{"action": "merge_paragraph"|"merge_table"|"keep_separate", "confidence": 0.0..1.0, '
            '"drop_duplicate_header": false, "dehyphenate": null, "reason": "..."}.\n'
            f"Page {page_n} tail: {json.dumps([b.text[:300] for b in tail_blocks], ensure_ascii=False)}\n"
            f"Page {page_next} head: {json.dumps([b.text[:300] for b in head_blocks], ensure_ascii=False)}"
        )
        data = self._chat_json(prompt)
        return BoundaryDecision(**data)

    def adjudicate_dehyphenation(self, left_token: str, right_token: str, context: str) -> bool:
        prompt = (
            f"Word split across break: '{left_token}-' + '{right_token}'. Context: {context[:300]}.\n"
            'Return {"join_without_hyphen": true|false}. True only if standard non-hyphenated word.'
        )
        data = self._chat_json(prompt)
        return bool(data.get("join_without_hyphen", False))

    def reconstruct_table(
        self,
        block: LayoutBlock,
        image_path: str | None = None,
    ) -> ReconstructedTableProposal | None:
        prompt = (
            'Extract this table verbatim as JSON: {"rows": [[...]], "header_rows": 1}. '
            "Do NOT autofill blurry or blank cells.\n"
            f"OCR text:\n{block.text[:3000]}"
        )
        data = self._chat_json(prompt)
        return ReconstructedTableProposal(**data)

    def translate_texts(
        self,
        texts: list[str],
        source_lang: str,
        target_lang: str,
    ) -> list[str]:
        if not texts:
            return []
        lang_names = {
            "en": "English",
            "hi": "Hindi (Devanagari script)",
            "ta": "Tamil (Tamil script)",
            "sa": "Sanskrit (Devanagari script)",
            "te": "Telugu (Telugu script)",
            "kn": "Kannada (Kannada script)",
        }
        src_name = lang_names.get(source_lang, source_lang)
        tgt_name = lang_names.get(target_lang, target_lang)
        out: list[str] = []
        for i in range(0, len(texts), 40):
            chunk = texts[i : i + 40]
            prompt = (
                f"Translate each string from {src_name} to {tgt_name}. "
                "Keep ALL numbers, currencies, percentages, dates, units, and [ILLEGIBLE]/[UNCERTAIN: ...] verbatim. "
                'Return JSON {"items": [...]}.\n'
                f"Input: {json.dumps(chunk, ensure_ascii=False)}"
            )
            data = self._chat_json(prompt)
            items = list(data.get("items", []))
            out.extend(items if len(items) == len(chunk) else chunk)
        return out

    def extract_page_from_bytes(
        self,
        data: bytes,
        mime_type: str,
        page_number: int = 1,
        filename: str = "page",
    ) -> list[dict[str, Any]]:
        """Extract verbatim 12-class layout blocks + tables from an image using Gemma 4 Vision."""
        prompt = (
            f"Extract EVERY visible region from '{filename}' (page {page_number}) as JSON: "
            '{"blocks": [{"page": ' + str(page_number) + ', "label": "title|heading|paragraph|list_item|table|figure|caption|footnote|sidebar|header|footer|page_number", '
            '"text": "verbatim text", "bbox": [x0, y0, x1, y1], "confidence": 1.0, "occluded": false, '
            '"table_rows": 0, "table_cols": 0, "table_header_rows": 1, "table_cells": [{"row": 0, "col": 0, "rowspan": 1, "colspan": 1, "text": "", "is_header": false, "occluded": false}]}]}.\n'
            "Use 612x792 page coordinates. Transcribe verbatim; never paraphrase or autofill blurry cells."
        )
        parsed = self._chat_json(prompt, image_bytes=data, mime_type=mime_type)
        return list(parsed.get("blocks", []))


def get_gemma4_status(config: PipelineConfig | None = None) -> dict[str, Any]:
    """Return live readiness of the single Gemma 4 model."""
    cfg = config or PipelineConfig()
    api_base = (
        os.environ.get("GEMMA4_API_BASE")
        or os.environ.get("OLLAMA_API_BASE")
        or cfg.gemma4_api_base
    ).rstrip("/")
    model = (
        os.environ.get("GEMMA4_MODEL")
        or os.environ.get("OLLAMA_MODEL")
        or cfg.gemma4_model
    )
    has_ollama_cli = bool(shutil.which("ollama"))
    if "ollama.com" in api_base.lower():
        has_key = bool(os.environ.get(cfg.gemma4_api_key_env))
        return {
            "model": model,
            "api_base": api_base,
            "available": has_key,
            "detail": (
                f"Direct cloud API ready ({model})"
                if has_key
                else "Set OLLAMA_API_KEY (create at https://ollama.com/settings/keys)"
            ),
        }
    live = probe_ollama_endpoint(api_base)
    return {
        "model": model,
        "api_base": api_base,
        "available": live,
        "detail": (
            f"Ready at {api_base} ({model})"
            if live
            else (
                f"Ollama installed — run `ollama serve` & `ollama pull {model}` (or set GEMMA4_MODEL=gemma4:cloud)"
                if has_ollama_cli
                else f"Start Ollama at {api_base} to use {model}"
            )
        ),
    }


def maybe_create_gemma4_client(config: PipelineConfig) -> Gemma4Client | None:
    """Return a Gemma4Client when vlm_mode != 'off' and endpoint/key looks configured."""
    if config.vlm_mode == "off":
        return None
    status = get_gemma4_status(config)
    if not status["available"]:
        return None
    return Gemma4Client(config=config)
