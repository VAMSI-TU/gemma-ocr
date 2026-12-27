"""Grounded Document Explainer — summarizes context, images, and tables for the user.

Works in two modes:
1. **Instant offline mode (default, zero API key):** Extracts a clean, factual
   explainer directly from the reconstructed document — title, topic outline,
   plain-language opening summary, key metrics/currencies/dates/percentages,
   table directory (with column names & dimensions), and embedded image gallery.
2. **AI explainer mode (Ollama ``gemma4:cloud`` or local):** When the user clicks
   *Explain with Ollama* (or calls ``explain_document(doc, use_ollama=True)``),
   sends a compact grounded digest of context + tables + figure descriptions to
   produce a clear, user-friendly explanation without hallucinating numbers.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from docreconstruct.models import LayoutBlock, ReconstructedDocument, RegionLabel

_METRIC_RE = re.compile(
    r"(?:"
    r"(?:Rs\.?|INR|USD|EUR|GBP|₹|\$|€|£)\s*\d+(?:,\d{2,3})*(?:\.\d+)?(?:\s*(?:crore|crores|cr|lakh|lakhs|million|billion|M|B|K))?"
    r"|\d+(?:,\d{2,3})*(?:\.\d+)?\s*%"
    r"|\b\d{1,2}/\d{1,2}/\d{4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r")",
    re.IGNORECASE,
)


class ExplainerTableSummary(BaseModel):
    block_id: str
    title: str
    rows: int
    cols: int
    columns: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)


class ExplainerFigureSummary(BaseModel):
    block_id: str
    page: int
    caption: str
    width: int = 0
    height: int = 0
    image_data_url: str = ""


class DocumentExplanation(BaseModel):
    title: str = "Untitled Document"
    overview: str = ""
    key_points: list[str] = Field(default_factory=list)
    key_metrics: list[str] = Field(default_factory=list)
    outline: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[ExplainerTableSummary] = Field(default_factory=list)
    figures: list[ExplainerFigureSummary] = Field(default_factory=list)
    ai_explanation: str = ""
    engine: str = "grounded_offline"
    notice: str = ""


def _first_sentences(text: str, max_chars: int = 340) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_dot > 80:
        return cut[: last_dot + 1]
    return cut.rstrip() + "…"


def _find_table_title(blocks: list[LayoutBlock], idx: int) -> str:
    blk = blocks[idx]
    for att in blk.attached_blocks:
        if att.label == RegionLabel.CAPTION and att.text.strip():
            return att.text.strip()
    # Look immediately above for a Table X.Y caption
    if idx > 0:
        prev = blocks[idx - 1]
        if prev.label == RegionLabel.CAPTION and prev.text.strip():
            return prev.text.strip()
        if re.match(r"^\s*(?:table|tbl\.?|statement)\s+[A-Z0-9]", prev.text.strip(), re.IGNORECASE):
            return prev.text.strip()[:120]
    pg = blk.source_pages[0] if blk.source_pages else blk.page
    return f"Table on page {pg}"


def explain_document(
    doc: ReconstructedDocument,
    use_ollama: bool = False,
    ollama_model: str = "gemma4:e2b",
    question: str | None = None,
) -> DocumentExplanation:
    """Build a structured, user-friendly explainer covering context, images, and tables."""
    title = "Untitled Document"
    headings: list[dict[str, Any]] = []
    paragraphs: list[str] = []
    tables: list[ExplainerTableSummary] = []
    figures: list[ExplainerFigureSummary] = []
    metrics_counter: Counter[str] = Counter()

    for idx, blk in enumerate(doc.blocks):
        if blk.label == RegionLabel.TITLE and title == "Untitled Document" and blk.text.strip():
            title = blk.text.strip()
            continue

        if blk.label == RegionLabel.HEADING and blk.text.strip():
            headings.append(
                {
                    "id": blk.id,
                    "level": blk.heading_level or 2,
                    "text": blk.text.strip()[:110],
                    "page": blk.source_pages[0] if blk.source_pages else blk.page,
                }
            )
            continue

        if blk.label == RegionLabel.TABLE and blk.table is not None:
            matrix = blk.table.to_matrix()
            hdr_cols = [c.strip() for c in matrix[0] if c.strip()] if matrix else []
            tables.append(
                ExplainerTableSummary(
                    block_id=blk.id,
                    title=_find_table_title(doc.blocks, idx),
                    rows=blk.table.num_rows,
                    cols=blk.table.num_cols,
                    columns=hdr_cols[:8],
                    pages=list(blk.table.source_pages or blk.source_pages),
                )
            )
            for row in matrix:
                for val in row:
                    for m in _METRIC_RE.finditer(val):
                        metrics_counter[re.sub(r"\s+", " ", m.group(0)).strip()] += 1
            continue

        if blk.label == RegionLabel.FIGURE:
            cap = blk.text.strip() or f"Figure on page {blk.page}"
            for att in blk.attached_blocks:
                if att.label == RegionLabel.CAPTION and att.text.strip():
                    cap = att.text.strip()
                    break
            figures.append(
                ExplainerFigureSummary(
                    block_id=blk.id,
                    page=blk.page,
                    caption=cap[:140],
                    width=int(blk.metadata.get("image_width", 0)),
                    height=int(blk.metadata.get("image_height", 0)),
                    image_data_url=str(blk.metadata.get("image_data_url", "")),
                )
            )
            continue

        if blk.label in (RegionLabel.PARAGRAPH, RegionLabel.LIST_ITEM) and blk.text.strip():
            paragraphs.append(blk.text.strip())
            for m in _METRIC_RE.finditer(blk.text):
                metrics_counter[re.sub(r"\s+", " ", m.group(0)).strip()] += 1

    # Fallback title from first heading or first short line
    if title == "Untitled Document":
        if headings:
            title = headings[0]["text"]
        elif paragraphs:
            title = _first_sentences(paragraphs[0], max_chars=90)

    # Compose clear plain-language overview
    overview_bits: list[str] = []
    if doc.stats.total_pages:
        overview_bits.append(
            f"This {doc.stats.total_pages}-page document contains "
            f"{len(paragraphs)} text blocks, {len(tables)} structured table(s), "
            f"and {len(figures)} extracted image(s)/figure(s)."
        )
    if paragraphs:
        overview_bits.append(_first_sentences(paragraphs[0], max_chars=300))
    overview = " ".join(overview_bits).strip()

    key_metrics = [m for m, _ in metrics_counter.most_common(12)]

    result = DocumentExplanation(
        title=title,
        overview=overview,
        key_points=[],
        key_metrics=key_metrics,
        outline=headings[:18],
        tables=tables[:16],
        figures=figures[:16],
        engine="grounded_offline",
    )

    if use_ollama:
        try:
            from docreconstruct.gemma4_client import Gemma4Client

            client = Gemma4Client(model=ollama_model)
            digest_parts = [
                f"Title: {title}",
                f"Pages: {doc.stats.total_pages} | Tables: {len(tables)} | Images/Figures: {len(figures)}",
            ]
            if key_metrics:
                digest_parts.append(f"Key Metrics/Dates: {', '.join(key_metrics[:12])}")
            if headings:
                digest_parts.append("Headings: " + "; ".join(h["text"] for h in headings[:12]))
            if paragraphs:
                digest_parts.append("Opening Context:\n" + "\n".join(p[:350] for p in paragraphs[:6]))
            if tables:
                t_desc = [
                    f"- {t.title} ({t.rows}x{t.cols}, cols: {', '.join(t.columns[:6])})"
                    for t in tables[:6]
                ]
                digest_parts.append("Tables:\n" + "\n".join(t_desc))

            user_q = (question or "").strip() or (
                "Explain this document clearly for a non-technical reader: "
                "(1) What it is about, (2) Key takeaways & important numbers, "
                "(3) What each main table and visual shows. Stay strictly grounded in the provided text."
            )
            prompt = f"{user_q}\n\nDocument Digest:\n" + "\n\n".join(digest_parts)
            reply = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are a clear, concise Document Explainer powered by Gemma 4. Explain the document's context, "
                            "key numbers, tables, and visuals faithfully using ONLY facts in the digest. "
                            "Do NOT invent or modify any numbers, dates, or names."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                json_mode=False,
            )
            result.ai_explanation = reply.strip()
            result.engine = client.model
        except Exception as exc:
            result.notice = (
                f"Gemma 4 explainer unavailable ({exc}). Showing instant grounded offline explainer instead. "
                "Run `ollama serve` + `ollama signin` to enable Gemma 4 explanations."
            )

    return result


def render_explainer_html(exp: DocumentExplanation) -> str:
    """Render a sleek, modern Document Explainer summary card above the full document."""
    pills_metrics = "".join(
        f'<span class="exp-metric">{html.escape(m)}</span>' for m in exp.key_metrics[:10]
    )
    outline_html = "".join(
        f'<a class="exp-jump" href="#blk-{html.escape(h["id"])}">'
        f'<span class="exp-pg">p.{h["page"]}</span> {html.escape(h["text"])}</a>'
        for h in exp.outline[:10]
    )
    tbl_html = "".join(
        f'<a class="exp-jump exp-jump-tbl" href="#blk-{html.escape(t.block_id)}">'
        f'<span class="exp-pg">p.{",".join(str(p) for p in t.pages)}</span> '
        f'<strong>{html.escape(t.title)}</strong> '
        f'<span style="opacity:.7;">({t.rows}×{t.cols})</span></a>'
        for t in exp.tables[:8]
    )
    fig_thumbs = "".join(
        f'<a class="exp-fig-thumb" href="#blk-{html.escape(f.block_id)}" title="{html.escape(f.caption)}">'
        + (
            f'<img src="{f.image_data_url}" alt="{html.escape(f.caption)}" />'
            if f.image_data_url
            else '<div class="exp-fig-ph">🖼</div>'
        )
        + f'<span>p.{f.page}</span></a>'
        for f in exp.figures[:8]
    )
    ai_block = ""
    if exp.ai_explanation:
        ai_block = (
            '<div class="exp-ai-box">'
            f'  <div class="exp-subhead">AI Explanation · {html.escape(exp.engine)}</div>'
            f'  <div class="exp-ai-text">{html.escape(exp.ai_explanation)}</div>'
            "</div>"
        )
    notice_html = (
        f'<div class="notice-banner" style="margin-top:8px;">{html.escape(exp.notice)}</div>'
        if exp.notice
        else ""
    )

    return f"""
<section class="zone-band zone-explainer" data-zone="explainer">
  <div class="zone-bar" style="justify-content:space-between;">
    <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
      <span class="zone-pill pill-explainer">DOCUMENT EXPLAINER</span>
      <span class="meta-badge">{len(exp.outline)} sections · {len(exp.tables)} tables · {len(exp.figures)} images</span>
    </div>
    <span class="meta-badge">{html.escape(exp.engine)}</span>
  </div>
  <h2 class="exp-title">{html.escape(exp.title)}</h2>
  <p class="exp-overview">{html.escape(exp.overview)}</p>
  {ai_block}
  {notice_html}
  {"<div style='margin-top:8px;'><div class='exp-subhead'>Key Numbers, Dates &amp; Amounts</div><div class='exp-metrics'>" + pills_metrics + "</div></div>" if pills_metrics else ""}
  <div class="exp-grid" style="margin-top:10px;">
    {"<div><div class='exp-subhead'>Tables Directory (click to jump)</div><div class='exp-jumps'>" + tbl_html + "</div></div>" if tbl_html else ""}
    {"<div><div class='exp-subhead'>Section Outline</div><div class='exp-jumps'>" + outline_html + "</div></div>" if outline_html else ""}
  </div>
  {"<div style='margin-top:12px;'><div class='exp-subhead'>Extracted Images &amp; Visuals (click to jump)</div><div class='exp-fig-strip'>" + fig_thumbs + "</div></div>" if fig_thumbs else ""}
</section>
"""
