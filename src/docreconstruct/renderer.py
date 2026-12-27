"""Hierarchical Markdown renderer following the exact OUTPUT FORMAT spec.

- Preserves ``#``, ``##``, ``###`` headings, bold/italic emphasis, lists, tables.
- Inserts ``<!-- Page N -->`` ONLY between non-merged blocks (never mid-sentence
  or mid-table).
- Emits attached captions cleanly near their figure/table and footnotes/sidebars
  cleanly separated at the end of the page/section (never merged into body prose).
- Appends ``## Parsing Warnings`` at the very end ONLY when warnings exist.
"""

from __future__ import annotations

import re

from docreconstruct.models import (
    LayoutBlock,
    ParsingWarning,
    PipelineConfig,
    RegionLabel,
)
from docreconstruct.stage4_tables import render_table


def _format_emphasis(text: str, bold: bool, italic: bool) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    if bold and italic:
        return f"***{stripped}***"
    if bold:
        return f"**{stripped}**"
    if italic:
        return f"*{stripped}*"
    return stripped


def _render_block(blk: LayoutBlock) -> str:
    if blk.label == RegionLabel.TITLE:
        level = blk.heading_level or 1
        return f"{'#' * level} {blk.text.strip()}"

    if blk.label == RegionLabel.HEADING:
        level = max(2, min(6, blk.heading_level or 2))
        return f"{'#' * level} {blk.text.strip()}"

    if blk.label == RegionLabel.LIST_ITEM:
        txt = blk.text.strip()
        if blk.list_marker:
            # Avoid double marker
            if txt.startswith(blk.list_marker):
                rest = txt[len(blk.list_marker) :].lstrip()
                marker = blk.list_marker
                if re.match(r"^\d+[.)]$", marker):
                    return f"{marker} {rest}"
                return f"- {rest}"
        if re.match(r"^\s*\d+[.)]\s+", txt):
            return txt
        cleaned = re.sub(r"^\s*[•◦▪‣\*–—-]\s+", "", txt)
        return f"- {cleaned}"

    if blk.label == RegionLabel.TABLE:
        if blk.table is not None:
            return render_table(blk.table)
        return blk.text.strip()

    if blk.label == RegionLabel.FIGURE:
        label_txt = blk.text.strip()
        if label_txt:
            return f"> [Figure] {label_txt}"
        return "> [Figure]"

    if blk.label == RegionLabel.CAPTION:
        return f"*{blk.text.strip()}*"

    if blk.label == RegionLabel.FOOTNOTE:
        return f"> **Footnote:** {blk.text.strip()}"

    if blk.label == RegionLabel.SIDEBAR:
        return f"> **Sidebar:** {blk.text.strip()}"

    # Default: paragraph
    return _format_emphasis(blk.text, blk.bold, blk.italic)


def render_markdown(
    blocks: list[LayoutBlock],
    warnings: list[ParsingWarning],
    config: PipelineConfig,
    page_auxiliary: dict[int, list[LayoutBlock]] | None = None,
) -> str:
    """Render reconstructed blocks into a single continuous Markdown document."""
    parts: list[str] = []
    emitted_pages: set[int] = set()
    page_auxiliary = page_auxiliary or {}

    def _flush_page_aux(page_num: int) -> None:
        aux_list = page_auxiliary.get(page_num, [])
        for aux in aux_list:
            rendered = _render_block(aux)
            if rendered:
                parts.append(rendered)

    prev_page: int | None = None
    for blk in blocks:
        first_page = blk.source_pages[0] if blk.source_pages else blk.page
        last_page = blk.source_pages[-1] if blk.source_pages else blk.page

        # Flush any unattached footnotes/sidebars from previous page before page comment
        if prev_page is not None and first_page != prev_page:
            _flush_page_aux(prev_page)

        # Insert <!-- Page N --> ONLY between non-merged blocks
        if config.output_page_comments and first_page not in emitted_pages:
            # Because blk begins on `first_page` and wasn't merged onto `prev_page`
            parts.append(f"<!-- Page {first_page} -->")
            emitted_pages.add(first_page)

        # Mark subsequent pages spanned by this merged block as already emitted
        # so no <!-- Page N --> comment ever appears mid-sentence or mid-table.
        for sp in blk.source_pages:
            emitted_pages.add(sp)

        # Render captions attached above/to tables or figures cleanly before/after
        captions = [a for a in blk.attached_blocks if a.label == RegionLabel.CAPTION]
        footnotes = [a for a in blk.attached_blocks if a.label == RegionLabel.FOOTNOTE]
        other_aux = [
            a for a in blk.attached_blocks if a.label not in (RegionLabel.CAPTION, RegionLabel.FOOTNOTE)
        ]

        rendered_main = _render_block(blk)
        if rendered_main:
            parts.append(rendered_main)

        for cap in captions:
            r = _render_block(cap)
            if r:
                parts.append(r)

        for fn in footnotes:
            r = _render_block(fn)
            if r:
                parts.append(r)

        for aux in other_aux:
            r = _render_block(aux)
            if r:
                parts.append(r)

        prev_page = last_page

    if prev_page is not None:
        _flush_page_aux(prev_page)

    if warnings:
        parts.append("## Parsing Warnings")
        warning_lines = []
        for w in warnings:
            pg = ",".join(str(p) for p in w.pages) if w.pages else "?"
            bid = f" (`{w.block_id}`)" if w.block_id else ""
            warning_lines.append(f"- **[{w.kind}]** (p. {pg}){bid}: {w.message}")
        parts.append("\n".join(warning_lines))

    return "\n\n".join(p for p in parts if p).strip() + "\n"
