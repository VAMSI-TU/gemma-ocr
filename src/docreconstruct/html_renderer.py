"""Modern, unified, color-coded standalone HTML renderer for reconstructed documents.

Renders a **clean, stretched, continuous document** rather than boxing every paragraph:
- ONE consolidated **Header Zone** (Indigo #4F46E5) with repeated headers deduplicated
- ONE continuous, stretched **Context & Flow Sheet** (Sky #0284C7 accent) where titles,
  headings, paragraphs, and lists flow naturally like a real article — NO separate card
  or badge around every paragraph!
- **Tables** rendered cleanly inline as real, full-width Emerald-styled HTML ``<table>``
  elements (with crisp header styling, borders, zebra rows, ``rowspan``/``colspan``, and
  compact metadata pill when borderless / split-merged / dup header dropped)
- Subtle **Footnotes / Captions / Sidebars** (Amber / Violet / Fuchsia left-accent notes)
- ONE consolidated **Footer & Page Number Zone** (Rose #E11D48) with repeats deduplicated
- ONE collapsible **Parsing Warnings Zone** (Orange #EA580C) shown only when warnings exist
"""

from __future__ import annotations

import html
import re
from collections import OrderedDict

from docreconstruct.explainer import explain_document, render_explainer_html
from docreconstruct.models import LayoutBlock, ReconstructedDocument, RegionLabel, TableCell
from docreconstruct.stage4_tables import infer_cell_dtype
from docreconstruct.translator import DocumentTranslation, LANGUAGES

_MARKER_ILLEGIBLE_RE = re.compile(r"\[ILLEGIBLE\]")
_MARKER_UNCERTAIN_RE = re.compile(r"\[UNCERTAIN:\s*([^\]]+)\]")


def _highlight_markers(text: str) -> str:
    esc = html.escape(text)
    esc = _MARKER_ILLEGIBLE_RE.sub(
        '<span class="marker marker-illegible">[ILLEGIBLE]</span>', esc
    )
    esc = _MARKER_UNCERTAIN_RE.sub(
        r'<span class="marker marker-uncertain">[UNCERTAIN: \1]</span>', esc
    )
    return esc


def _format_page_list(pages: list[int]) -> str:
    """Compress [1, 2, 3, 4, 7] into 'p. 1–4, 7'."""
    if not pages:
        return ""
    uniq = sorted(set(pages))
    ranges: list[str] = []
    start = prev = uniq[0]
    for p in uniq[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(f"{start}–{prev}" if start != prev else f"{start}")
            start = prev = p
    ranges.append(f"{start}–{prev}" if start != prev else f"{start}")
    label = ", ".join(ranges)
    if len(uniq) == 1:
        return f"p. {label}"
    return f"p. {label} ({len(uniq)}×)"


def _dedupe_running_items(items_by_page: dict[int, list[str]]) -> list[tuple[str, list[int]]]:
    """Group identical running headers/footers across pages so 150 repeats render once."""
    grouped: OrderedDict[str, list[int]] = OrderedDict()
    for pnum in sorted(items_by_page.keys()):
        for text in items_by_page[pnum]:
            key = text.strip()
            if not key:
                continue
            grouped.setdefault(key, []).append(pnum)
    return list(grouped.items())


def _compute_col_alignments(tbl, translated_rows: list[list[str]] | None = None) -> list[str]:
    """Infer CSS alignment class per column from dominant cell dtype."""
    matrix = translated_rows if translated_rows else tbl.to_matrix()
    start = tbl.header_rows if tbl.header_rows < len(matrix) else 0
    aligns: list[str] = []
    for c_idx in range(tbl.num_cols):
        counts: dict[str, int] = {}
        for row in matrix[start:]:
            if c_idx >= len(row):
                continue
            dt = infer_cell_dtype(row[c_idx])
            if dt != "empty":
                counts[dt] = counts.get(dt, 0) + 1
        if not counts:
            aligns.append("align-left")
            continue
        dom = max(counts, key=counts.get)  # type: ignore[arg-type]
        if dom in ("numeric", "currency", "percent"):
            aligns.append("align-right num-cell")
        elif dom == "date":
            aligns.append("align-center")
        else:
            aligns.append("align-left")
    return aligns


def _render_table_inline(blk: LayoutBlock, translated_rows: list[list[str]] | None = None) -> str:
    """Render a beautified, structured HTML table with smart alignment, sticky header & export tools."""
    tbl = blk.table
    if tbl is None:
        return f'<p class="flow-p">{_highlight_markers(blk.text)}</p>'

    meta: list[str] = []
    if tbl.borderless:
        meta.append("borderless · x-axis")
    if len(tbl.source_pages) > 1:
        pgs = "→".join(str(p) for p in tbl.source_pages)
        meta.append(f"merged p.{pgs}")
    if tbl.dropped_duplicate_headers > 0:
        meta.append(f"{tbl.dropped_duplicate_headers} dup header dropped")
    if tbl.has_spans_or_nested_headers():
        meta.append("merged cells")

    meta_html = (
        " ".join(f'<span class="tbl-meta">{html.escape(m)}</span>' for m in meta)
        if meta
        else ""
    )
    col_aligns = _compute_col_alignments(tbl, translated_rows=translated_rows)
    filter_input = (
        '<input type="search" class="tbl-filter" placeholder="Filter rows…" oninput="filterTableRows(this)" />'
        if tbl.num_rows >= 4
        else ""
    )

    by_row: dict[int, list[TableCell]] = {}
    for c in tbl.cells:
        by_row.setdefault(c.row, []).append(c)

    hdr_rows = max(0, min(tbl.header_rows, tbl.num_rows))
    out: list[str] = [
        f'<figure class="flow-table-wrap zone-table" data-zone="table" id="blk-{html.escape(blk.id)}">',
        '  <figcaption class="flow-table-cap">',
        '    <div class="tbl-cap-left">',
        '      <span class="zone-pill pill-table">TABLE</span>',
        f'      <span class="tbl-dims">{tbl.num_rows} × {tbl.num_cols}</span> {meta_html}',
        '    </div>',
        '    <div class="tbl-actions">',
        f'      {filter_input}',
        '      <button type="button" class="tbl-btn" onclick="toggleCompactTable(this)" title="Toggle compact view">Compact</button>',
        '      <button type="button" class="tbl-btn" onclick="copyTableAs(this, \'md\')" title="Copy aligned Markdown">Copy MD</button>',
        '      <button type="button" class="tbl-btn" onclick="copyTableAs(this, \'html\')" title="Copy formatted HTML">Copy HTML</button>',
        '      <button type="button" class="tbl-btn" onclick="downloadTableCsv(this)" title="Download CSV">CSV</button>',
        '    </div>',
        '  </figcaption>',
        '  <div class="table-scroll">',
        '    <table class="data-table">',
    ]

    def _cell_cls(col_idx: int, is_span: bool = False) -> str:
        base = col_aligns[col_idx] if col_idx < len(col_aligns) else "align-left"
        if is_span:
            base += " span-cell"
        return f' class="{base}"'

    if hdr_rows > 0:
        out.append("      <thead>")
        for r in range(hdr_rows):
            out.append("        <tr>")
            if translated_rows and r < len(translated_rows) and not tbl.has_spans_or_nested_headers():
                for c_i, val in enumerate(translated_rows[r]):
                    cell_html = _highlight_markers(val) if val.strip() else '<span class="empty-cell">∅</span>'
                    out.append(f"          <th{_cell_cls(c_i)}>{cell_html}</th>")
            else:
                for c in sorted(by_row.get(r, []), key=lambda x: x.col):
                    attrs = []
                    if c.rowspan > 1:
                        attrs.append(f'rowspan="{c.rowspan}"')
                    if c.colspan > 1:
                        attrs.append(f'colspan="{c.colspan}"')
                    val = c.text
                    if translated_rows and r < len(translated_rows) and c.col < len(translated_rows[r]):
                        val = translated_rows[r][c.col]
                    cell_html = _highlight_markers(val) if val.strip() else '<span class="empty-cell">∅</span>'
                    attr_s = (" " + " ".join(attrs)) if attrs else ""
                    out.append(f"          <th{_cell_cls(c.col, c.rowspan > 1 or c.colspan > 1)}{attr_s}>{cell_html}</th>")
            out.append("        </tr>")
        out.append("      </thead>")

    if hdr_rows < tbl.num_rows:
        out.append("      <tbody>")
        for r in range(hdr_rows, tbl.num_rows):
            out.append("        <tr>")
            if translated_rows and r < len(translated_rows) and not tbl.has_spans_or_nested_headers():
                for c_i, val in enumerate(translated_rows[r]):
                    cell_html = _highlight_markers(val) if val.strip() else '<span class="empty-cell">∅</span>'
                    out.append(f"          <td{_cell_cls(c_i)}>{cell_html}</td>")
            else:
                for c in sorted(by_row.get(r, []), key=lambda x: x.col):
                    tag = "th" if c.is_header else "td"
                    attrs = []
                    if c.rowspan > 1:
                        attrs.append(f'rowspan="{c.rowspan}"')
                    if c.colspan > 1:
                        attrs.append(f'colspan="{c.colspan}"')
                    val = c.text
                    if translated_rows and r < len(translated_rows) and c.col < len(translated_rows[r]):
                        val = translated_rows[r][c.col]
                    cell_html = _highlight_markers(val) if val.strip() else '<span class="empty-cell">∅</span>'
                    attr_s = (" " + " ".join(attrs)) if attrs else ""
                    out.append(f"          <{tag}{_cell_cls(c.col, c.rowspan > 1 or c.colspan > 1)}{attr_s}>{cell_html}</{tag}>")
            out.append("        </tr>")
        out.append("      </tbody>")

    out.extend(["    </table>", "  </div>", "</figure>"])
    return "\n".join(out)


def _render_attached_html(blk: LayoutBlock, translation: DocumentTranslation | None) -> str:
    parts: list[str] = []
    for a_idx, att in enumerate(blk.attached_blocks):
        atxt = translation.attached_texts.get(f"{blk.id}:{a_idx}", att.text) if translation else att.text
        if att.label == RegionLabel.FOOTNOTE:
            parts.append(
                f'<aside class="inline-note zone-footnote" data-zone="aux">'
                f'<span class="note-tag tag-footnote">Footnote</span> {_highlight_markers(atxt)}</aside>'
            )
        elif att.label == RegionLabel.CAPTION:
            parts.append(
                f'<aside class="inline-note zone-caption" data-zone="aux">'
                f'<span class="note-tag tag-caption">Caption</span> {_highlight_markers(atxt)}</aside>'
            )
        else:
            parts.append(
                f'<aside class="inline-note zone-sidebar" data-zone="aux">'
                f'<span class="note-tag tag-sidebar">Sidebar</span> {_highlight_markers(atxt)}</aside>'
            )
    return "\n".join(parts)


def render_document_fragment(
    doc: ReconstructedDocument,
    translation: DocumentTranslation | None = None,
    include_explainer: bool = False,
) -> str:
    """Render one unified, stretched, color-coded document view with Context, Images & Tables."""
    sections: list[str] = []

    # 0. Document Explainer card (only on main non-translated side for clean focus)
    if include_explainer and translation is None and doc.blocks:
        exp = explain_document(doc, use_ollama=False)
        sections.append(render_explainer_html(exp))

    # 1. ONE consolidated Header band (Indigo) — deduplicated across pages
    headers_by_page = {
        pnum: (
            translation.page_headers.get(pnum, [])
            if translation
            else doc.page_metadata[pnum].get("headers", [])
        )
        for pnum in sorted(doc.page_metadata.keys())
    }
    dedup_headers = _dedupe_running_items(headers_by_page)
    if dedup_headers:
        raw_hdr_count = sum(len(v) for v in headers_by_page.values())
        hdr_rows = "".join(
            f'<div class="strip-item"><span class="page-chip">{html.escape(_format_page_list(pgs))}</span> '
            f'{_highlight_markers(txt)}</div>'
            for txt, pgs in dedup_headers
        )
        sections.append(
            '<section class="zone-band zone-header" data-zone="header">'
            '  <div class="zone-bar"><span class="zone-pill pill-header">STRIPPED HEADERS</span>'
            f'  <span class="meta-badge">{len(dedup_headers)} unique · {raw_hdr_count} total stripped</span></div>'
            f'  <div class="strip-list">{hdr_rows}</div>'
            "</section>"
        )

    # 2. ONE continuous, stretched Context & Tables Document Sheet (no box per paragraph!)
    if doc.blocks:
        flow_parts: list[str] = []
        list_buffer: list[str] = []

        def _flush_list() -> None:
            if list_buffer:
                flow_parts.append(f'<ul class="flow-list">{"".join(list_buffer)}</ul>')
                list_buffer.clear()

        for blk in doc.blocks:
            if blk.label == RegionLabel.LIST_ITEM:
                txt = translation.block_texts.get(blk.id, blk.text) if translation else blk.text
                cleaned = re.sub(r"^\s*(?:[•◦▪‣\*–—-]|\d+[.)])\s+", "", txt.strip())
                list_buffer.append(f"<li>{_highlight_markers(cleaned)}</li>")
                if blk.attached_blocks:
                    _flush_list()
                    flow_parts.append(_render_attached_html(blk, translation))
                continue

            _flush_list()

            if blk.label == RegionLabel.TABLE:
                tr_rows = translation.table_cells.get(blk.id) if translation else None
                flow_parts.append(_render_table_inline(blk, translated_rows=tr_rows))
            elif blk.label == RegionLabel.TITLE:
                txt = translation.block_texts.get(blk.id, blk.text) if translation else blk.text
                flow_parts.append(f'<h1 class="flow-title" id="blk-{html.escape(blk.id)}">{_highlight_markers(txt)}</h1>')
            elif blk.label == RegionLabel.HEADING:
                txt = translation.block_texts.get(blk.id, blk.text) if translation else blk.text
                lvl = max(2, min(6, blk.heading_level or 2))
                flow_parts.append(f'<h{lvl} class="flow-heading" id="blk-{html.escape(blk.id)}">{_highlight_markers(txt)}</h{lvl}>')
            elif blk.label == RegionLabel.FIGURE:
                txt = translation.block_texts.get(blk.id, blk.text) if translation else blk.text
                img_url = str(blk.metadata.get("image_data_url", ""))
                if img_url:
                    pg = blk.source_pages[0] if blk.source_pages else blk.page
                    dims = ""
                    if blk.metadata.get("image_width") and blk.metadata.get("image_height"):
                        dims = f" · {blk.metadata['image_width']}×{blk.metadata['image_height']}px"
                    flow_parts.append(
                        f'<figure class="flow-figure zone-caption" data-zone="aux" id="blk-{html.escape(blk.id)}">'
                        f'  <figcaption class="flow-fig-bar"><span class="zone-pill pill-figure">IMAGE / FIGURE</span>'
                        f'  <span class="meta-badge">p.{pg}{dims}</span></figcaption>'
                        f'  <div class="flow-fig-imgwrap"><img src="{img_url}" alt="{html.escape(txt or "Figure")}" /></div>'
                        f'  {f"<div class=flow-fig-cap>{_highlight_markers(txt)}</div>" if txt else ""}'
                        f"</figure>"
                    )
                else:
                    flow_parts.append(
                        f'<div class="inline-note zone-caption" data-zone="aux" id="blk-{html.escape(blk.id)}">'
                        f'<span class="note-tag tag-caption">Figure</span> {_highlight_markers(txt or "[Figure]")}</div>'
                    )
            else:
                txt = translation.block_texts.get(blk.id, blk.text) if translation else blk.text
                stitch_sup = ""
                if len(blk.source_pages) > 1:
                    pgs = "→".join(str(p) for p in blk.source_pages)
                    stitch_sup = f' <span class="stitch-tag" title="Stitched cleanly across pages">p.{pgs}</span>'
                # Bold/italic styling inline without extra boxes
                cls = "flow-p"
                if blk.bold:
                    cls += " is-bold"
                if blk.italic:
                    cls += " is-italic"
                flow_parts.append(f'<p class="{cls}" id="blk-{html.escape(blk.id)}">{_highlight_markers(txt)}{stitch_sup}</p>')

            if blk.attached_blocks:
                flow_parts.append(_render_attached_html(blk, translation))

        _flush_list()

        table_count = sum(1 for b in doc.blocks if b.label == RegionLabel.TABLE)
        para_count = sum(1 for b in doc.blocks if b.label not in (RegionLabel.TABLE,))
        sections.append(
            '<article class="zone-sheet zone-context" data-zone="context">'
            '  <div class="sheet-bar">'
            '    <span class="zone-pill pill-context">CONTEXT &amp; DOCUMENT FLOW</span>'
            f'    <span class="meta-badge">{para_count} text blocks · {table_count} tables · continuous layout</span>'
            '  </div>'
            f'  <div class="flow-body">{"".join(flow_parts)}</div>'
            "</article>"
        )

    # 3. ONE consolidated Footer & Page Number band (Rose) — deduplicated across pages
    footers_by_page = {
        pnum: (
            translation.page_footers.get(pnum, [])
            if translation
            else doc.page_metadata[pnum].get("footers", [])
        )
        for pnum in sorted(doc.page_metadata.keys())
    }
    pnums_by_page = {
        pnum: (
            translation.page_numbers.get(pnum, [])
            if translation
            else doc.page_metadata[pnum].get("page_numbers", [])
        )
        for pnum in sorted(doc.page_metadata.keys())
    }
    dedup_footers = _dedupe_running_items(footers_by_page)
    all_pnums = [pn for pnum in sorted(pnums_by_page.keys()) for pn in pnums_by_page[pnum]]
    if dedup_footers or all_pnums:
        ftr_rows = [
            f'<div class="strip-item"><span class="page-chip page-chip-footer">{html.escape(_format_page_list(pgs))}</span> '
            f'{_highlight_markers(txt)}</div>'
            for txt, pgs in dedup_footers
        ]
        if all_pnums:
            preview = ", ".join(all_pnums[:16])
            extra = f" … (+{len(all_pnums) - 16} more)" if len(all_pnums) > 16 else ""
            ftr_rows.append(
                f'<div class="strip-item"><span class="page-chip page-chip-footer">page #</span> '
                f'{_highlight_markers(preview + extra)}</div>'
            )
        raw_ftr_count = sum(len(v) for v in footers_by_page.values()) + len(all_pnums)
        sections.append(
            '<section class="zone-band zone-footer" data-zone="footer">'
            '  <div class="zone-bar"><span class="zone-pill pill-footer">STRIPPED FOOTERS &amp; PAGE NUMBERS</span>'
            f'  <span class="meta-badge">{raw_ftr_count} total stripped</span></div>'
            f'  <div class="strip-list">{"".join(ftr_rows)}</div>'
            "</section>"
        )

    # 4. ONE collapsible Parsing Warnings band (Orange) — only if warnings exist
    if doc.warnings:
        w_items = []
        for w in doc.warnings:
            pg = ",".join(str(p) for p in w.pages) if w.pages else "?"
            bid = f'<code>{html.escape(w.block_id)}</code> ' if w.block_id else ""
            w_items.append(
                f'<li><span class="warn-kind">{html.escape(w.kind)}</span> '
                f'<span class="meta-badge">p.{pg}</span> {bid}{html.escape(w.message)}</li>'
            )
        sections.append(
            '<details class="zone-band zone-warning" data-zone="warning" open>'
            '  <summary class="zone-bar" style="cursor:pointer; margin-bottom:6px;">'
            '    <span class="zone-pill pill-warning">PARSING WARNINGS</span>'
            f'    <span class="meta-badge">{len(doc.warnings)} item(s)</span>'
            '  </summary>'
            f'  <ul class="warning-list">{"".join(w_items)}</ul>'
            "</details>"
        )

    return "\n".join(sections)


MODERN_CSS = """
:root {
  --bg: #f1f5f9;
  --surface: #ffffff;
  --text: #0f172a;
  --muted: #475569;
  --border: #e2e8f0;
  --header-bg: #eef2ff; --header-accent: #4f46e5; --header-border: #c7d2fe;
  --context-bg: #ffffff; --context-accent: #0284c7; --context-border: #cbd5e1;
  --table-bg: #ecfdf5; --table-accent: #059669; --table-border: #86efac; --table-head: #047857;
  --footer-bg: #fff1f2; --footer-accent: #e11d48; --footer-border: #fecdd3;
  --fn-bg: #fffbeb; --fn-accent: #d97706; --fn-border: #fde68a;
  --cap-bg: #f5f3ff; --cap-accent: #7c3aed; --cap-border: #ddd6fe;
  --side-bg: #fdf4ff; --side-accent: #c026d3; --side-border: #f5d0fe;
  --warn-bg: #fff7ed; --warn-accent: #ea580c; --warn-border: #fed7aa;
  --shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
}
[data-theme="dark"] {
  --bg: #0b1120;
  --surface: #111827;
  --text: #f1f5f9;
  --muted: #94a3b8;
  --border: #1e293b;
  --header-bg: rgba(79, 70, 229, 0.14); --header-accent: #818cf8; --header-border: rgba(129, 140, 248, 0.35);
  --context-bg: #0f172a; --context-accent: #38bdf8; --context-border: rgba(56, 189, 248, 0.25);
  --table-bg: rgba(5, 150, 105, 0.11); --table-accent: #34d399; --table-border: rgba(52, 211, 153, 0.38); --table-head: #065f46;
  --footer-bg: rgba(225, 29, 72, 0.13); --footer-accent: #fb7185; --footer-border: rgba(251, 113, 133, 0.32);
  --fn-bg: rgba(217, 119, 6, 0.12); --fn-accent: #fbbf24; --fn-border: rgba(251, 191, 36, 0.30);
  --cap-bg: rgba(124, 58, 237, 0.12); --cap-accent: #a78bfa; --cap-border: rgba(167, 139, 250, 0.30);
  --side-bg: rgba(192, 38, 211, 0.12); --side-accent: #e879f9; --side-border: rgba(232, 121, 249, 0.30);
  --warn-bg: rgba(234, 88, 12, 0.13); --warn-accent: #fb923c; --warn-border: rgba(251, 146, 60, 0.35);
  --shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Inter", "Segoe UI", "Noto Sans Devanagari", "Noto Sans Tamil", "Noto Sans Telugu", "Noto Sans Kannada", system-ui, sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.7;
}
.container { max-width: 1360px; margin: 0 auto; padding: 24px 24px 64px; }
.topbar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
  padding: 18px 22px; background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; box-shadow: var(--shadow); margin-bottom: 16px;
}
.brand { display: flex; flex-direction: column; gap: 2px; }
.brand h1 { margin: 0; font-size: 1.25rem; letter-spacing: -0.02em; }
.brand span { font-size: 0.84rem; color: var(--muted); }
.stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-bottom: 16px; }
.stat-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 12px 14px; box-shadow: var(--shadow);
}
.stat-card .k { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }
.stat-card .v { font-size: 1.3rem; font-weight: 700; margin-top: 2px; }
.legend { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
.filter-btn {
  border: 1px solid var(--border); background: var(--surface); color: var(--text);
  padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; cursor: pointer;
  display: inline-flex; align-items: center; gap: 6px; transition: all .15s ease;
}
.filter-btn:hover { transform: translateY(-1px); }
.filter-btn.inactive { opacity: 0.38; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

/* Single consolidated bands for Header, Footer, Warnings */
.zone-band {
  border-radius: 14px; padding: 14px 20px; margin-bottom: 18px;
  border: 1px solid var(--border); border-left-width: 5px; box-shadow: var(--shadow);
}
.zone-header { background: var(--header-bg); border-color: var(--header-border); border-left-color: var(--header-accent); }
.zone-compare {
  background: linear-gradient(135deg, rgba(16, 185, 129, 0.08), rgba(79, 70, 229, 0.08));
  border-color: var(--table-border); border-left-color: #10b981;
}
.pill-compare { background: linear-gradient(135deg, #059669, #4f46e5); }
.cmp-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
.cmp-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
}
.cmp-winner { border: 2px solid #10b981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.14); }
.cmp-skip, .cmp-err { opacity: 0.72; }
.cmp-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 0.86rem; margin-bottom: 5px; }
.cmp-badge {
  font-size: 0.65rem; font-weight: 800; padding: 2px 7px; border-radius: 999px;
  background: rgba(148, 163, 184, 0.18); color: var(--muted); white-space: nowrap;
}
.cmp-badge-win { background: #059669; color: #ffffff; }
.cmp-metrics { display: flex; flex-wrap: wrap; gap: 8px; font-size: 0.78rem; color: var(--text); }
.cmp-reason { font-size: 0.76rem; color: var(--muted); margin-top: 3px; }
.zone-explainer {
  background: linear-gradient(135deg, rgba(14, 165, 233, 0.10), rgba(99, 102, 241, 0.10));
  border-color: var(--context-border); border-left-color: #0ea5e9;
}
.pill-explainer { background: linear-gradient(135deg, #0284c7, #4f46e5); }
.pill-figure { background: #7c3aed; }
.exp-title { margin: 4px 0 6px; font-size: 1.35rem; letter-spacing: -0.02em; }
.exp-overview { margin: 0 0 12px; font-size: 0.96rem; color: var(--text); line-height: 1.6; }
.exp-subhead { font-size: 0.72rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 6px; }
.exp-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
.exp-list { margin: 0; padding-left: 18px; font-size: 0.89rem; line-height: 1.55; }
.exp-list li { margin-bottom: 4px; }
.exp-metrics { display: flex; flex-wrap: wrap; gap: 6px; }
.exp-metric {
  font-size: 0.78rem; font-weight: 700; padding: 3px 9px; border-radius: 999px;
  background: rgba(5, 150, 105, 0.15); color: var(--table-accent); border: 1px solid var(--table-border);
  font-variant-numeric: tabular-nums;
}
.exp-jumps { display: flex; flex-direction: column; gap: 4px; }
.exp-jump {
  text-decoration: none; color: var(--text); font-size: 0.84rem;
  padding: 5px 9px; border-radius: 8px; background: var(--surface); border: 1px solid var(--border);
}
.exp-jump:hover { border-color: var(--context-accent); }
.exp-jump-tbl { border-left: 3px solid var(--table-accent); }
.exp-pg { font-size: 0.7rem; font-weight: 700; color: var(--muted); margin-right: 5px; }
.exp-fig-strip { display: flex; flex-wrap: wrap; gap: 8px; }
.exp-fig-thumb {
  width: 78px; border-radius: 9px; overflow: hidden; border: 1px solid var(--cap-border);
  background: var(--surface); text-decoration: none; color: var(--muted); font-size: 0.68rem; text-align: center;
}
.exp-fig-thumb img { width: 100%; height: 54px; object-fit: cover; display: block; background: #fff; }
.exp-fig-thumb span { display: block; padding: 2px; font-weight: 700; }
.exp-fig-ph { height: 54px; display: flex; align-items: center; justify-content: center; font-size: 1.2rem; }
.exp-ai-box {
  margin: 10px 0 12px; padding: 12px 14px; border-radius: 10px;
  background: var(--surface); border: 1px solid var(--context-accent);
}
.exp-ai-text { font-size: 0.94rem; line-height: 1.68; white-space: pre-wrap; }
.flow-figure {
  margin: 20px 0; border-radius: 12px; border: 1px solid var(--cap-border);
  background: var(--cap-bg); overflow: hidden;
}
.flow-fig-bar { display: flex; align-items: center; gap: 8px; padding: 7px 12px; border-bottom: 1px solid var(--cap-border); }
.flow-fig-imgwrap { padding: 12px; background: var(--surface); text-align: center; }
.flow-fig-imgwrap img { max-width: 100%; max-height: 520px; height: auto; border-radius: 6px; background: #fff; }
.flow-fig-cap { padding: 7px 12px; font-size: 0.84rem; color: var(--muted); border-top: 1px solid var(--cap-border); }
.zone-footer { background: var(--footer-bg); border-color: var(--footer-border); border-left-color: var(--footer-accent); }
.zone-warning { background: var(--warn-bg); border-color: var(--warn-border); border-left-color: var(--warn-accent); }

/* Single continuous stretched sheet for the whole document body */
.zone-sheet {
  background: var(--context-bg);
  border: 1px solid var(--context-border);
  border-top: 4px solid var(--context-accent);
  border-radius: 16px;
  padding: 26px 36px 34px;
  margin-bottom: 18px;
  box-shadow: var(--shadow);
  width: 100%;
}
@media (max-width: 720px) { .zone-sheet { padding: 18px 18px 24px; } }
.sheet-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  padding-bottom: 14px; margin-bottom: 22px; border-bottom: 1px solid var(--border);
}
.flow-body { max-width: none; width: 100%; }
.flow-title {
  margin: 0 0 18px; font-size: 1.85rem; line-height: 1.25; letter-spacing: -0.025em;
  color: var(--text); border-bottom: 2px solid var(--context-border); padding-bottom: 10px;
}
.flow-heading {
  margin: 28px 0 10px; line-height: 1.3; letter-spacing: -0.015em; color: var(--context-accent);
}
h2.flow-heading { font-size: 1.35rem; }
h3.flow-heading { font-size: 1.15rem; }
.flow-p {
  margin: 0 0 14px; font-size: 0.99rem; line-height: 1.72; color: var(--text);
  white-space: pre-wrap; word-break: break-word;
}
.flow-p.is-bold { font-weight: 700; }
.flow-p.is-italic { font-style: italic; }
.flow-list { margin: 0 0 16px; padding-left: 24px; }
.flow-list li { margin-bottom: 6px; line-height: 1.68; }
.stitch-tag {
  display: inline-block; font-size: 0.68rem; font-weight: 700; padding: 1px 6px;
  border-radius: 999px; background: rgba(2, 132, 199, 0.14); color: var(--context-accent);
  vertical-align: middle; margin-left: 4px;
}

/* Inline real styled tables inside the continuous flow */
.flow-table-wrap {
  margin: 22px 0; border-radius: 12px; border: 1px solid var(--table-border);
  background: var(--table-bg); overflow: hidden; width: 100%;
}
.flow-table-cap {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  padding: 9px 14px; border-bottom: 1px solid var(--table-border);
}
.tbl-cap-left { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.tbl-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.tbl-filter {
  background: var(--surface); color: var(--text); border: 1px solid var(--table-border);
  border-radius: 8px; padding: 4px 9px; font-size: 0.78rem; width: 135px;
}
.tbl-btn {
  border: 1px solid var(--table-border); background: var(--surface); color: var(--table-accent);
  border-radius: 7px; padding: 3px 9px; font-size: 0.74rem; font-weight: 700; cursor: pointer;
}
.tbl-btn:hover { background: var(--table-head); color: #fff; border-color: var(--table-head); }
.tbl-dims { font-size: 0.74rem; font-weight: 700; color: var(--table-accent); }
.tbl-meta {
  font-size: 0.72rem; padding: 2px 8px; border-radius: 999px;
  background: rgba(5, 150, 105, 0.15); color: var(--table-accent); font-weight: 600;
}
.table-scroll { overflow: auto; max-height: 540px; background: var(--surface); width: 100%; }
.data-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.92rem; }
.data-table thead th {
  position: sticky; top: 0; z-index: 2;
  background: var(--table-head); color: #ffffff; text-align: left;
  padding: 10px 14px; font-weight: 600; border-right: 1px solid rgba(255,255,255,0.18);
  border-bottom: 2px solid var(--table-border); white-space: nowrap;
}
.data-table thead th:last-child { border-right: none; }
.data-table tbody td, .data-table tbody th {
  padding: 9px 14px; border-bottom: 1px solid var(--border); border-right: 1px solid var(--border);
  vertical-align: top; transition: background .12s ease;
}
.data-table.is-compact thead th,
.data-table.is-compact tbody td,
.data-table.is-compact tbody th { padding: 4px 9px; font-size: 0.84rem; }
.data-table tbody td:last-child, .data-table tbody th:last-child { border-right: none; }
.data-table tbody tr:nth-child(even) { background: rgba(5, 150, 105, 0.045); }
.data-table tbody tr:hover { background: rgba(5, 150, 105, 0.11); }
.data-table tbody tr:last-child td { border-bottom: none; }
.align-left { text-align: left; }
.align-right { text-align: right; }
.align-center { text-align: center; }
.num-cell { font-variant-numeric: tabular-nums; font-family: ui-monospace, "Cascadia Code", "Segoe UI", monospace; font-size: 0.88em; white-space: nowrap; }
.span-cell { background: rgba(5, 150, 105, 0.08); font-weight: 600; }
.empty-cell { color: var(--muted); opacity: 0.45; font-style: italic; }

/* Subtle inline footnotes / captions / sidebars */
.inline-note {
  margin: 10px 0 16px; padding: 8px 14px; border-radius: 8px;
  font-size: 0.88rem; border-left: 3px solid var(--border);
}
.zone-footnote { background: var(--fn-bg); border-left-color: var(--fn-accent); }
.zone-caption { background: var(--cap-bg); border-left-color: var(--cap-accent); }
.zone-sidebar { background: var(--side-bg); border-left-color: var(--side-accent); }
.note-tag {
  font-size: 0.68rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em;
  margin-right: 6px;
}
.tag-footnote { color: var(--fn-accent); }
.tag-caption { color: var(--cap-accent); }
.tag-sidebar { color: var(--side-accent); }

.zone-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }
.zone-pill {
  font-size: 0.68rem; font-weight: 800; letter-spacing: 0.08em; padding: 3px 9px;
  border-radius: 999px; color: #ffffff;
}
.pill-header { background: #4f46e5; }
.pill-context { background: #0284c7; }
.pill-table { background: #059669; }
.pill-footer { background: #e11d48; }
.pill-warning { background: #ea580c; }
.meta-badge {
  font-size: 0.72rem; padding: 2px 8px; border-radius: 999px;
  background: rgba(148, 163, 184, 0.18); color: var(--muted); font-weight: 600;
}
.page-chip {
  display: inline-block; font-size: 0.72rem; font-weight: 700; padding: 1px 8px; border-radius: 6px;
  background: rgba(79, 70, 229, 0.15); color: var(--header-accent); margin-right: 6px;
}
.page-chip-footer { background: rgba(225, 29, 72, 0.15); color: var(--footer-accent); }
.strip-list { display: flex; flex-direction: column; gap: 5px; font-size: 0.9rem; }
.marker { padding: 1px 6px; border-radius: 6px; font-weight: 700; font-size: 0.85em; }
.marker-illegible { background: rgba(239, 68, 68, 0.16); color: #dc2626; border: 1px solid rgba(239, 68, 68, 0.4); }
.marker-uncertain { background: rgba(245, 158, 11, 0.16); color: #b45309; border: 1px solid rgba(245, 158, 11, 0.4); }
.warning-list { margin: 4px 0 0; padding-left: 20px; font-size: 0.88rem; }
.warn-kind { font-weight: 700; color: var(--warn-accent); }
.split-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
@media (max-width: 960px) { .split-grid { grid-template-columns: 1fr; } }
.col-heading {
  font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted);
  font-weight: 700; margin: 0 0 10px;
}
.notice-banner {
  padding: 10px 14px; border-radius: 10px; margin-bottom: 14px; font-size: 0.88rem;
  background: var(--fn-bg); border: 1px solid var(--fn-border); color: var(--text);
}
.btn {
  border: 1px solid var(--border); background: var(--surface); color: var(--text);
  padding: 7px 14px; border-radius: 10px; font-weight: 600; font-size: 0.84rem; cursor: pointer;
}
.btn-primary { background: #4f46e5; border-color: #4f46e5; color: #fff; }
.btn-primary:hover { background: #4338ca; }
"""


TABLE_BEAUTIFIER_JS = """
function filterTableRows(input) {
  const q = input.value.toLowerCase();
  const fig = input.closest('figure');
  fig.querySelectorAll('tbody tr').forEach(tr => {
    tr.style.display = tr.innerText.toLowerCase().includes(q) ? '' : 'none';
  });
}
function toggleCompactTable(btn) {
  const tbl = btn.closest('figure').querySelector('table');
  const on = tbl.classList.toggle('is-compact');
  btn.textContent = on ? 'Comfortable' : 'Compact';
}
function _tableToMatrix(tbl) {
  return Array.from(tbl.querySelectorAll('tr')).map(tr =>
    Array.from(tr.querySelectorAll('th,td')).map(cell => {
      const t = cell.innerText.replace(/\\s+/g, ' ').trim();
      return t === '∅' ? '' : t;
    })
  );
}
function _flashBtn(btn, label) {
  const prev = btn.textContent;
  btn.textContent = label;
  setTimeout(() => { btn.textContent = prev; }, 1200);
}
function copyTableAs(btn, fmt) {
  const tbl = btn.closest('figure').querySelector('table');
  let out = '';
  if (fmt === 'html') {
    out = tbl.outerHTML.replace(/></g, '>\\n<');
  } else {
    const rows = _tableToMatrix(tbl);
    if (!rows.length) return;
    const cols = Math.max(...rows.map(r => r.length));
    const widths = Array.from({length: cols}, (_, c) =>
      Math.max(3, ...rows.map(r => (r[c] || '').length))
    );
    const padRow = r => '| ' + widths.map((w, c) => (r[c] || '').replace(/\\|/g, '\\\\|').padEnd(w)).join(' | ') + ' |';
    const sep = '| ' + widths.map(w => '-'.repeat(w)).join(' | ') + ' |';
    out = [padRow(rows[0]), sep, ...rows.slice(1).map(padRow)].join('\\n');
  }
  navigator.clipboard.writeText(out).then(() => _flashBtn(btn, 'Copied!')).catch(() => alert(out));
}
function downloadTableCsv(btn) {
  const tbl = btn.closest('figure').querySelector('table');
  const rows = _tableToMatrix(tbl);
  const esc = v => '"' + String(v).replace(/"/g, '""') + '"';
  const csv = rows.map(r => r.map(esc).join(',')).join('\\r\\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8;'}));
  a.download = 'table.csv';
  a.click();
}
"""


def render_html(
    doc: ReconstructedDocument,
    translation: DocumentTranslation | None = None,
    title: str = "Reconstructed Document",
) -> str:
    """Render a complete standalone modern HTML document with unified color-coded layout."""
    orig_frag = render_document_fragment(doc, translation=None)
    if translation is not None:
        tgt_spec = LANGUAGES.get(translation.target_lang)
        tgt_label = f"{tgt_spec.name} ({tgt_spec.native_name})" if tgt_spec else translation.target_lang
        tr_frag = render_document_fragment(doc, translation=translation)
        notice_html = (
            f'<div class="notice-banner">{html.escape(translation.notice)}</div>'
            if translation.notice
            else ""
        )
        content_html = (
            f"{notice_html}"
            '<div class="split-grid">'
            f'  <div><h2 class="col-heading">Original Reconstructed</h2>{orig_frag}</div>'
            f'  <div><h2 class="col-heading">Translated · {html.escape(tgt_label)} ({html.escape(translation.engine)})</h2>{tr_frag}</div>'
            "</div>"
        )
    else:
        content_html = orig_frag

    s = doc.stats
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>{MODERN_CSS}</style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <div class="brand">
        <h1>{html.escape(title)}</h1>
        <span>Unified stretched document view · Header, continuous Context + Tables, Footer &amp; Warnings</span>
      </div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button class="btn" onclick="toggleTheme()">Light / Dark</button>
        <button class="btn btn-primary" onclick="window.print()">Print / PDF</button>
      </div>
    </div>

    <div class="stats-grid">
      <div class="stat-card"><div class="k">Pages</div><div class="v">{s.total_pages}</div></div>
      <div class="stat-card"><div class="k">Noise Stripped</div><div class="v">{s.stripped_noise_blocks}</div></div>
      <div class="stat-card"><div class="k">Para Merges</div><div class="v">{s.cross_page_paragraph_merges}</div></div>
      <div class="stat-card"><div class="k">Table Merges</div><div class="v">{s.cross_page_table_merges}</div></div>
      <div class="stat-card"><div class="k">De-hyphenated</div><div class="v">{s.dehyphenations_joined}</div></div>
      <div class="stat-card"><div class="k">Warnings</div><div class="v">{len(doc.warnings)}</div></div>
    </div>

    <div class="legend" id="zone-filters">
      <button class="filter-btn" data-target="header" onclick="toggleZone(this)"><span class="dot" style="background:#4f46e5"></span>Headers</button>
      <button class="filter-btn" data-target="context" onclick="toggleZone(this)"><span class="dot" style="background:#0284c7"></span>Context / Body</button>
      <button class="filter-btn" data-target="table" onclick="toggleZone(this)"><span class="dot" style="background:#059669"></span>Tables</button>
      <button class="filter-btn" data-target="aux" onclick="toggleZone(this)"><span class="dot" style="background:#d97706"></span>Footnotes / Captions</button>
      <button class="filter-btn" data-target="footer" onclick="toggleZone(this)"><span class="dot" style="background:#e11d48"></span>Footers &amp; Page #</button>
      <button class="filter-btn" data-target="warning" onclick="toggleZone(this)"><span class="dot" style="background:#ea580c"></span>Warnings</button>
    </div>

    <main id="doc-content">
      {content_html}
    </main>
  </div>
  <script>
    function toggleTheme() {{
      const el = document.documentElement;
      el.setAttribute('data-theme', el.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
    }}
    function toggleZone(btn) {{
      const z = btn.getAttribute('data-target');
      const off = btn.classList.toggle('inactive');
      document.querySelectorAll('[data-zone="' + z + '"]').forEach(node => {{
        node.style.display = off ? 'none' : '';
      }});
    }}
    {TABLE_BEAUTIFIER_JS}
  </script>
</body>
</html>
"""
