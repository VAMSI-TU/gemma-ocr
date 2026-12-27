"""Stage 2: Reading Order Resolution & Auxiliary Block Isolation.

Solves multi-column ordering (column-by-column, top-to-bottom within each column)
while keeping horizontal full-width bands (titles, wide tables, headings) in place,
and attaches ``footnote``, ``caption``, and ``sidebar`` blocks to their anchors
or emits them cleanly at the end of the page/section without corrupting main flow
(overcoming Challenge 2).
"""

from __future__ import annotations

import re

from docreconstruct.models import (
    AUXILIARY_LABELS,
    LayoutBlock,
    MAIN_FLOW_LABELS,
    PageDocument,
    PipelineConfig,
    RegionLabel,
)

_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_FOOTNOTE_MARKER_RE = re.compile(r"^\s*([¹²³⁴⁵⁶⁷⁸⁹⁰]+|\*{1,3}|†|‡|§|\[\d+\]|\d+)[.)]?\s+")


def _detect_columns_in_band(
    blocks: list[LayoutBlock],
    page_width: float,
    min_gutter_ratio: float,
) -> list[tuple[float, float]]:
    """Detect column x-intervals via 1D horizontal coverage projection."""
    if len(blocks) < 2 or page_width <= 0:
        return [(0.0, page_width)]

    bins = 200
    scale = bins / page_width
    coverage = [0] * bins
    for b in blocks:
        i0 = max(0, min(bins - 1, int(b.bbox.x0 * scale)))
        i1 = max(i0 + 1, min(bins, int(b.bbox.x1 * scale) + 1))
        for i in range(i0, i1):
            coverage[i] += 1

    # Ignore outer empty margins
    occupied = [i for i, c in enumerate(coverage) if c > 0]
    if not occupied:
        return [(0.0, page_width)]
    lo, hi = occupied[0], occupied[-1]

    min_gutter_bins = max(2, int(bins * min_gutter_ratio))
    # Find zero-coverage gutters inside [lo, hi] that actually split blocks
    splits: list[int] = []
    i = lo
    while i <= hi:
        if coverage[i] == 0:
            j = i
            while j <= hi and coverage[j] == 0:
                j += 1
            if (j - i) >= min_gutter_bins:
                splits.append((i + j) // 2)
            i = j
        else:
            i += 1

    if not splits:
        return [(0.0, page_width)]

    # Verify each candidate column actually contains at least one block
    edges = [0.0] + [s / scale for s in splits] + [page_width]
    intervals: list[tuple[float, float]] = []
    for k in range(len(edges) - 1):
        cx0, cx1 = edges[k], edges[k + 1]
        if any(cx0 <= b.bbox.cx <= cx1 for b in blocks):
            intervals.append((cx0, cx1))

    return intervals if len(intervals) >= 2 else [(0.0, page_width)]


def _is_spanning_block(block: LayoutBlock, page_width: float, content_span: float) -> bool:
    if block.label in (RegionLabel.TITLE, RegionLabel.TABLE):
        if block.bbox.width >= content_span * 0.62:
            return True
    if block.bbox.width >= content_span * 0.65:
        return True
    # Wide centered title/heading even if narrower than 65%
    if block.label in (RegionLabel.TITLE, RegionLabel.HEADING):
        cx = block.bbox.cx
        if abs(cx - page_width * 0.5) <= page_width * 0.08 and block.bbox.width >= content_span * 0.42:
            return True
    return False


def _order_main_flow(
    main_blocks: list[LayoutBlock],
    page_width: float,
    min_gutter_ratio: float,
) -> tuple[list[LayoutBlock], int]:
    """Order main-flow blocks using horizontal band splitting + column-by-column sort."""
    if len(main_blocks) <= 1:
        for idx, b in enumerate(main_blocks):
            b.column_index = 0
            b.reading_order = idx
        return list(main_blocks), 1

    min_x = min(b.bbox.x0 for b in main_blocks)
    max_x = max(b.bbox.x1 for b in main_blocks)
    content_span = max(max_x - min_x, page_width * 0.5)

    # First check if the page has multiple columns among non-spanning blocks
    candidate_cols = [b for b in main_blocks if not _is_spanning_block(b, page_width, content_span)]
    global_cols = _detect_columns_in_band(candidate_cols, page_width, min_gutter_ratio)

    if len(global_cols) == 1:
        ordered = sorted(main_blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))
        for idx, b in enumerate(ordered):
            b.column_index = 0
            b.reading_order = idx
        return ordered, 1

    # Partition into horizontal bands separated by full-width spanning blocks
    # (anything that crosses a column gutter cleanly).
    gutter_xs = [global_cols[i][1] for i in range(len(global_cols) - 1)]

    def _crosses_gutter(b: LayoutBlock) -> bool:
        return any(b.bbox.x0 < gx < b.bbox.x1 for gx in gutter_xs)

    spanning = sorted([b for b in main_blocks if _crosses_gutter(b)], key=lambda b: b.bbox.y0)
    columnar = [b for b in main_blocks if not _crosses_gutter(b)]

    ordered: list[LayoutBlock] = []
    # Create band boundaries from spanning blocks' y0..y1
    cursor_y = float("-inf")

    def _emit_band(band_blocks: list[LayoutBlock]) -> None:
        if not band_blocks:
            return
        band_cols = _detect_columns_in_band(band_blocks, page_width, min_gutter_ratio)
        buckets: list[list[LayoutBlock]] = [[] for _ in band_cols]
        for blk in band_blocks:
            cx = blk.bbox.cx
            col_idx = 0
            for idx, (cx0, cx1) in enumerate(band_cols):
                if cx0 <= cx <= cx1:
                    col_idx = idx
                    break
            blk.column_index = col_idx
            buckets[col_idx].append(blk)
        for col_bucket in buckets:
            col_bucket.sort(key=lambda b: (b.bbox.y0, b.bbox.x0))
            ordered.extend(col_bucket)

    for sp in spanning:
        band = [b for b in columnar if cursor_y <= b.bbox.cy < sp.bbox.y0]
        _emit_band(band)
        sp.column_index = -1  # full-width
        ordered.append(sp)
        cursor_y = max(cursor_y, sp.bbox.y1)

    remaining = [b for b in columnar if b.bbox.cy >= cursor_y]
    _emit_band(remaining)

    # Safety check: ensure no block was dropped due to weird overlap with a spanning block
    emitted_ids = {b.id for b in ordered}
    for b in main_blocks:
        if b.id not in emitted_ids:
            ordered.append(b)

    for idx, b in enumerate(ordered):
        b.reading_order = idx
    return ordered, len(global_cols)


def _extract_footnote_token(text: str) -> str | None:
    m = _FOOTNOTE_MARKER_RE.match(text)
    if not m:
        return None
    raw = m.group(1).translate(_SUPERSCRIPT_MAP).strip("[]")
    return raw


def _attach_auxiliary_blocks(
    main_ordered: list[LayoutBlock],
    aux_blocks: list[LayoutBlock],
) -> tuple[list[LayoutBlock], list[LayoutBlock]]:
    """Attach captions/footnotes/sidebars to their anchor blocks where confident.

    Returns (main_ordered, unattached_aux_ordered).
    Crucially, auxiliary blocks are NEVER merged into body paragraph text and
    never participate as cross-page stitching endpoints.
    """
    unattached: list[LayoutBlock] = []
    figures_and_tables = [
        b for b in main_ordered if b.label in (RegionLabel.FIGURE, RegionLabel.TABLE)
    ]

    for aux in sorted(aux_blocks, key=lambda b: (b.bbox.y0, b.bbox.x0)):
        if aux.label == RegionLabel.CAPTION and figures_and_tables:
            # Find nearest figure/table vertically with horizontal overlap
            best = min(
                figures_and_tables,
                key=lambda ft: (
                    0 if ft.bbox.horiz_overlap(aux.bbox) > 0 else 1000,
                    min(abs(aux.bbox.y0 - ft.bbox.y1), abs(ft.bbox.y0 - aux.bbox.y1)),
                ),
            )
            dist = min(abs(aux.bbox.y0 - best.bbox.y1), abs(best.bbox.y0 - aux.bbox.y1))
            if dist <= 120.0:
                aux.anchor_id = best.id
                best.attached_blocks.append(aux)
                continue

        if aux.label == RegionLabel.FOOTNOTE:
            token = _extract_footnote_token(aux.text)
            if token:
                patterns = [
                    re.escape(token),
                    rf"\[{re.escape(token)}\]",
                ]
                if token.isdigit():
                    sup = "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in token)
                    patterns.append(re.escape(sup))
                ref_re = re.compile(r"(?:" + "|".join(patterns) + r")")
                matched = False
                for mb in main_ordered:
                    if mb.label in (RegionLabel.PARAGRAPH, RegionLabel.LIST_ITEM, RegionLabel.HEADING):
                        if token.isdigit():
                            # Avoid false match on normal numbers; look for bracketed, superscript, or word-attached marker
                            sup = "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in token)
                            if f"[{token}]" in mb.text or sup in mb.text or re.search(rf"[a-zA-Z.,;)\]]{re.escape(token)}\b", mb.text):
                                aux.anchor_id = mb.id
                                mb.attached_blocks.append(aux)
                                matched = True
                                break
                        elif ref_re.search(mb.text):
                            aux.anchor_id = mb.id
                            mb.attached_blocks.append(aux)
                            matched = True
                            break
                if matched:
                    continue

        if aux.label == RegionLabel.SIDEBAR:
            # Keep sidebar separated cleanly rather than merging into paragraphs
            unattached.append(aux)
            continue

        unattached.append(aux)

    return main_ordered, unattached


def resolve_reading_order(
    pages: list[PageDocument],
    config: PipelineConfig,
) -> list[PageDocument]:
    """Run Stage 2 on every page.

    Stores main-flow blocks in ``page.blocks`` and keeps unattached auxiliary
    blocks cleanly separated in ``page.metadata["unattached_auxiliary"]`` so
    Stage 3/4 cross-page stitching can NEVER confuse a footnote/caption/sidebar
    with the end or start of a body paragraph.
    """
    for page in pages:
        main_blocks = [b for b in page.blocks if b.label in MAIN_FLOW_LABELS]
        aux_blocks = [b for b in page.blocks if b.label in AUXILIARY_LABELS]

        ordered_main, num_cols = _order_main_flow(
            main_blocks, page.width, config.min_column_gutter_ratio
        )
        ordered_main, unattached_aux = _attach_auxiliary_blocks(ordered_main, aux_blocks)

        page.num_columns = num_cols
        page.blocks = ordered_main
        page.metadata["unattached_auxiliary"] = [b.model_dump() for b in unattached_aux]

    return pages
