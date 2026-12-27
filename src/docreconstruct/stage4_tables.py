"""Stage 4: Complex & Cross-Page Table Reconstruction.

Handles (overcoming Challenges 3 and 5):
- Borderless / whitespace-separated tables via visual x-axis coordinate clustering
  (never shifts adjacent values into empty cells).
- Multi-level nested headers and merged cells (``rowspan`` / ``colspan``) rendered
  as clean HTML ``<table>``, and flat unmerged tables rendered as valid GFM.
- Split tables spanning Page N and Page N+1: schema + per-column dtype verification,
  duplicate header detection/dropping, and header-less row alignment.
"""

from __future__ import annotations

import html
import re
from collections import Counter

from docreconstruct.models import (
    LayoutBlock,
    ParsingWarning,
    PipelineConfig,
    TableCell,
    TableData,
    TextSpan,
)
from docreconstruct.gemma4_client import VLMAdjudicator

_CURRENCY_RE = re.compile(r"^\s*[-+]?[\$€£¥₹]\s*[\d,]+(?:\.\d+)?\s*$")
_PERCENT_RE = re.compile(r"^\s*[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*%\s*$")
_NUMERIC_RE = re.compile(r"^\s*[-+]?\(?\d+(?:,\d{3})*(?:\.\d+)?\)?\s*$")
_DATE_RE = re.compile(
    r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\s*$",
    re.IGNORECASE,
)


def infer_cell_dtype(value: str) -> str:
    v = value.strip()
    if not v:
        return "empty"
    if _CURRENCY_RE.match(v):
        return "currency"
    if _PERCENT_RE.match(v):
        return "percent"
    if _DATE_RE.match(v):
        return "date"
    if _NUMERIC_RE.match(v):
        return "numeric"
    return "text"


def _group_spans_into_rows(spans: list[TextSpan]) -> list[list[TextSpan]]:
    """Group word/cell spans into visual rows by vertical overlap / baseline proximity."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.bbox.cy, s.bbox.x0))
    heights = sorted(s.bbox.height for s in ordered if s.bbox.height > 0)
    median_h = heights[len(heights) // 2] if heights else 10.0
    row_tol = max(4.0, median_h * 0.55)

    rows: list[list[TextSpan]] = []
    row_cys: list[float] = []
    for sp in ordered:
        placed = False
        for idx, rcy in enumerate(row_cys):
            if abs(sp.bbox.cy - rcy) <= row_tol:
                rows[idx].append(sp)
                row_cys[idx] = sum(x.bbox.cy for x in rows[idx]) / len(rows[idx])
                placed = True
                break
        if not placed:
            rows.append([sp])
            row_cys.append(sp.bbox.cy)

    for row in rows:
        row.sort(key=lambda s: s.bbox.x0)
    return rows


def _infer_column_intervals_from_spans(
    spans: list[TextSpan],
    table_width: float,
    merge_gap_ratio: float,
) -> list[tuple[float, float]]:
    """Cluster x-axis intervals across ALL rows so empty cells never collapse columns."""
    intervals = sorted(((s.bbox.x0, s.bbox.x1) for s in spans), key=lambda t: t[0])
    if not intervals:
        return []

    gap_tol = max(2.0, table_width * merge_gap_ratio)
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for x0, x1 in intervals[1:]:
        if x0 <= merged[-1][1] + gap_tol:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])
    return [(a, b) for a, b in merged]


def reconstruct_borderless_table_from_spans(
    block: LayoutBlock,
    config: PipelineConfig,
) -> TableData | None:
    """Reconstruct a borderless whitespace-separated table using x-axis visual alignment."""
    if not block.spans:
        return None
    rows = _group_spans_into_rows(block.spans)
    if len(rows) < 2:
        return None

    col_intervals = _infer_column_intervals_from_spans(
        block.spans,
        max(1.0, block.bbox.width),
        config.table_col_merge_gap_ratio,
    )
    if len(col_intervals) < 2:
        return None

    num_cols = len(col_intervals)
    cells: list[TableCell] = []
    for r_idx, row in enumerate(rows):
        bucket_texts: list[list[str]] = [[] for _ in range(num_cols)]
        bucket_confs: list[list[float]] = [[] for _ in range(num_cols)]
        bucket_occ: list[bool] = [False for _ in range(num_cols)]
        bucket_bboxes: list[list[TextSpan]] = [[] for _ in range(num_cols)]

        for sp in row:
            # Assign span to column with max horizontal overlap (fallback: nearest center)
            best_col = 0
            best_score = -1.0
            for c_idx, (cx0, cx1) in enumerate(col_intervals):
                overlap = max(0.0, min(sp.bbox.x1, cx1) - max(sp.bbox.x0, cx0))
                if overlap > best_score:
                    best_score = overlap
                    best_col = c_idx
            if best_score <= 0.0:
                best_col = min(
                    range(num_cols),
                    key=lambda c_idx: abs(sp.bbox.cx - 0.5 * (col_intervals[c_idx][0] + col_intervals[c_idx][1])),
                )
            bucket_texts[best_col].append(sp.text.strip())
            bucket_confs[best_col].append(sp.confidence)
            bucket_occ[best_col] = bucket_occ[best_col] or sp.occluded
            bucket_bboxes[best_col].append(sp)

        for c_idx in range(num_cols):
            txt = " ".join(t for t in bucket_texts[c_idx] if t)
            conf = min(bucket_confs[c_idx]) if bucket_confs[c_idx] else 1.0
            bbox = None
            if bucket_bboxes[c_idx]:
                bb = bucket_bboxes[c_idx][0].bbox
                for sp in bucket_bboxes[c_idx][1:]:
                    bb = bb.union(sp.bbox)
                bbox = bb
            cells.append(
                TableCell(
                    text=txt,
                    raw_text=txt,
                    row=r_idx,
                    col=c_idx,
                    rowspan=1,
                    colspan=1,
                    is_header=(r_idx == 0),
                    confidence=conf,
                    occluded=bucket_occ[c_idx],
                    bbox=bbox,
                )
            )

    return TableData(
        cells=cells,
        num_rows=len(rows),
        num_cols=num_cols,
        header_rows=1,
        borderless=True,
        col_boundaries=col_intervals,
        source_pages=[block.page],
    )


def ensure_table_structure(
    block: LayoutBlock,
    config: PipelineConfig,
    vlm: VLMAdjudicator | None = None,
    image_path: str | None = None,
) -> tuple[int, int]:
    """Ensure a TABLE block has a populated ``TableData`` object.

    Uses pre-extracted cell grid if present; otherwise reconstructs borderless
    tables via x-axis coordinate clustering (never plain space splitting!).
    """
    vlm_in = 0
    vlm_out = 0
    if block.table is not None and block.table.cells:
        # Normalize source_pages and grid dims
        if not block.table.source_pages:
            block.table.source_pages = [block.page]
        if block.table.num_rows == 0:
            block.table.num_rows = max(c.row + c.rowspan for c in block.table.cells)
        if block.table.num_cols == 0:
            block.table.num_cols = max(c.col + c.colspan for c in block.table.cells)
        return 0, 0

    rebuilt = reconstruct_borderless_table_from_spans(block, config)
    if rebuilt is not None:
        block.table = rebuilt
        return 0, 0

    # Fallback: ask VLM-first table extractor if available
    if vlm is not None and config.vlm_mode in ("always", "hybrid"):
        proposal = vlm.reconstruct_table(block, image_path=image_path)
        vlm_in += vlm.last_usage.input_chars
        vlm_out += vlm.last_usage.output_chars
        if proposal and proposal.rows:
            cells: list[TableCell] = []
            max_cols = max(len(r) for r in proposal.rows)
            for r_idx, row in enumerate(proposal.rows):
                for c_idx in range(max_cols):
                    val = row[c_idx] if c_idx < len(row) else ""
                    cells.append(
                        TableCell(
                            text=val,
                            raw_text=None,  # marked for Stage 5 grounding check
                            row=r_idx,
                            col=c_idx,
                            is_header=(r_idx < proposal.header_rows),
                        )
                    )
            block.table = TableData(
                cells=cells,
                num_rows=len(proposal.rows),
                num_cols=max_cols,
                header_rows=proposal.header_rows,
                source_pages=[block.page],
            )
    return vlm_in, vlm_out


def _norm_header_cell(text: str) -> str:
    return re.sub(r"[^\w\u0900-\u0DFF]+", " ", text.lower(), flags=re.UNICODE).strip()


def _header_similarity(row_a: list[str], row_b: list[str]) -> float:
    if not row_a or not row_b or len(row_a) != len(row_b):
        return 0.0
    matches = 0.0
    comparable = 0
    for a, b in zip(row_a, row_b):
        na, nb = _norm_header_cell(a), _norm_header_cell(b)
        if not na and not nb:
            continue
        comparable += 1
        if na == nb:
            matches += 1.0
        else:
            ta, tb = set(na.split()), set(nb.split())
            if ta and tb:
                matches += len(ta & tb) / len(ta | tb)
    if comparable == 0:
        return 0.0
    return matches / comparable


def _column_dtype_signature(table: TableData, skip_header: bool = True) -> list[Counter[str]]:
    matrix = table.to_matrix()
    start = table.header_rows if skip_header and table.header_rows < len(matrix) else 0
    sigs = [Counter() for _ in range(table.num_cols)]
    for row in matrix[start:]:
        for c_idx, val in enumerate(row):
            dt = infer_cell_dtype(val)
            if dt != "empty":
                sigs[c_idx][dt] += 1
    return sigs


def _dtype_compatibility(sig_a: list[Counter[str]], sig_b: list[Counter[str]]) -> float:
    if len(sig_a) != len(sig_b) or not sig_a:
        return 0.0
    scores: list[float] = []
    for ca, cb in zip(sig_a, sig_b):
        if not ca or not cb:
            scores.append(0.75)  # empty column in one fragment is neutral-positive
            continue
        dom_a = ca.most_common(1)[0][0]
        dom_b = cb.most_common(1)[0][0]
        if dom_a == dom_b:
            scores.append(1.0)
        elif {dom_a, dom_b} <= {"numeric", "currency", "percent"}:
            scores.append(0.7)
        else:
            scores.append(0.0)
    return sum(scores) / len(scores)


def merge_split_table(
    prev_blk: LayoutBlock,
    next_blk: LayoutBlock,
    config: PipelineConfig,
    vlm: VLMAdjudicator | None = None,
) -> tuple[bool, int, int, list[ParsingWarning]]:
    """Verify schema & data types and merge a split table across Page N / Page N+1.

    Drops duplicate header row(s) on Page N+1 when detected; aligns header-less
    rows directly under Page N's header when omitted.
    """
    warnings: list[ParsingWarning] = []
    t1, t2 = prev_blk.table, next_blk.table
    if t1 is None or t2 is None:
        return False, 0, 0, warnings
    if t1.num_cols == 0 or t2.num_cols == 0:
        return False, 0, 0, warnings

    if t1.num_cols != t2.num_cols:
        return False, 0, 0, warnings

    m1 = t1.to_matrix()
    m2 = t2.to_matrix()
    if not m1 or not m2:
        return False, 0, 0, warnings

    # Check whether Page N+1 repeats Page N's header row(s)
    dup_header_rows = 0
    if t1.header_rows > 0 and len(m2) >= t1.header_rows:
        sims = [
            _header_similarity(m1[r], m2[r])
            for r in range(min(t1.header_rows, len(m1), len(m2)))
        ]
        if sims and sum(sims) / len(sims) >= config.table_header_dup_threshold:
            dup_header_rows = min(t1.header_rows, len(m2))

    # Also detect single repeated header row even if t1 has multi-row header
    if dup_header_rows == 0 and t1.header_rows >= 1 and len(m1) >= 1 and len(m2) >= 1:
        if _header_similarity(m1[0], m2[0]) >= config.table_header_dup_threshold:
            dup_header_rows = 1

    # Compare per-column data-type signatures (excluding duplicate header on t2)
    sig1 = _column_dtype_signature(t1, skip_header=True)
    t2_skip_table = TableData(
        cells=[c for c in t2.cells if c.row >= dup_header_rows],
        num_rows=t2.num_rows,
        num_cols=t2.num_cols,
        header_rows=0,
    )
    sig2 = _column_dtype_signature(t2_skip_table, skip_header=False)
    dtype_score = _dtype_compatibility(sig1, sig2)

    vlm_in = 0
    vlm_out = 0
    ambiguous = False
    should_merge = False

    if dup_header_rows > 0 and dtype_score >= 0.45:
        should_merge = True
    elif dtype_score >= config.table_schema_match_threshold:
        should_merge = True
        ambiguous = dup_header_rows == 0 and dtype_score < 0.85
    elif dtype_score >= 0.40:
        # Borderline: consult VLM on compact tail/head table snippets
        if vlm is not None and config.vlm_mode in ("always", "hybrid"):
            decision = vlm.adjudicate_boundary(
                page_n=prev_blk.page,
                tail_blocks=[prev_blk],
                page_next=next_blk.page,
                head_blocks=[next_blk],
            )
            vlm_in += vlm.last_usage.input_chars
            vlm_out += vlm.last_usage.output_chars
            if decision.action == "merge_table" and decision.confidence >= 0.6:
                should_merge = True
                if decision.drop_duplicate_header and dup_header_rows == 0:
                    dup_header_rows = min(t1.header_rows, t2.num_rows)
                ambiguous = decision.confidence < 0.8
        else:
            warnings.append(
                ParsingWarning(
                    kind="ambiguous_table_merge",
                    pages=[prev_blk.page, next_blk.page],
                    block_id=prev_blk.id,
                    message=(
                        f"Ambiguous split table across pages {prev_blk.page}->{next_blk.page} "
                        f"(cols={t1.num_cols}, dtype_score={dtype_score:.2f}); kept separate."
                    ),
                )
            )
            return False, vlm_in, vlm_out, warnings

    if not should_merge:
        return False, vlm_in, vlm_out, warnings

    row_offset = t1.num_rows - dup_header_rows
    new_cells = list(t1.cells)
    for cell in t2.cells:
        if cell.row < dup_header_rows:
            continue
        new_cells.append(
            cell.model_copy(
                update={
                    "row": cell.row + row_offset,
                    "is_header": False,
                }
            )
        )

    t1.cells = new_cells
    t1.num_rows = t1.num_rows + (t2.num_rows - dup_header_rows)
    t1.dropped_duplicate_headers += dup_header_rows
    t1.source_pages = sorted(set(t1.source_pages + t2.source_pages))
    t1.ambiguous_merge = t1.ambiguous_merge or ambiguous

    prev_blk.source_pages = sorted(set(prev_blk.source_pages + next_blk.source_pages))
    prev_blk.merged_from_ids.append(next_blk.id)
    prev_blk.attached_blocks.extend(next_blk.attached_blocks)

    if ambiguous:
        warnings.append(
            ParsingWarning(
                kind="ambiguous_table_merge",
                pages=list(prev_blk.source_pages),
                block_id=prev_blk.id,
                message=(
                    f"Merged split table across pages {prev_blk.page}->{next_blk.page} "
                    f"with moderate certainty (dtype_score={dtype_score:.2f}, "
                    f"dropped_headers={dup_header_rows})."
                ),
            )
        )

    return True, vlm_in, vlm_out, warnings


def _escape_gfm_cell(text: str) -> str:
    return re.sub(r"\s*\n\s*", " ", text).replace("|", "\\|").strip()


def render_table(table: TableData) -> str:
    """Render as HTML <table> if rowspan/colspan/nested headers exist, else valid GFM."""
    if table.num_rows == 0 or table.num_cols == 0:
        return ""

    if table.has_spans_or_nested_headers():
        by_row: dict[int, list[TableCell]] = {}
        for c in table.cells:
            by_row.setdefault(c.row, []).append(c)

        lines: list[str] = ["<table>"]
        hdr_rows = max(0, min(table.header_rows, table.num_rows))
        if hdr_rows > 0:
            lines.append("  <thead>")
            for r in range(hdr_rows):
                lines.append("    <tr>")
                for c in sorted(by_row.get(r, []), key=lambda x: x.col):
                    attrs = []
                    if c.rowspan > 1:
                        attrs.append(f'rowspan="{c.rowspan}"')
                    if c.colspan > 1:
                        attrs.append(f'colspan="{c.colspan}"')
                    attr_str = (" " + " ".join(attrs)) if attrs else ""
                    lines.append(f"      <th{attr_str}>{html.escape(c.text)}</th>")
                lines.append("    </tr>")
            lines.append("  </thead>")

        if hdr_rows < table.num_rows:
            lines.append("  <tbody>")
            for r in range(hdr_rows, table.num_rows):
                lines.append("    <tr>")
                for c in sorted(by_row.get(r, []), key=lambda x: x.col):
                    tag = "th" if c.is_header else "td"
                    attrs = []
                    if c.rowspan > 1:
                        attrs.append(f'rowspan="{c.rowspan}"')
                    if c.colspan > 1:
                        attrs.append(f'colspan="{c.colspan}"')
                    attr_str = (" " + " ".join(attrs)) if attrs else ""
                    lines.append(f"      <{tag}{attr_str}>{html.escape(c.text)}</{tag}>")
                lines.append("    </tr>")
            lines.append("  </tbody>")
        lines.append("</table>")
        return "\n".join(lines)

    # Flat GFM table — preserves empty cells strictly as `|  |`
    matrix = table.to_matrix()
    header = [_escape_gfm_cell(v) for v in matrix[0]]
    sep = ["---" for _ in range(table.num_cols)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in matrix[1:]:
        escaped = [_escape_gfm_cell(v) for v in row]
        lines.append("| " + " | ".join(escaped) + " |")
    return "\n".join(lines)
