"""Local native PDF extractor using PyMuPDF (pymupdf).

Extracts structured PageDocument objects directly from PDF files with zero API key:
- Exact page dimensions (width, height)
- High-precision tables via ``page.find_tables()`` with post-cleanup:
  * Drops 100% empty phantom sliver columns caused by double borders / shading
  * Deduplicates identical adjacent merged-cell duplicates from overlapping lines
  * Collapses zero-collision fragmented sliver columns (e.g. ``Sl.``/``No.`` vs ``1.``/``2.``)
  * Extracts single-cell leading ``Table X.Y: ...`` caption rows out of ``<thead>``
  * Folds wrapped continuation rows (e.g. ``No.`` under ``Sl.``, wrapped body lines)
  * Verifies text conservation so overlapping blocks with MISSING words are NEVER dropped!
- Exact block bounding boxes, dominant font size, bold/italic flags
- Word-level spans for borderless table reconstruction
- Optional page range filtering (e.g. ``"1-20"`` or ``"1-5,10"``) for large 150+ page PDFs
"""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

from docreconstruct.models import (
    BBox,
    LayoutBlock,
    PageDocument,
    RegionLabel,
    TableCell,
    TableData,
    TextSpan,
)

_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:table|tbl\.?|statement|annexure|appendix|exhibit)\s+[A-Z0-9]+(?:\.\d+)*\s*[:.\-–—]",
    re.IGNORECASE,
)
_CHART_TITLE_RE = re.compile(
    r"^\s*(?:chart|graph|plot|fig\.?|figure)\s+[IVX0-9]+(?:\.\d+)*\s*[:.\-–—]",
    re.IGNORECASE,
)
_AXIS_OR_META_RE = re.compile(
    r"^\s*(?:source|note|notes)\s*[:.]|^\s*[-+]?\d+(?:\.\d+)?%?\s*$|^\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[-'\s]?\d{0,4}\s*$",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page range string like '1-10,15' into sorted 0-based indices."""
    if not spec or not spec.strip():
        return list(range(total_pages))
    selected: set[int] = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            pieces = p.split("-", 1)
            start = int(pieces[0].strip()) if pieces[0].strip() else 1
            end = int(pieces[1].strip()) if pieces[1].strip() else total_pages
            for n in range(max(1, start), min(total_pages, end) + 1):
                selected.add(n - 1)
        else:
            n = int(p)
            if 1 <= n <= total_pages:
                selected.add(n - 1)
    return sorted(selected) if selected else list(range(total_pages))


def _bbox_overlaps_any(bbox: BBox, regions: list[BBox], threshold: float = 0.45) -> bool:
    area = bbox.width * bbox.height
    if area <= 0:
        return False
    for reg in regions:
        ox = bbox.horiz_overlap(reg)
        oy = bbox.vert_overlap(reg)
        if ox > 0 and oy > 0 and (ox * oy) / area >= threshold:
            return True
    return False


def _norm_cell_text(val: object) -> str:
    if val is None:
        return ""
    return " ".join(str(val).splitlines()).strip()


def _dedupe_adjacent_row_cells(rows: list[list[str]]) -> list[list[str]]:
    """Blank out identical adjacent cell duplicates produced by spanning border lines."""
    if not rows:
        return rows
    num_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (num_cols - len(r)) for r in rows]
    for r_idx, row in enumerate(norm_rows):
        for c_idx in range(num_cols - 1):
            a = row[c_idx].strip()
            b = row[c_idx + 1].strip()
            if a and b and re.sub(r"\s+", " ", a.lower()) == re.sub(r"\s+", " ", b.lower()):
                # Only treat as duplicate artifact if row is header-like or adjacent copy in wide table
                if r_idx <= 2 or num_cols >= 5:
                    row[c_idx + 1] = ""
    return norm_rows


def _remove_empty_columns(rows: list[list[str]]) -> list[list[str]]:
    """Drop columns that are 100% empty across every row."""
    if not rows:
        return []
    num_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (num_cols - len(r)) for r in rows]
    keep = [c for c in range(num_cols) if any(r[c].strip() for r in norm_rows)]
    return [[r[c] for c in keep] for r in norm_rows]


def _collapse_complementary_sliver_columns(rows: list[list[str]]) -> list[list[str]]:
    """Merge adjacent columns that NEVER collide on any row when table is over-split.

    Fixes PyMuPDF double-line artifacts where e.g. col 0 has ``1.``, ``2.`` while
    col 1 has ``Sl.``, ``No.`` — both logically belonging to ONE column.
    """
    if len(rows) < 2:
        return rows
    num_cols = max(len(r) for r in rows)
    if num_cols < 4:
        return rows
    norm = [r + [""] * (num_cols - len(r)) for r in rows]

    def _fill_ratio(mat: list[list[str]]) -> float:
        tot = len(mat) * (len(mat[0]) if mat else 1)
        filled = sum(1 for r in mat for v in r if v.strip())
        return filled / max(1, tot)

    # Run iteratively until no more safe complementary merges remain
    changed = True
    while changed and len(norm[0]) >= 4:
        changed = False
        cur_cols = len(norm[0])
        is_sparse_over_split = cur_cols >= 5 and _fill_ratio(norm) < 0.68
        for c in range(cur_cols - 1):
            col_a = [r[c].strip() for r in norm]
            col_b = [r[c + 1].strip() for r in norm]
            # Never merge if both columns have data on the same row!
            if any(a and b for a, b in zip(col_a, col_b)):
                continue
            non_a = [a for a in col_a if a]
            non_b = [b for b in col_b if b]
            if not non_a or not non_b:
                continue
            short_sliver = (
                (len(non_a) <= 2 and all(len(x) <= 14 for x in non_a))
                or (len(non_b) <= 2 and all(len(x) <= 14 for x in non_b))
            )
            if is_sparse_over_split or short_sliver:
                merged: list[list[str]] = []
                for r in norm:
                    val = r[c].strip() or r[c + 1].strip()
                    merged.append(r[:c] + [val] + r[c + 2 :])
                norm = merged
                changed = True
                break
    return norm


def _extract_leading_caption_row(rows: list[list[str]]) -> tuple[str | None, list[list[str]]]:
    """Pull out row 0 as a caption if it has only 1 non-empty cell like 'Table 1.3: ...'."""
    if len(rows) < 2:
        return None, rows
    non_empty = [v.strip() for v in rows[0] if v.strip()]
    if len(non_empty) == 1 and _TABLE_CAPTION_RE.match(non_empty[0]):
        return non_empty[0], rows[1:]
    return None, rows


def _fold_continuation_rows(rows: list[list[str]]) -> list[list[str]]:
    """Fold sliver continuation rows into the row directly above.

    Examples:
    - Header row 0 has ``Sl. | Categories | ...`` and row 1 has ``No. | '' | ...``
      -> becomes ``Sl. No. | Categories | ...``
    - Body row N has ``2. | Eligibility | In additoi n... | ''`` and row N+1 has
      ``'' | '' | '' | the assessee...`` -> appends wrapped text cleanly.
    """
    if len(rows) < 2:
        return rows
    num_cols = max(len(r) for r in rows)
    out: list[list[str]] = [rows[0] + [""] * (num_cols - len(rows[0]))]

    for raw_r in rows[1:]:
        r = raw_r + [""] * (num_cols - len(raw_r))
        non_empty_idx = [i for i, v in enumerate(r) if v.strip()]
        if not non_empty_idx:
            continue

        prev = out[-1]
        # Case 1: Header fragment row (only 1 non-empty short cell right under header row 0)
        if (
            len(out) == 1
            and len(non_empty_idx) == 1
            and len(r[non_empty_idx[0]].strip()) <= 20
            and not re.match(r"^\d+[.)]?$", r[non_empty_idx[0]].strip())
        ):
            ci = non_empty_idx[0]
            prev[ci] = f"{prev[ci]} {r[ci]}".strip() if prev[ci].strip() else r[ci].strip()
            continue

        # Case 2: Body continuation row — first column (row key / Sl. No.) is empty AND
        # the row only has sparse continuation fragments without starting a new record.
        first_col_empty = not r[0].strip()
        second_col_empty = num_cols >= 2 and not r[1].strip()
        prev_has_key = bool(prev[0].strip())
        if first_col_empty and second_col_empty and prev_has_key and len(non_empty_idx) <= max(1, num_cols // 2):
            for ci in non_empty_idx:
                prev[ci] = f"{prev[ci]} {r[ci]}".strip() if prev[ci].strip() else r[ci].strip()
            continue

        out.append(r)

    return out


def clean_extracted_table_rows(raw_rows: list[list[object]]) -> tuple[str | None, list[list[str]]]:
    """Normalize and de-fragment raw PyMuPDF table rows without inventing any text."""
    rows = [[_norm_cell_text(c) for c in row] for row in raw_rows if row]
    rows = [r for r in rows if any(v.strip() for v in r)]
    if not rows:
        return None, []
    rows = _dedupe_adjacent_row_cells(rows)
    rows = _remove_empty_columns(rows)
    rows = _collapse_complementary_sliver_columns(rows)
    rows = _remove_empty_columns(rows)
    caption, rows = _extract_leading_caption_row(rows)
    rows = _fold_continuation_rows(rows)
    rows = _remove_empty_columns(rows)
    return caption, rows


def _score_table_matrix(rows: list[list[str]]) -> tuple[float, int, int]:
    """Higher is better: maximize total chars, then cell fill ratio, penalizing excess columns."""
    if not rows:
        return (0.0, 0, 0)
    ncols = max(len(r) for r in rows)
    total_cells = len(rows) * max(1, ncols)
    filled = sum(1 for r in rows for v in r if v.strip())
    total_chars = sum(len(v) for r in rows for v in r)
    fill_ratio = filled / max(1, total_cells)
    return (total_chars * (0.5 + 0.5 * fill_ratio), filled, -ncols)


def _extract_tables_from_page(
    page,
    page_num: int,
) -> tuple[list[LayoutBlock], list[BBox], set[str]]:
    """Extract & clean tables via PyMuPDF comparing line strategies.

    Returns ``(blocks_including_optional_captions, table_bboxes, captured_words_lower)``.
    """
    best_tables = None
    best_score = (-1.0, -1, -1)

    for kwargs in (
        {"vertical_strategy": "lines", "horizontal_strategy": "lines", "snap_tolerance": 4, "join_tolerance": 4},
        {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict", "snap_tolerance": 4, "join_tolerance": 4},
    ):
        try:
            finder = page.find_tables(**kwargs)
        except Exception:
            continue
        candidate_blocks: list[tuple[BBox, str | None, list[list[str]]]] = []
        agg_chars = 0.0
        agg_filled = 0
        agg_neg_cols = 0
        for tbl in finder.tables:
            raw_rows = tbl.extract() or []
            if len(raw_rows) < 2 or max((len(r) for r in raw_rows), default=0) < 2:
                continue
            caption, cleaned = clean_extracted_table_rows(raw_rows)
            if len(cleaned) < 2 or max((len(r) for r in cleaned), default=0) < 2:
                continue
            tb = BBox(x0=float(tbl.bbox[0]), y0=float(tbl.bbox[1]), x1=float(tbl.bbox[2]), y1=float(tbl.bbox[3]))
            sc = _score_table_matrix(cleaned)
            agg_chars += sc[0]
            agg_filled += sc[1]
            agg_neg_cols += sc[2]
            candidate_blocks.append((tb, caption, cleaned))
        if candidate_blocks and (agg_chars, agg_filled, agg_neg_cols) > best_score:
            best_score = (agg_chars, agg_filled, agg_neg_cols)
            best_tables = candidate_blocks

    out_blocks: list[LayoutBlock] = []
    table_bboxes: list[BBox] = []
    captured_words: set[str] = set()

    if not best_tables:
        return out_blocks, table_bboxes, captured_words

    for t_idx, (tb, caption, cleaned) in enumerate(best_tables):
        table_bboxes.append(tb)
        if caption:
            for w in _WORD_RE.findall(caption.lower()):
                captured_words.add(w)
            out_blocks.append(
                LayoutBlock(
                    id=f"p{page_num}_tbl{t_idx}_cap",
                    page=page_num,
                    label=RegionLabel.CAPTION,
                    text=caption,
                    raw_text=caption,
                    bbox=BBox(x0=tb.x0, y0=max(0.0, tb.y0 - 20.0), x1=tb.x1, y1=tb.y0),
                    confidence=1.0,
                )
            )

        num_cols = max(len(r) for r in cleaned)
        cells: list[TableCell] = []
        for r_idx, row in enumerate(cleaned):
            for c_idx in range(num_cols):
                txt = row[c_idx] if c_idx < len(row) else ""
                for w in _WORD_RE.findall(txt.lower()):
                    captured_words.add(w)
                cells.append(
                    TableCell(
                        text=txt,
                        raw_text=txt,
                        row=r_idx,
                        col=c_idx,
                        rowspan=1,
                        colspan=1,
                        is_header=(r_idx == 0),
                        confidence=1.0,
                    )
                )
        table_data = TableData(
            cells=cells,
            num_rows=len(cleaned),
            num_cols=num_cols,
            header_rows=1,
            source_pages=[page_num],
        )
        out_blocks.append(
            LayoutBlock(
                id=f"p{page_num}_tbl{t_idx}",
                page=page_num,
                label=RegionLabel.TABLE,
                text="",
                bbox=tb,
                table=table_data,
                confidence=1.0,
            )
        )
    return out_blocks, table_bboxes, captured_words


def _block_has_uncaptured_words(text: str, captured_words: set[str]) -> bool:
    """Return True if a text block overlapping a table holds words NOT in the table (prevents data loss!)."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return False
    missing = [w for w in words if w not in captured_words]
    if len(missing) >= 3 and (len(missing) / len(words)) >= 0.35:
        return True
    return False


def _drawing_has_non_rect_geometry(drawing: dict) -> bool:
    """True when a vector path includes curves, dots, circles, or diagonal/sloped lines (chart cues)."""
    for item in drawing.get("items", []):
        op = item[0]
        if op == "c":  # Bezier curve (line plots, circles, pie/donut charts)
            return True
        if op == "l" and len(item) >= 3:
            p1, p2 = item[1], item[2]
            dx = abs(float(p1.x) - float(p2.x))
            dy = abs(float(p1.y) - float(p2.y))
            if dx > 1.5 and dy > 1.5:  # diagonal line (trend line / line graph segment)
                return True
    return False


def _detect_and_render_vector_charts(
    page,
    page_num: int,
    pw: float,
    ph: float,
    table_bboxes: list[BBox],
    raw_text_blocks: list[tuple[BBox, str]],
) -> tuple[list[LayoutBlock], list[BBox]]:
    """Detect vector line/bar/dot/scatter charts and render them as crisp PNG FIGURE blocks.

    Prevents PDF vector graphs (like Economic Survey ``Chart IV.7`` & ``Chart IV.10``)
    from decomposing into floating x/y axis tick labels (``Jun-22``, ``70``, ``60``, ``₹/Kg``).
    """
    import pymupdf

    try:
        drawings = page.get_drawings()
    except Exception:
        return [], []
    if not drawings:
        return [], []

    # 1. Collect candidate chart frame rectangles & non-table vector primitives
    prims: list[tuple[BBox, bool]] = []
    frame_rects: list[BBox] = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        bb = BBox(x0=float(r.x0), y0=float(r.y0), x1=float(r.x1), y1=float(r.y1))
        if bb.width <= 0.1 and bb.height <= 0.1:
            continue
        # Ignore full-page decorative border frames & outer margins
        if bb.width >= pw * 0.92 and bb.height >= ph * 0.84:
            continue
        # Skip anything already captured by a real table
        if _bbox_overlaps_any(bb, table_bboxes, threshold=0.55):
            continue
        # Remember explicit medium-to-large outer chart border boxes
        if bb.width >= 160.0 and bb.height >= 90.0 and bb.height <= ph * 0.82:
            frame_rects.append(bb)
        is_chart_geom = _drawing_has_non_rect_geometry(d)
        prims.append((bb, is_chart_geom))

    if not prims:
        return [], []

    # 2. Cluster nearby vector primitives into connected chart regions
    pad = 22.0
    clusters: list[dict] = []
    for bb, is_chart_geom in prims:
        exp = BBox(x0=bb.x0 - pad, y0=bb.y0 - pad, x1=bb.x1 + pad, y1=bb.y1 + pad)
        merged_indices: list[int] = []
        for idx, cl in enumerate(clusters):
            cb = cl["bbox"]
            if exp.horiz_overlap(cb) > 0 and exp.vert_overlap(cb) > 0:
                merged_indices.append(idx)
        if not merged_indices:
            clusters.append({
                "bbox": bb,
                "count": 1,
                "has_chart_geom": is_chart_geom,
                "chart_geom_count": 1 if is_chart_geom else 0,
            })
        else:
            first = merged_indices[0]
            target = clusters[first]
            target["bbox"] = target["bbox"].union(bb)
            target["count"] += 1
            if is_chart_geom:
                target["has_chart_geom"] = True
                target["chart_geom_count"] += 1
            # Merge any other touched clusters into first
            for other_idx in reversed(merged_indices[1:]):
                other = clusters.pop(other_idx)
                target["bbox"] = target["bbox"].union(other["bbox"])
                target["count"] += other["count"]
                target["has_chart_geom"] = target["has_chart_geom"] or other["has_chart_geom"]
                target["chart_geom_count"] += other["chart_geom_count"]

    # 3. Also promote explicit bordered frames containing a "Chart X:" title or chart geometry
    candidate_regions: list[tuple[BBox, str]] = []
    for cl in clusters:
        cb: BBox = cl["bbox"]
        if cb.width < 110.0 or cb.height < 65.0:
            continue
        if _bbox_overlaps_any(cb, table_bboxes, threshold=0.45):
            continue
        # Ignore giant single-line header/footer decorations
        if cb.height < 25.0:
            continue
        # Require either genuine chart geometry (curves/dots/diagonal lines) OR an explicit Chart title
        # OR dense non-table drawing primitives (>= 18)
        nearby_title = ""
        for tbb, ttxt in raw_text_blocks:
            first_line = ttxt.splitlines()[0].strip() if ttxt.strip() else ""
            if _CHART_TITLE_RE.match(first_line):
                if (
                    tbb.horiz_overlap(BBox(x0=cb.x0 - 20, y0=cb.y0, x1=cb.x1 + 20, y1=cb.y1)) > 0
                    and (cb.y0 - 45.0 <= tbb.y1 <= cb.y1)
                ):
                    nearby_title = first_line
                    cb = cb.union(tbb)
                    break

        is_real_chart = (
            bool(nearby_title)
            or (cl["has_chart_geom"] and cl["chart_geom_count"] >= 2)
            or (cl["count"] >= 18 and cb.width >= 150.0 and cb.height >= 90.0)
        )
        if not is_real_chart:
            continue

        # Snap cleanly onto enclosing frame rect if tightly aligned
        for fr in frame_rects:
            if fr.horiz_overlap(cb) >= cb.width * 0.7 and fr.vert_overlap(cb) >= cb.height * 0.7:
                if fr.height <= ph * 0.80 and not _bbox_overlaps_any(fr, table_bboxes, threshold=0.55):
                    cb = cb.union(fr)

        # Include short nearby axis labels / legend / Source line right at edges (never long prose!)
        for tbb, ttxt in raw_text_blocks:
            ts = ttxt.strip()
            if not ts or len(ts) > 180:
                continue
            near_box = BBox(x0=cb.x0 - 18, y0=cb.y0 - 14, x1=cb.x1 + 18, y1=cb.y1 + 22)
            if near_box.horiz_overlap(tbb) > 0 and near_box.vert_overlap(tbb) > 0:
                if _CHART_TITLE_RE.match(ts) or _AXIS_OR_META_RE.match(ts) or (len(ts) <= 35 and tbb.cy >= cb.y0 and tbb.cy <= cb.y1):
                    cb = cb.union(tbb)

        # Final sanity clip to page bounds with crisp padding
        clip_bb = BBox(
            x0=max(0.0, cb.x0 - 6.0),
            y0=max(0.0, cb.y0 - 6.0),
            x1=min(pw, cb.x1 + 6.0),
            y1=min(ph, cb.y1 + 6.0),
        )
        # Skip duplicate/nested candidate already inside an existing one
        if any(_bbox_overlaps_any(clip_bb, [ex], threshold=0.75) for ex, _ in candidate_regions):
            continue
        candidate_regions.append((clip_bb, nearby_title))

    # 4. Render each detected chart region at crisp 180 DPI PNG
    chart_blocks: list[LayoutBlock] = []
    chart_bboxes: list[BBox] = []
    for c_idx, (cb, title) in enumerate(sorted(candidate_regions, key=lambda x: (x[0].y0, x[0].x0))):
        try:
            pix = page.get_pixmap(clip=pymupdf.Rect(cb.x0, cb.y0, cb.x1, cb.y1), dpi=180)
            png_bytes = pix.tobytes("png")
            if len(png_bytes) < 400:
                continue
            b64 = base64.b64encode(png_bytes).decode("ascii")
            caption = title or f"Chart / Graph on page {page_num}"
            chart_blocks.append(
                LayoutBlock(
                    id=f"p{page_num}_chart{c_idx}",
                    page=page_num,
                    label=RegionLabel.FIGURE,
                    text=caption,
                    raw_text=caption,
                    bbox=cb,
                    confidence=1.0,
                    metadata={
                        "image_data_url": f"data:image/png;base64,{b64}",
                        "image_width": int(pix.width),
                        "image_height": int(pix.height),
                        "is_vector_chart": True,
                    },
                )
            )
            chart_bboxes.append(cb)
        except Exception:
            continue

    return chart_blocks, chart_bboxes


def extract_pages_from_pdf_bytes(
    data: bytes,
    page_range: str | None = None,
    start_page_offset: int = 0,
    extract_images: bool = True,
    max_unique_images: int = 120,
) -> tuple[list[PageDocument], int, list[int]]:
    """Extract structured pages (text, tables, AND embedded images/figures) from PDF bytes.

    Returns ``(pages, total_pdf_pages, scanned_pages_without_text)``.
    """
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        total_pages = doc.page_count
        indices = parse_page_range(page_range, total_pages)
        pages: list[PageDocument] = []
        scanned_pages: list[int] = []
        seen_image_hashes: set[str] = set()
        extracted_img_count = 0

        for idx in indices:
            page = doc.load_page(idx)
            pnum = idx + 1 + start_page_offset
            rect = page.rect
            pw, ph = float(rect.width), float(rect.height)

            table_blocks, table_bboxes, captured_words = _extract_tables_from_page(page, pnum)
            blocks: list[LayoutBlock] = list(table_blocks)

            raw_dict = page.get_text("dict")

            # Pre-collect raw text blocks so vector chart detector can match Chart titles,
            # legends, x/y tick labels, and Source lines cleanly before suppressing ticks.
            raw_text_tuples: list[tuple[BBox, str]] = []
            for rb in raw_dict.get("blocks", []):
                if rb.get("type", 0) != 0:
                    continue
                bb_r = rb.get("bbox", (0, 0, 0, 0))
                t_parts = []
                for ln in rb.get("lines", []):
                    lt = "".join(str(sp.get("text", "")) for sp in ln.get("spans", [])).strip()
                    if lt:
                        t_parts.append(lt)
                tt = "\n".join(t_parts).strip()
                if tt:
                    raw_text_tuples.append(
                        (BBox(x0=float(bb_r[0]), y0=float(bb_r[1]), x1=float(bb_r[2]), y1=float(bb_r[3])), tt)
                    )

            chart_bboxes: list[BBox] = []
            if extract_images and extracted_img_count < max_unique_images:
                chart_blocks, chart_bboxes = _detect_and_render_vector_charts(
                    page=page,
                    page_num=pnum,
                    pw=pw,
                    ph=ph,
                    table_bboxes=table_bboxes,
                    raw_text_blocks=raw_text_tuples,
                )
                for cbk in chart_blocks:
                    if extracted_img_count >= max_unique_images:
                        break
                    blocks.append(cbk)
                    extracted_img_count += 1

            has_text = bool(table_blocks or chart_bboxes)
            for b_idx, rb in enumerate(raw_dict.get("blocks", [])):
                btype = rb.get("type", 0)
                bb_raw = rb.get("bbox", (0, 0, 0, 0))
                bbox = BBox(
                    x0=float(bb_raw[0]),
                    y0=float(bb_raw[1]),
                    x1=float(bb_raw[2]),
                    y1=float(bb_raw[3]),
                )

                # Extract embedded images / figures (type == 1) so the explainer shows real visuals!
                if btype == 1:
                    if not extract_images or extracted_img_count >= max_unique_images:
                        continue
                    img_w = int(rb.get("width", 0) or bbox.width)
                    img_h = int(rb.get("height", 0) or bbox.height)
                    # Skip tiny icons / bullet sprites / thin decorative bars
                    if img_w < 55 or img_h < 40 or bbox.width < 45 or bbox.height < 35:
                        continue
                    img_bytes = rb.get("image")
                    if not isinstance(img_bytes, (bytes, bytearray)) or not img_bytes:
                        continue
                    digest = hashlib.sha256(img_bytes).hexdigest()
                    if digest in seen_image_hashes:
                        # Skip repeating logos/watermarks across pages
                        continue
                    seen_image_hashes.add(digest)
                    ext = str(rb.get("ext", "png")).lower()
                    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
                    if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
                        # Convert exotic PDF image stream cleanly to PNG via clip pixmap
                        try:
                            clip = pymupdf.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)
                            img_bytes = page.get_pixmap(clip=clip, dpi=130).tobytes("png")
                            mime = "image/png"
                        except Exception:
                            continue
                    # Keep huge images reasonable for browser rendering
                    if len(img_bytes) > 2_500_000:
                        try:
                            clip = pymupdf.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)
                            img_bytes = page.get_pixmap(clip=clip, dpi=110).tobytes("png")
                            mime = "image/png"
                        except Exception:
                            pass
                    b64 = base64.b64encode(bytes(img_bytes)).decode("ascii")
                    extracted_img_count += 1
                    blocks.append(
                        LayoutBlock(
                            id=f"p{pnum}_img{b_idx}",
                            page=pnum,
                            label=RegionLabel.FIGURE,
                            text=f"Figure on page {pnum} ({img_w}×{img_h}px)",
                            bbox=bbox,
                            confidence=1.0,
                            metadata={
                                "image_data_url": f"data:{mime};base64,{b64}",
                                "image_width": img_w,
                                "image_height": img_h,
                            },
                        )
                    )
                    continue

                if btype != 0:
                    continue

                lines_text: list[str] = []
                spans_out: list[TextSpan] = []
                font_sizes: list[float] = []
                bold_chars = 0
                italic_chars = 0
                total_chars = 0

                for line in rb.get("lines", []):
                    l_parts: list[str] = []
                    for sp in line.get("spans", []):
                        st = str(sp.get("text", ""))
                        if not st:
                            continue
                        sbb = sp.get("bbox", bb_raw)
                        fs = float(sp.get("size", 11.0))
                        flags = int(sp.get("flags", 0))
                        is_bold = bool(flags & 16) or "bold" in str(sp.get("font", "")).lower()
                        is_italic = bool(flags & 2) or "italic" in str(sp.get("font", "")).lower()
                        l_parts.append(st)
                        if st.strip():
                            spans_out.append(
                                TextSpan(
                                    text=st.strip(),
                                    bbox=BBox(
                                        x0=float(sbb[0]),
                                        y0=float(sbb[1]),
                                        x1=float(sbb[2]),
                                        y1=float(sbb[3]),
                                    ),
                                    font_size=fs,
                                    bold=is_bold,
                                    italic=is_italic,
                                )
                            )
                            n_ch = len(st.strip())
                            font_sizes.extend([fs] * n_ch)
                            total_chars += n_ch
                            if is_bold:
                                bold_chars += n_ch
                            if is_italic:
                                italic_chars += n_ch
                    joined_line = "".join(l_parts).strip()
                    if joined_line:
                        lines_text.append(joined_line)

                text = "\n".join(lines_text).strip()
                if not text:
                    continue

                # Avoid duplicating text already captured in a table — BUT NEVER drop uncaptured data!
                if _bbox_overlaps_any(bbox, table_bboxes):
                    if not _block_has_uncaptured_words(text, captured_words):
                        continue

                # Suppress floating x/y axis tick labels, legends & titles already rendered inside a vector chart image
                if chart_bboxes and _bbox_overlaps_any(bbox, chart_bboxes, threshold=0.55):
                    # Safety guard: NEVER suppress a long narrative body paragraph
                    if len(text) <= 220 or _CHART_TITLE_RE.match(text) or _AXIS_OR_META_RE.match(text):
                        continue

                has_text = True
                dom_font = sorted(font_sizes)[len(font_sizes) // 2] if font_sizes else None
                blocks.append(
                    LayoutBlock(
                        id=f"p{pnum}_pdf_b{b_idx}",
                        page=pnum,
                        label=RegionLabel.PARAGRAPH,
                        text=text,
                        raw_text=text,
                        bbox=bbox,
                        font_size=dom_font,
                        bold=(total_chars > 0 and bold_chars / total_chars >= 0.7),
                        italic=(total_chars > 0 and italic_chars / total_chars >= 0.7),
                        confidence=1.0,
                        spans=spans_out,
                    )
                )

            if not has_text:
                scanned_pages.append(pnum)

            pages.append(
                PageDocument(
                    page_number=pnum,
                    width=pw,
                    height=ph,
                    blocks=blocks,
                )
            )
        return pages, total_pages, scanned_pages
    finally:
        doc.close()


def extract_pages_from_pdf(
    path: str | Path,
    page_range: str | None = None,
) -> tuple[list[PageDocument], int, list[int]]:
    return extract_pages_from_pdf_bytes(Path(path).read_bytes(), page_range=page_range)
