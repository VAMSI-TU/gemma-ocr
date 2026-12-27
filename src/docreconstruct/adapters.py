"""Adapters normalizing pre-extracted OCR/layout JSON into PageDocument objects.

Supports:
- ``generic``: clean canonical schema ``{"pages": [{"page_number": 1, "blocks": [...]}]}``
- ``paddle``: PaddleOCR / PP-Structure JSON output
- ``surya``: Surya layout/OCR JSON output
- ``docling``: Docling document JSON export
- ``cloud_ocr``: Google Document AI / Azure Document Intelligence style JSON
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from docreconstruct.models import (
    BBox,
    LayoutBlock,
    PageDocument,
    RegionLabel,
    TableCell,
    TableData,
    TextSpan,
)

AdapterName = Literal["auto", "generic", "paddle", "surya", "docling", "cloud_ocr"]

_RAW_LABEL_MAP: dict[str, RegionLabel] = {
    "title": RegionLabel.TITLE,
    "doc_title": RegionLabel.TITLE,
    "document_title": RegionLabel.TITLE,
    "heading": RegionLabel.HEADING,
    "section_header": RegionLabel.HEADING,
    "section-header": RegionLabel.HEADING,
    "sectionheader": RegionLabel.HEADING,
    "subtitle": RegionLabel.HEADING,
    "sub_title": RegionLabel.HEADING,
    "header_text": RegionLabel.HEADING,
    "paragraph": RegionLabel.PARAGRAPH,
    "text": RegionLabel.PARAGRAPH,
    "plain text": RegionLabel.PARAGRAPH,
    "plain_text": RegionLabel.PARAGRAPH,
    "body": RegionLabel.PARAGRAPH,
    "list": RegionLabel.LIST_ITEM,
    "list_item": RegionLabel.LIST_ITEM,
    "list-item": RegionLabel.LIST_ITEM,
    "listitem": RegionLabel.LIST_ITEM,
    "bullet": RegionLabel.LIST_ITEM,
    "table": RegionLabel.TABLE,
    "table_grid": RegionLabel.TABLE,
    "figure": RegionLabel.FIGURE,
    "picture": RegionLabel.FIGURE,
    "image": RegionLabel.FIGURE,
    "chart": RegionLabel.FIGURE,
    "figure_title": RegionLabel.CAPTION,
    "table_caption": RegionLabel.CAPTION,
    "caption": RegionLabel.CAPTION,
    "table_footnote": RegionLabel.FOOTNOTE,
    "footnote": RegionLabel.FOOTNOTE,
    "endnote": RegionLabel.FOOTNOTE,
    "sidebar": RegionLabel.SIDEBAR,
    "aside": RegionLabel.SIDEBAR,
    "aside_text": RegionLabel.SIDEBAR,
    "callout": RegionLabel.SIDEBAR,
    "margin": RegionLabel.SIDEBAR,
    "marginalia": RegionLabel.SIDEBAR,
    "header": RegionLabel.HEADER,
    "page_header": RegionLabel.HEADER,
    "page-header": RegionLabel.HEADER,
    "pageheader": RegionLabel.HEADER,
    "running_header": RegionLabel.HEADER,
    "footer": RegionLabel.FOOTER,
    "page_footer": RegionLabel.FOOTER,
    "page-footer": RegionLabel.FOOTER,
    "pagefooter": RegionLabel.FOOTER,
    "running_footer": RegionLabel.FOOTER,
    "page_number": RegionLabel.PAGE_NUMBER,
    "page-number": RegionLabel.PAGE_NUMBER,
    "pagenumber": RegionLabel.PAGE_NUMBER,
    "page_num": RegionLabel.PAGE_NUMBER,
    "number": RegionLabel.PAGE_NUMBER,
    "reference": RegionLabel.PARAGRAPH,
    "equation": RegionLabel.FIGURE,
    "formula": RegionLabel.FIGURE,
}


def map_raw_label(raw_label: str | None) -> RegionLabel | None:
    if not raw_label:
        return None
    key = raw_label.strip().lower()
    return _RAW_LABEL_MAP.get(key)


def _coerce_bbox(raw: Any, default_w: float = 612.0, default_h: float = 792.0) -> BBox:
    if isinstance(raw, BBox):
        return raw
    if isinstance(raw, dict):
        if all(k in raw for k in ("x0", "y0", "x1", "y1")):
            return BBox(x0=float(raw["x0"]), y0=float(raw["y0"]), x1=float(raw["x1"]), y1=float(raw["y1"]))
        if all(k in raw for k in ("l", "t", "r", "b")):
            # DoclingProv bbox (may be BOTTOMLEFT or TOPLEFT)
            y0, y1 = float(raw["t"]), float(raw["b"])
            if str(raw.get("coord_origin", "")).upper() == "BOTTOMLEFT":
                y0, y1 = default_h - float(raw["t"]), default_h - float(raw["b"])
            return BBox(x0=float(raw["l"]), y0=min(y0, y1), x1=float(raw["r"]), y1=max(y0, y1))
        if all(k in raw for k in ("left", "top", "width", "height")):
            x0, y0 = float(raw["left"]), float(raw["top"])
            return BBox(x0=x0, y0=y0, x1=x0 + float(raw["width"]), y1=y0 + float(raw["height"]))
        if "polygon" in raw:
            return _coerce_bbox(raw["polygon"], default_w, default_h)
        if "normalizedVertices" in raw:
            verts = raw["normalizedVertices"]
            xs = [float(v.get("x", 0.0)) * default_w for v in verts]
            ys = [float(v.get("y", 0.0)) * default_h for v in verts]
            return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
        if "vertices" in raw:
            verts = raw["vertices"]
            xs = [float(v.get("x", 0.0)) for v in verts]
            ys = [float(v.get("y", 0.0)) for v in verts]
            return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
    if isinstance(raw, (list, tuple)):
        if len(raw) == 4 and all(isinstance(v, (int, float)) for v in raw):
            return BBox(x0=float(raw[0]), y0=float(raw[1]), x1=float(raw[2]), y1=float(raw[3]))
        if len(raw) >= 4 and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in raw):
            xs = [float(p[0]) for p in raw]
            ys = [float(p[1]) for p in raw]
            return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
        if len(raw) == 8 and all(isinstance(v, (int, float)) for v in raw):
            xs = [float(raw[i]) for i in range(0, 8, 2)]
            ys = [float(raw[i]) for i in range(1, 8, 2)]
            return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
    return BBox(x0=0.0, y0=0.0, x1=default_w, y1=20.0)


def _extract_spans(raw_spans: list[dict[str, Any]], pw: float, ph: float) -> list[TextSpan]:
    spans: list[TextSpan] = []
    for sp in raw_spans:
        if not isinstance(sp, dict):
            continue
        text = str(sp.get("text", ""))
        bbox = _coerce_bbox(sp.get("bbox") or sp.get("polygon"), pw, ph)
        spans.append(
            TextSpan(
                text=text,
                bbox=bbox,
                confidence=float(sp.get("confidence", 1.0)),
                font_size=float(sp["font_size"]) if sp.get("font_size") is not None else None,
                bold=bool(sp.get("bold", False)),
                italic=bool(sp.get("italic", False)),
                occluded=bool(sp.get("occluded", False)),
            )
        )
    return spans


def _extract_table(raw_table: dict[str, Any], page_num: int, pw: float, ph: float) -> TableData:
    cells: list[TableCell] = []
    raw_cells = raw_table.get("cells") or raw_table.get("table_cells") or []
    num_rows = int(raw_table.get("num_rows", 0))
    num_cols = int(raw_table.get("num_cols", 0))
    header_rows = int(raw_table.get("header_rows", 1))
    borderless = bool(raw_table.get("borderless", False))

    if raw_cells:
        for rc in raw_cells:
            r = int(rc.get("row", rc.get("start_row_offset_idx", rc.get("rowIndex", 0))))
            c = int(rc.get("col", rc.get("start_col_offset_idx", rc.get("columnIndex", 0))))
            rs = int(rc.get("rowspan", rc.get("row_span", rc.get("rowSpan", 1))))
            cs = int(rc.get("colspan", rc.get("col_span", rc.get("columnSpan", 1))))
            is_hdr = bool(rc.get("is_header", rc.get("column_header", rc.get("kind") == "columnHeader")))
            text = str(rc.get("text", rc.get("content", "")))
            bbox_raw = rc.get("bbox")
            bbox = _coerce_bbox(bbox_raw, pw, ph) if bbox_raw is not None else None
            cells.append(
                TableCell(
                    text=text,
                    raw_text=text,
                    row=r,
                    col=c,
                    rowspan=max(1, rs),
                    colspan=max(1, cs),
                    is_header=is_hdr,
                    confidence=float(rc.get("confidence", 1.0)),
                    occluded=bool(rc.get("occluded", False)),
                    bbox=bbox,
                )
            )
            num_rows = max(num_rows, r + max(1, rs))
            num_cols = max(num_cols, c + max(1, cs))
    elif "rows" in raw_table and isinstance(raw_table["rows"], list):
        for r_idx, row in enumerate(raw_table["rows"]):
            if not isinstance(row, list):
                continue
            for c_idx, val in enumerate(row):
                if isinstance(val, dict):
                    txt = str(val.get("text", ""))
                    rs = max(1, int(val.get("rowspan", 1)))
                    cs = max(1, int(val.get("colspan", 1)))
                    conf = float(val.get("confidence", 1.0))
                    occ = bool(val.get("occluded", False))
                    is_hdr = bool(val.get("is_header", r_idx < header_rows))
                    bbox = _coerce_bbox(val["bbox"], pw, ph) if "bbox" in val and val["bbox"] is not None else None
                else:
                    txt = str(val)
                    rs, cs, conf, occ = 1, 1, 1.0, False
                    is_hdr = r_idx < header_rows
                    bbox = None
                cells.append(
                    TableCell(
                        text=txt,
                        raw_text=txt,
                        row=r_idx,
                        col=c_idx,
                        rowspan=rs,
                        colspan=cs,
                        is_header=is_hdr,
                        confidence=conf,
                        occluded=occ,
                        bbox=bbox,
                    )
                )
                num_cols = max(num_cols, c_idx + cs)
            num_rows = max(num_rows, r_idx + 1)

    return TableData(
        cells=cells,
        num_rows=num_rows,
        num_cols=num_cols,
        header_rows=header_rows,
        borderless=borderless,
        source_pages=[page_num],
    )


def detect_adapter(payload: dict[str, Any] | list[Any]) -> AdapterName:
    """Heuristically identify which OCR/layout JSON dialect produced payload."""
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            if "layout_blocks" in payload[0] or "text_lines" in payload[0]:
                return "surya"
            if "res" in payload[0] and "type" in payload[0]:
                return "paddle"
            if "blocks" in payload[0]:
                return "generic"
        return "generic"
    if not isinstance(payload, dict):
        return "generic"
    if "schema_name" in payload and "docling" in str(payload.get("schema_name", "")).lower():
        return "docling"
    if "texts" in payload and "pages" in payload and isinstance(payload.get("pages"), dict):
        return "docling"
    if "analyzeResult" in payload or ("pages" in payload and payload.get("pages") and isinstance(payload["pages"][0], dict) and ("paragraphs" in payload["pages"][0] or "layout" in payload["pages"][0])):
        return "cloud_ocr"
    if "results" in payload or ("pages" in payload and payload.get("pages") and isinstance(payload["pages"][0], dict) and ("text_lines" in payload["pages"][0] or "layout_blocks" in payload["pages"][0])):
        return "surya"
    if "pages" in payload and payload.get("pages") and isinstance(payload["pages"][0], dict) and "items" in payload["pages"][0]:
        return "paddle"
    return "generic"


def _load_generic(payload: dict[str, Any] | list[Any]) -> list[PageDocument]:
    raw_pages = payload if isinstance(payload, list) else payload.get("pages", [])
    pages: list[PageDocument] = []
    for idx, rp in enumerate(raw_pages, start=1):
        pnum = int(rp.get("page_number", rp.get("page", idx)))
        pw = float(rp.get("width", 612.0))
        ph = float(rp.get("height", 792.0))
        blocks: list[LayoutBlock] = []
        for b_idx, rb in enumerate(rp.get("blocks", [])):
            raw_lbl = rb.get("label") or rb.get("type")
            mapped = map_raw_label(str(raw_lbl)) if raw_lbl else None
            bbox = _coerce_bbox(rb.get("bbox"), pw, ph)
            text = str(rb.get("text", ""))
            spans = _extract_spans(rb.get("spans", []), pw, ph)
            table = (
                _extract_table(rb["table"], pnum, pw, ph)
                if isinstance(rb.get("table"), dict)
                else None
            )
            blocks.append(
                LayoutBlock(
                    id=str(rb.get("id", f"p{pnum}_b{b_idx}")),
                    page=pnum,
                    label=mapped or RegionLabel.PARAGRAPH,
                    raw_label=str(raw_lbl) if raw_lbl else None,
                    text=text,
                    raw_text=str(rb.get("raw_text", text)),
                    bbox=bbox,
                    confidence=float(rb.get("confidence", 1.0)),
                    font_size=float(rb["font_size"]) if rb.get("font_size") is not None else None,
                    bold=bool(rb.get("bold", False)),
                    italic=bool(rb.get("italic", False)),
                    heading_level=int(rb["heading_level"]) if rb.get("heading_level") is not None else None,
                    list_marker=str(rb["list_marker"]) if rb.get("list_marker") is not None else None,
                    occluded=bool(rb.get("occluded", False)),
                    spans=spans,
                    table=table,
                    metadata=dict(rb.get("metadata", {})),
                )
            )
        pages.append(
            PageDocument(
                page_number=pnum,
                width=pw,
                height=ph,
                image_path=rp.get("image_path"),
                blocks=blocks,
                metadata=dict(rp.get("metadata", {})),
            )
        )
    return sorted(pages, key=lambda p: p.page_number)


def _load_paddle(payload: dict[str, Any] | list[Any]) -> list[PageDocument]:
    """Normalize PaddleOCR / PP-Structure output into PageDocuments."""
    raw_pages = payload if isinstance(payload, list) else payload.get("pages", [])
    # Support single-page flat list of PP-Structure dicts
    if raw_pages and isinstance(raw_pages[0], dict) and "type" in raw_pages[0] and "res" in raw_pages[0]:
        raw_pages = [{"page_number": 1, "items": raw_pages}]

    pages: list[PageDocument] = []
    for idx, rp in enumerate(raw_pages, start=1):
        pnum = int(rp.get("page_number", rp.get("page", idx)))
        pw = float(rp.get("width", 1000.0))
        ph = float(rp.get("height", 1400.0))
        items = rp.get("items") or rp.get("res") or rp.get("blocks") or []
        blocks: list[LayoutBlock] = []
        for b_idx, item in enumerate(items):
            raw_lbl = str(item.get("type", item.get("label", "text")))
            mapped = map_raw_label(raw_lbl) or RegionLabel.PARAGRAPH
            bbox = _coerce_bbox(item.get("bbox"), pw, ph)
            res = item.get("res", [])
            text_parts: list[str] = []
            confs: list[float] = []
            spans: list[TextSpan] = []
            table: TableData | None = None
            if isinstance(res, list):
                for line in res:
                    if isinstance(line, dict):
                        lt = str(line.get("text", ""))
                        lc = float(line.get("confidence", line.get("score", 1.0)))
                        lb = _coerce_bbox(line.get("text_region") or line.get("bbox") or bbox, pw, ph)
                        text_parts.append(lt)
                        confs.append(lc)
                        spans.append(TextSpan(text=lt, bbox=lb, confidence=lc))
            elif isinstance(res, dict) and mapped == RegionLabel.TABLE:
                table = _extract_table(res, pnum, pw, ph)
                if "html" in res and not table.cells:
                    text_parts.append(str(res["html"]))
            text = str(item.get("text", " ".join(text_parts)))
            avg_conf = sum(confs) / len(confs) if confs else float(item.get("confidence", item.get("score", 1.0)))
            blocks.append(
                LayoutBlock(
                    id=f"p{pnum}_paddle_{b_idx}",
                    page=pnum,
                    label=mapped,
                    raw_label=raw_lbl,
                    text=text,
                    raw_text=text,
                    bbox=bbox,
                    confidence=avg_conf,
                    spans=spans,
                    table=table,
                )
            )
        pages.append(
            PageDocument(
                page_number=pnum,
                width=pw,
                height=ph,
                image_path=rp.get("image_path"),
                blocks=blocks,
            )
        )
    return sorted(pages, key=lambda p: p.page_number)


def _load_surya(payload: dict[str, Any] | list[Any]) -> list[PageDocument]:
    """Normalize Surya layout + OCR JSON output."""
    raw_pages = payload if isinstance(payload, list) else payload.get("pages") or payload.get("results") or []
    pages: list[PageDocument] = []
    for idx, rp in enumerate(raw_pages, start=1):
        pnum = int(rp.get("page", rp.get("page_number", idx)))
        img_bbox = rp.get("image_bbox")
        if isinstance(img_bbox, list) and len(img_bbox) == 4:
            pw, ph = float(img_bbox[2]), float(img_bbox[3])
        else:
            pw = float(rp.get("width", 612.0))
            ph = float(rp.get("height", 792.0))
        blocks: list[LayoutBlock] = []
        raw_blocks = rp.get("layout_blocks") or rp.get("bboxes") or rp.get("text_lines") or []
        for b_idx, rb in enumerate(raw_blocks):
            raw_lbl = rb.get("label")
            mapped = map_raw_label(str(raw_lbl)) if raw_lbl else RegionLabel.PARAGRAPH
            bbox = _coerce_bbox(rb.get("bbox") or rb.get("polygon"), pw, ph)
            text = str(rb.get("text", ""))
            conf = float(rb.get("confidence", 1.0))
            blocks.append(
                LayoutBlock(
                    id=f"p{pnum}_surya_{b_idx}",
                    page=pnum,
                    label=mapped,
                    raw_label=str(raw_lbl) if raw_lbl else None,
                    text=text,
                    raw_text=text,
                    bbox=bbox,
                    confidence=conf,
                    table=_extract_table(rb["table"], pnum, pw, ph) if isinstance(rb.get("table"), dict) else None,
                )
            )
        pages.append(
            PageDocument(
                page_number=pnum,
                width=pw,
                height=ph,
                image_path=rp.get("image_path"),
                blocks=blocks,
            )
        )
    return sorted(pages, key=lambda p: p.page_number)


def _load_docling(payload: dict[str, Any]) -> list[PageDocument]:
    """Normalize Docling JSON export into PageDocuments."""
    pages_map: dict[int, PageDocument] = {}
    raw_pages = payload.get("pages", {})
    if isinstance(raw_pages, dict):
        for k, vp in raw_pages.items():
            pnum = int(vp.get("page_no", k))
            sz = vp.get("size", {})
            pages_map[pnum] = PageDocument(
                page_number=pnum,
                width=float(sz.get("width", 612.0)),
                height=float(sz.get("height", 792.0)),
            )

    def _get_page(pnum: int) -> PageDocument:
        if pnum not in pages_map:
            pages_map[pnum] = PageDocument(page_number=pnum)
        return pages_map[pnum]

    for idx, item in enumerate(payload.get("texts", [])):
        prov = (item.get("prov") or [{}])[0]
        pnum = int(prov.get("page_no", 1))
        page = _get_page(pnum)
        raw_lbl = str(item.get("label", "text"))
        mapped = map_raw_label(raw_lbl) or RegionLabel.PARAGRAPH
        bbox = _coerce_bbox(prov.get("bbox", {}), page.width, page.height)
        text = str(item.get("text", item.get("orig", "")))
        page.blocks.append(
            LayoutBlock(
                id=str(item.get("self_ref", f"p{pnum}_docling_t{idx}")),
                page=pnum,
                label=mapped,
                raw_label=raw_lbl,
                text=text,
                raw_text=str(item.get("orig", text)),
                bbox=bbox,
                confidence=float(item.get("confidence", 1.0)),
                heading_level=int(item["level"]) if item.get("level") is not None else None,
            )
        )

    for idx, tbl in enumerate(payload.get("tables", [])):
        prov = (tbl.get("prov") or [{}])[0]
        pnum = int(prov.get("page_no", 1))
        page = _get_page(pnum)
        bbox = _coerce_bbox(prov.get("bbox", {}), page.width, page.height)
        data = tbl.get("data", tbl)
        table = _extract_table(data, pnum, page.width, page.height)
        page.blocks.append(
            LayoutBlock(
                id=str(tbl.get("self_ref", f"p{pnum}_docling_tbl{idx}")),
                page=pnum,
                label=RegionLabel.TABLE,
                raw_label="table",
                text="",
                bbox=bbox,
                table=table,
            )
        )

    return sorted(pages_map.values(), key=lambda p: p.page_number)


def _load_cloud_ocr(payload: dict[str, Any]) -> list[PageDocument]:
    """Normalize Google Document AI / Azure Document Intelligence style JSON."""
    if "analyzeResult" in payload:
        ar = payload["analyzeResult"]
        pages_map: dict[int, PageDocument] = {}
        for rp in ar.get("pages", []):
            pnum = int(rp.get("pageNumber", 1))
            pages_map[pnum] = PageDocument(
                page_number=pnum,
                width=float(rp.get("width", 8.5)),
                height=float(rp.get("height", 11.0)),
            )

        def _get_azure_page(pnum: int) -> PageDocument:
            if pnum not in pages_map:
                pages_map[pnum] = PageDocument(page_number=pnum, width=8.5, height=11.0)
            return pages_map[pnum]

        for idx, para in enumerate(ar.get("paragraphs", [])):
            reg = (para.get("boundingRegions") or [{}])[0]
            pnum = int(reg.get("pageNumber", 1))
            page = _get_azure_page(pnum)
            role = para.get("role")
            mapped = map_raw_label(str(role)) if role else RegionLabel.PARAGRAPH
            bbox = _coerce_bbox(reg.get("polygon", {}), page.width, page.height)
            content = str(para.get("content", ""))
            page.blocks.append(
                LayoutBlock(
                    id=f"p{pnum}_azure_p{idx}",
                    page=pnum,
                    label=mapped,
                    raw_label=str(role) if role else "paragraph",
                    text=content,
                    raw_text=content,
                    bbox=bbox,
                    confidence=float(para.get("confidence", 1.0)),
                )
            )

        for idx, tbl in enumerate(ar.get("tables", [])):
            reg = (tbl.get("boundingRegions") or [{}])[0]
            pnum = int(reg.get("pageNumber", 1))
            page = _get_azure_page(pnum)
            bbox = _coerce_bbox(reg.get("polygon", {}), page.width, page.height)
            table = _extract_table(tbl, pnum, page.width, page.height)
            page.blocks.append(
                LayoutBlock(
                    id=f"p{pnum}_azure_t{idx}",
                    page=pnum,
                    label=RegionLabel.TABLE,
                    raw_label="table",
                    text="",
                    bbox=bbox,
                    table=table,
                )
            )
        return sorted(pages_map.values(), key=lambda p: p.page_number)

    # Google Document AI style
    full_text = str(payload.get("text", ""))

    def _slice_anchor(anchor: dict[str, Any] | None) -> str:
        if not anchor:
            return ""
        segs = anchor.get("textSegments", [])
        parts = []
        for s in segs:
            st = int(s.get("startIndex", 0))
            en = int(s.get("endIndex", 0))
            parts.append(full_text[st:en])
        return "".join(parts).strip()

    pages: list[PageDocument] = []
    for idx, rp in enumerate(payload.get("pages", []), start=1):
        pnum = int(rp.get("pageNumber", idx))
        dim = rp.get("dimension", {})
        pw = float(dim.get("width", 612.0))
        ph = float(dim.get("height", 792.0))
        blocks: list[LayoutBlock] = []
        for b_idx, rb in enumerate(rp.get("blocks", []) or rp.get("paragraphs", [])):
            layout = rb.get("layout", rb)
            text = str(rb.get("text") or _slice_anchor(layout.get("textAnchor")))
            bbox = _coerce_bbox(layout.get("boundingPoly", {}), pw, ph)
            conf = float(layout.get("confidence", 1.0))
            raw_lbl = rb.get("type") or layout.get("type")
            mapped = map_raw_label(str(raw_lbl)) if raw_lbl else RegionLabel.PARAGRAPH
            blocks.append(
                LayoutBlock(
                    id=f"p{pnum}_docai_b{b_idx}",
                    page=pnum,
                    label=mapped,
                    raw_label=str(raw_lbl) if raw_lbl else None,
                    text=text,
                    raw_text=text,
                    bbox=bbox,
                    confidence=conf,
                )
            )
        pages.append(PageDocument(page_number=pnum, width=pw, height=ph, blocks=blocks))
    return sorted(pages, key=lambda p: p.page_number)


def load_pages(
    source: str | Path | dict[str, Any] | list[Any],
    adapter: AdapterName = "auto",
) -> list[PageDocument]:
    """Load and normalize pre-extracted OCR/layout JSON into PageDocuments."""
    if isinstance(source, (str, Path)):
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        payload = source

    chosen = detect_adapter(payload) if adapter == "auto" else adapter
    if chosen == "generic":
        return _load_generic(payload)
    if chosen == "paddle":
        return _load_paddle(payload)
    if chosen == "surya":
        return _load_surya(payload)
    if chosen == "docling":
        if not isinstance(payload, dict):
            raise ValueError("Docling adapter expects a JSON object payload.")
        return _load_docling(payload)
    if chosen == "cloud_ocr":
        if not isinstance(payload, dict):
            raise ValueError("Cloud OCR adapter expects a JSON object payload.")
        return _load_cloud_ocr(payload)
    raise ValueError(f"Unsupported adapter: {chosen!r}")
