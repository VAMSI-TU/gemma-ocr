"""Stage 1: Layout Segmentation & Noise Stripping.

Classifies every block into the exact 12-class taxonomy and strips ``header``,
``footer``, and ``page_number`` blocks into page metadata BEFORE any reading-
order or cross-page stitching occurs (overcoming Challenge 1).
"""

from __future__ import annotations

import re
from collections import Counter
from statistics import median

from docreconstruct.models import (
    LayoutBlock,
    NOISE_LABELS,
    PageDocument,
    PipelineConfig,
    RegionLabel,
)
from docreconstruct.gemma4_client import VLMAdjudicator

_PAGE_NUM_RE = re.compile(
    r"^\s*(?:"
    r"[-–—|]?\s*\d{1,5}\s*[-–—|]?"
    r"|page\s+\d{1,5}(?:\s*(?:of|/)\s*\d{1,5})?"
    r"|p\.\s*\d{1,5}"
    r"|\d{1,5}\s*/\s*\d{1,5}"
    r"|[ivxlcdm]{1,6}"
    r")\s*$",
    re.IGNORECASE,
)

_CAPTION_RE = re.compile(
    r"^\s*(?:figure|fig\.?|table|tbl\.?|exhibit|chart|listing|algorithm)\s+\d+(?:\.\d+)*\s*[:.\-–—]",
    re.IGNORECASE,
)

_FOOTNOTE_START_RE = re.compile(
    r"^\s*(?:[¹²³⁴⁵⁶⁷⁸⁹⁰]+|\*{1,3}|†|‡|§|\[\d+\]|\d+[.)]?\s+[a-zA-Z])"
)

_HEADING_NUMBER_RE = re.compile(
    r"^\s*(?:(?:section|chapter|appendix)\s+[A-Z0-9]+(?:\.\d+)*|\d+(?:\.\d+){0,3}\.?)\s+[A-Z]"
)

_LIST_MARKER_RE = re.compile(r"^\s*(?:[•◦▪‣\-–—\*]|\d+[.)]|[a-zA-Z][.)]|\([a-zA-Z0-9]+\))\s+")


def _normalize_for_repeat(text: str) -> str:
    """Normalize digits and whitespace so running headers/footers match across pages."""
    t = re.sub(r"\d+", "#", text.strip().lower())
    t = re.sub(r"\s+", " ", t)
    return t


def _collect_repeat_signatures(
    pages: list[PageDocument],
    config: PipelineConfig,
) -> tuple[set[str], set[str]]:
    """Find text signatures that repeat across pages in top/bottom bands."""
    if len(pages) < config.repeat_min_pages:
        return set(), set()

    top_counts: Counter[str] = Counter()
    bot_counts: Counter[str] = Counter()
    for page in pages:
        seen_top: set[str] = set()
        seen_bot: set[str] = set()
        for blk in page.blocks:
            text = blk.text.strip()
            if not text or len(text) > 180 or blk.label == RegionLabel.TABLE:
                continue
            nb = blk.bbox.normalized(page.width, page.height)
            sig = _normalize_for_repeat(text)
            if not sig or len(sig) < 2:
                continue
            if nb.y1 <= config.header_band_ratio + 0.04:
                seen_top.add(sig)
            if nb.y0 >= config.footer_band_ratio - 0.04:
                seen_bot.add(sig)
        for s in seen_top:
            top_counts[s] += 1
        for s in seen_bot:
            bot_counts[s] += 1

    min_hits = max(config.repeat_min_pages, int(len(pages) * config.repeat_ratio_threshold + 0.999))
    repeated_headers = {sig for sig, cnt in top_counts.items() if cnt >= min_hits}
    repeated_footers = {sig for sig, cnt in bot_counts.items() if cnt >= min_hits}
    return repeated_headers, repeated_footers


def _infer_body_font_size(pages: list[PageDocument]) -> float | None:
    sizes: list[float] = []
    for p in pages:
        for b in p.blocks:
            if b.font_size is not None and len(b.text.strip()) >= 25:
                sizes.append(b.font_size)
    return median(sizes) if sizes else None


def _is_all_caps_short(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 85 or len(stripped.split()) > 12:
        return False
    letters = [ch for ch in stripped if ch.isalpha()]
    return len(letters) >= 3 and all(ch.isupper() for ch in letters)


def classify_block(
    block: LayoutBlock,
    page: PageDocument,
    repeated_headers: set[str],
    repeated_footers: set[str],
    body_font_size: float | None,
    config: PipelineConfig,
) -> RegionLabel:
    """Classify a single block using geometry, repetition, font, and text cues."""
    text = block.text.strip()
    nb = block.bbox.normalized(page.width, page.height)
    sig = _normalize_for_repeat(text)
    in_top = nb.y1 <= config.header_band_ratio
    in_top_margin = nb.y0 <= config.header_band_ratio and nb.y1 <= config.header_band_ratio + 0.04
    in_bot = nb.y0 >= config.footer_band_ratio
    in_bot_margin = nb.y1 >= config.footer_band_ratio and nb.y0 >= config.footer_band_ratio - 0.04

    # 1. Explicit table/figure remain intact
    if block.table is not None or block.label == RegionLabel.TABLE:
        return RegionLabel.TABLE
    if block.label == RegionLabel.FIGURE:
        return RegionLabel.FIGURE

    # 2. Upstream explicit noise labels remain noise
    if block.label in NOISE_LABELS:
        if block.label == RegionLabel.PAGE_NUMBER or (text and _PAGE_NUM_RE.match(text)):
            return RegionLabel.PAGE_NUMBER
        return block.label

    # 3. Standalone page numbers in header/footer bands
    if text and _PAGE_NUM_RE.match(text) and (in_top_margin or in_bot_margin) and len(text) <= 24:
        return RegionLabel.PAGE_NUMBER

    # 4. Cross-page repeated headers & footers (even if OCR mislabeled them paragraph)
    if sig and in_top_margin and sig in repeated_headers:
        return RegionLabel.HEADER
    if sig and in_bot_margin and sig in repeated_footers:
        return RegionLabel.FOOTER

    # 5. Short single-line top/bottom running text heuristics (e.g. single-page doc)
    if text and in_top and nb.height <= 0.045 and len(text) <= 95:
        if "confidential" in text.lower() or "copyright" in text.lower() or "©" in text:
            return RegionLabel.HEADER
        if block.raw_label and block.raw_label.lower() in {"header", "running_header", "page_header"}:
            return RegionLabel.HEADER
    if text and in_bot and nb.height <= 0.05 and len(text) <= 140:
        if "confidential" in text.lower() or "copyright" in text.lower() or "©" in text or "all rights reserved" in text.lower():
            return RegionLabel.FOOTER
        if re.search(r"page\s+\d+", text, re.IGNORECASE):
            return RegionLabel.FOOTER

    # 6. Respect explicit auxiliary labels from upstream layout detector
    if block.label in (RegionLabel.CAPTION, RegionLabel.FOOTNOTE, RegionLabel.SIDEBAR):
        return block.label

    # 7. Caption cue
    if text and _CAPTION_RE.match(text) and len(text) <= 320:
        return RegionLabel.CAPTION

    # 8. Footnote cue: bottom region + marker or notably smaller font
    if text and nb.y0 >= 0.72 and _FOOTNOTE_START_RE.match(text):
        smaller = (
            body_font_size is not None
            and block.font_size is not None
            and block.font_size <= body_font_size * 0.90
        )
        starts_with_footnote_sym = bool(re.match(r"^\s*(?:[¹²³⁴⁵⁶⁷⁸⁹⁰]+|\*{1,3}|†|‡|§|\[\d+\])", text))
        if starts_with_footnote_sym or (smaller and nb.y0 >= 0.78):
            return RegionLabel.FOOTNOTE

    # 9. Sidebar / margin callout cue (narrow block isolated in left/right margin)
    is_narrow_margin = (
        (nb.x1 <= config.sidebar_margin_ratio + 0.05 or nb.x0 >= 1.0 - config.sidebar_margin_ratio - 0.05)
        and nb.width <= 0.24
        and not in_top
        and not in_bot
    )
    if is_narrow_margin and block.raw_label is None:
        return RegionLabel.SIDEBAR

    # 10. Heading / title detection (prevents missing-period headings from merging!)
    if block.label == RegionLabel.TITLE:
        return RegionLabel.TITLE
    if block.label == RegionLabel.HEADING:
        return RegionLabel.HEADING
    if text and not text.endswith((".", ",", ";")) and len(text) <= 120:
        if body_font_size is not None and block.font_size is not None:
            ratio = block.font_size / body_font_size
            if ratio >= 1.55 and page.page_number == 1 and nb.y0 <= 0.35:
                return RegionLabel.TITLE
            if ratio >= 1.18:
                return RegionLabel.HEADING
        if _HEADING_NUMBER_RE.match(text) and len(text.split()) <= 14:
            return RegionLabel.HEADING
        if _is_all_caps_short(text) and block.bold:
            return RegionLabel.HEADING
        if _is_all_caps_short(text) and nb.height <= 0.05:
            return RegionLabel.HEADING

    # 11. List item cue
    if block.label == RegionLabel.LIST_ITEM or (block.list_marker is not None):
        return RegionLabel.LIST_ITEM
    if text and _LIST_MARKER_RE.match(text) and not in_bot:
        # Guard against "1. Smith et al..." footnote misclassified as list item
        return RegionLabel.LIST_ITEM

    return block.label


def _assign_heading_level(block: LayoutBlock, body_font_size: float | None) -> int:
    if block.heading_level is not None:
        return max(1, min(6, block.heading_level))
    if block.label == RegionLabel.TITLE:
        return 1
    text = block.text.strip()
    m = re.match(r"^\s*(\d+(?:\.\d+)*)\b", text)
    if m:
        depth = m.group(1).count(".") + 1
        return max(2, min(6, depth + 1))
    if body_font_size and block.font_size:
        ratio = block.font_size / body_font_size
        if ratio >= 1.45:
            return 2
        if ratio >= 1.25:
            return 3
        return 4
    return 2


def segment_and_strip_noise(
    pages: list[PageDocument],
    config: PipelineConfig,
    vlm: VLMAdjudicator | None = None,
) -> tuple[list[PageDocument], int, int, int]:
    """Run Stage 1 across pages. Returns (pages, stripped_count, vlm_in, vlm_out)."""
    repeated_headers, repeated_footers = _collect_repeat_signatures(pages, config)
    body_font_size = _infer_body_font_size(pages)

    stripped_total = 0
    vlm_in = 0
    vlm_out = 0

    for page in pages:
        # Optional VLM-first per-page classification (only when vlm_mode == "always")
        vlm_labels: dict[str, tuple[RegionLabel, int | None]] = {}
        if vlm is not None and config.vlm_mode == "always" and page.blocks:
            res = vlm.classify_page_blocks(page.page_number, page.blocks, image_path=page.image_path)
            vlm_in += vlm.last_usage.input_chars
            vlm_out += vlm.last_usage.output_chars
            for item in res:
                vlm_labels[item.block_id] = (item.label, item.heading_level)

        kept: list[LayoutBlock] = []
        page.stripped_headers = []
        page.stripped_footers = []
        page.stripped_page_numbers = []

        for blk in page.blocks:
            # Deterministic cross-page noise check still overrides bad VLM labels
            label = classify_block(
                blk, page, repeated_headers, repeated_footers, body_font_size, config
            )
            if blk.id in vlm_labels and label not in NOISE_LABELS:
                v_lbl, v_hl = vlm_labels[blk.id]
                label = v_lbl
                if v_hl is not None:
                    blk.heading_level = v_hl

            blk.label = label
            if label in (RegionLabel.TITLE, RegionLabel.HEADING):
                blk.heading_level = _assign_heading_level(blk, body_font_size)
            elif label == RegionLabel.LIST_ITEM and blk.list_marker is None:
                m = _LIST_MARKER_RE.match(blk.text)
                if m:
                    blk.list_marker = m.group(0).strip()

            if label == RegionLabel.HEADER:
                page.stripped_headers.append(blk)
                stripped_total += 1
            elif label == RegionLabel.FOOTER:
                page.stripped_footers.append(blk)
                stripped_total += 1
            elif label == RegionLabel.PAGE_NUMBER:
                page.stripped_page_numbers.append(blk)
                stripped_total += 1
            else:
                kept.append(blk)

        page.blocks = kept
        page.metadata["headers"] = [b.text for b in page.stripped_headers]
        page.metadata["footers"] = [b.text for b in page.stripped_footers]
        page.metadata["page_numbers"] = [b.text for b in page.stripped_page_numbers]

    return pages, stripped_total, vlm_in, vlm_out
