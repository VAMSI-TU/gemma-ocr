"""Stage 5: Strict Anti-Hallucination & Verbatim Grounding Guardrail.

Prevents VLM hallucinations, autofilled table cells, altered numbers/currencies/dates,
and paraphrased sentences (overcoming Challenge 7):
- Enforces ``[ILLEGIBLE]`` for occluded/unreadable/very-low-confidence blocks & cells.
- Enforces ``[UNCERTAIN: <best guess>]`` for low-confidence OCR spans/cells.
- Audits any VLM-proposed text against source OCR text; rejects paraphrases or
  numeric mutations, reverts to verbatim OCR text, and emits ``ParsingWarning``.
"""

from __future__ import annotations

import re
from collections import Counter

from docreconstruct.models import (
    LayoutBlock,
    ParsingWarning,
    PipelineConfig,
    RegionLabel,
)

# Extract exact critical values: currencies, percentages, dates, and numbers (with optional units)
_CRITICAL_VALUE_RE = re.compile(
    r"(?:"
    r"[\$€£¥₹]\s*\d+(?:,\d{3})*(?:\.\d+)?"
    r"|\d+(?:,\d{3})*(?:\.\d+)?\s*%"
    r"|\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r"|\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:ms|s|kg|g|mg|km|m|cm|mm|GB|MB|KB|TB|USD|EUR|GBP|INR))?"
    r")"
)

_TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)


def extract_critical_values(text: str) -> Counter[str]:
    """Return normalized multiset of numbers, currencies, percentages, dates, and units."""
    vals = [re.sub(r"\s+", "", m.group(0)) for m in _CRITICAL_VALUE_RE.finditer(text)]
    return Counter(vals)


def _approved_tokens_from_dehyphenations(block: LayoutBlock) -> set[str]:
    approved: set[str] = set()
    for _, _, out_tok in block.dehyphenations:
        for t in _TOKEN_RE.findall(out_tok.lower()):
            approved.add(t)
    return approved


def verify_vlm_text_against_source(
    source_text: str,
    proposed_text: str,
    approved_extra_tokens: set[str] | None = None,
) -> tuple[bool, str]:
    """Verify proposed VLM text is strictly grounded in ``source_text``.

    Returns ``(is_valid, reason)``.
    """
    src_vals = extract_critical_values(source_text)
    prop_vals = extract_critical_values(proposed_text)
    if src_vals != prop_vals:
        return False, f"critical_value_mismatch(source={dict(src_vals)}, proposed={dict(prop_vals)})"

    src_tokens = Counter(t.lower() for t in _TOKEN_RE.findall(source_text))
    prop_tokens = Counter(t.lower() for t in _TOKEN_RE.findall(proposed_text))

    # Empty cell autofill detection
    if not src_tokens and prop_tokens:
        if proposed_text.strip() in {"[ILLEGIBLE]"}:
            return True, "illegible_marker"
        return False, "autofilled_empty_source"

    extra = prop_tokens - src_tokens
    if approved_extra_tokens:
        for tok in list(extra.keys()):
            if tok in approved_extra_tokens:
                del extra[tok]

    # Disallow invented tokens (allow only the exact word tokens from source/de-hyphenation)
    if extra:
        return False, f"invented_or_paraphrased_tokens({list(extra.keys())[:5]})"

    # Disallow silently dropping substantive words
    missing = src_tokens - prop_tokens
    if approved_extra_tokens:
        # Remove halves of approved de-hyphenated tokens
        joined_str = "".join(approved_extra_tokens)
        for tok in list(missing.keys()):
            if tok in joined_str:
                del missing[tok]
    if missing:
        return False, f"dropped_source_tokens({list(missing.keys())[:5]})"

    return True, "verbatim_ok"


def _apply_confidence_marker(
    text: str,
    confidence: float,
    occluded: bool,
    config: PipelineConfig,
) -> tuple[str, str | None]:
    """Apply [ILLEGIBLE] / [UNCERTAIN: ...] markers strictly per thresholds."""
    stripped = text.strip()
    if stripped == "[ILLEGIBLE]":
        return "[ILLEGIBLE]", "illegible"
    if occluded or (confidence < config.illegible_confidence):
        return "[ILLEGIBLE]", "illegible"
    if confidence < config.uncertain_confidence and stripped:
        if not stripped.startswith("[UNCERTAIN:"):
            return f"[UNCERTAIN: {stripped}]", "uncertain"
        return stripped, "uncertain"
    return text, None


def enforce_grounding(
    blocks: list[LayoutBlock],
    config: PipelineConfig,
) -> tuple[list[ParsingWarning], int, int, int]:
    """Run Stage 5 over all reconstructed blocks (including attached blocks & tables).

    Returns ``(warnings, hallucinations_blocked, illegible_count, uncertain_count)``.
    """
    warnings: list[ParsingWarning] = []
    hallucinations_blocked = 0
    illegible_count = 0
    uncertain_count = 0

    def _audit_block(blk: LayoutBlock) -> None:
        nonlocal hallucinations_blocked, illegible_count, uncertain_count

        # 1. Verify VLM-proposed text against raw OCR text if present
        if blk.vlm_proposed_text is not None and config.strict_verbatim:
            source_ref = blk.raw_text if blk.raw_text is not None else blk.text
            ok, reason = verify_vlm_text_against_source(
                source_ref,
                blk.vlm_proposed_text,
                approved_extra_tokens=_approved_tokens_from_dehyphenations(blk),
            )
            if ok:
                blk.text = blk.vlm_proposed_text
                blk.vlm_verified = True
            else:
                hallucinations_blocked += 1
                warnings.append(
                    ParsingWarning(
                        kind="vlm_hallucination_blocked",
                        pages=list(blk.source_pages),
                        block_id=blk.id,
                        message=f"Rejected VLM rewrite on block {blk.id}: {reason}. Reverted to verbatim OCR.",
                    )
                )
                blk.vlm_verified = False

        # 2. Audit table cells individually
        if blk.label == RegionLabel.TABLE and blk.table is not None:
            for cell in blk.table.cells:
                # Guard against VLM autofilling a cell with no OCR source text
                if cell.raw_text is not None and config.strict_verbatim:
                    if cell.text != cell.raw_text:
                        ok, reason = verify_vlm_text_against_source(cell.raw_text, cell.text)
                        if not ok:
                            hallucinations_blocked += 1
                            warnings.append(
                                ParsingWarning(
                                    kind="vlm_hallucination_blocked",
                                    pages=list(blk.source_pages),
                                    block_id=blk.id,
                                    message=(
                                        f"Blocked hallucinated table cell ({cell.row},{cell.col}) "
                                        f"'{cell.text}' vs raw '{cell.raw_text}': {reason}."
                                    ),
                                )
                            )
                            cell.text = cell.raw_text if cell.raw_text.strip() else ""

                marked, kind = _apply_confidence_marker(
                    cell.text, cell.confidence, cell.occluded, config
                )
                if kind == "illegible":
                    cell.text = marked
                    illegible_count += 1
                    warnings.append(
                        ParsingWarning(
                            kind="illegible",
                            pages=list(blk.source_pages),
                            block_id=blk.id,
                            message=f"Illegible table cell at row {cell.row}, col {cell.col}.",
                        )
                    )
                elif kind == "uncertain":
                    cell.text = marked
                    uncertain_count += 1
                    warnings.append(
                        ParsingWarning(
                            kind="uncertain",
                            pages=list(blk.source_pages),
                            block_id=blk.id,
                            message=f"Low-confidence table cell at row {cell.row}, col {cell.col}: {marked}.",
                        )
                    )
        else:
            # 3. Audit non-table text block
            marked, kind = _apply_confidence_marker(
                blk.text, blk.confidence, blk.occluded, config
            )
            if kind == "illegible":
                blk.text = marked
                illegible_count += 1
                warnings.append(
                    ParsingWarning(
                        kind="illegible",
                        pages=list(blk.source_pages),
                        block_id=blk.id,
                        message=f"Illegible {blk.label.value} block {blk.id}.",
                    )
                )
            elif kind == "uncertain":
                blk.text = marked
                uncertain_count += 1
                warnings.append(
                    ParsingWarning(
                        kind="uncertain",
                        pages=list(blk.source_pages),
                        block_id=blk.id,
                        message=f"Low-confidence {blk.label.value} block {blk.id}: {marked[:80]}.",
                    )
                )

        # Recurse into attached captions/footnotes
        for att in blk.attached_blocks:
            _audit_block(att)

    for b in blocks:
        _audit_block(b)

    return warnings, hallucinations_blocked, illegible_count, uncertain_count
