"""Stage 3: Cross-Page Paragraph & Sentence Stitching + Conservative De-hyphenation.

Implements strict 3-condition cross-page merge gating (overcoming Challenges 2, 3, and 4):
1. Last main-flow block of Page N must be ``paragraph`` or ``list_item``
   (never heading, title, caption, footnote, sidebar, table, or figure).
2. It must lack terminal sentence punctuation (``.``, ``!``, ``?``, ``:``) OR end with
   an explicit continuation cue (trailing hyphen, comma, semicolon, conjunction, or
   unclosed parenthesis/bracket/quote).
3. First main-flow block of Page N+1 must be ``paragraph`` starting in lowercase or
   directly continuing the syntactic/semantic thought of Page N.

Also applies conservative de-hyphenation so ``algo-`` + ``rithm`` joins to ``algorithm``
while intentional compound hyphens (``end-to-end``, ``self-attention``) are preserved.
"""

from __future__ import annotations

import re

from docreconstruct.models import (
    LayoutBlock,
    MERGEABLE_SOURCE_LABELS,
    ParsingWarning,
    PipelineConfig,
    RegionLabel,
)
from docreconstruct.gemma4_client import VLMAdjudicator

_CONTINUATION_WORDS: frozenset[str] = frozenset(
    {
        "and", "or", "but", "nor", "yet", "so", "for",
        "that", "which", "who", "whom", "whose", "where", "when", "while", "because", "although", "though", "unless", "until", "since",
        "of", "in", "on", "at", "to", "from", "with", "by", "as", "into", "onto", "upon", "about", "across", "after", "before", "between", "during", "through", "under", "over", "without", "within", "toward", "towards", "against", "among",
        "the", "a", "an", "this", "these", "those", "its", "their", "our", "your", "his", "her", "such", "each", "every", "both", "neither", "either",
        "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "not", "also", "very", "more", "most", "less", "than", "then",
    }
)

# Intentional compound prefixes that keep their hyphen across line/page breaks.
_COMPOUND_PREFIXES: frozenset[str] = frozenset(
    {
        "self", "end", "multi", "cross", "well", "non", "pre", "post", "co", "re",
        "real", "long", "short", "high", "low", "open", "full", "half", "semi",
        "sub", "inter", "intra", "meta", "auto", "anti", "pro", "bio", "geo",
        "micro", "macro", "pseudo", "quasi", "ultra", "extra", "over", "under",
        "state", "up", "large", "small", "single", "double", "zero", "one", "two",
        "few", "many", "first", "second", "third", "context", "layout", "token",
        "fine", "zero-shot", "out-of", "end-to", "day-to", "step-by", "word-by",
        "column-by", "page-by", "row-by", "side-by", "part-of", "state-of",
        "up-to", "off-the", "in-the", "on-the", "all-in", "back-to", "face-to",
    }
)

_KNOWN_COMPOUND_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("end-to", "end"),
        ("end", "to-end"),
        ("self", "attention"),
        ("self", "supervised"),
        ("cross", "page"),
        ("cross", "attention"),
        ("multi", "column"),
        ("multi", "head"),
        ("multi", "level"),
        ("multi", "page"),
        ("multi", "modal"),
        ("well", "known"),
        ("real", "time"),
        ("long", "term"),
        ("short", "term"),
        ("high", "precision"),
        ("high", "level"),
        ("low", "level"),
        ("low", "confidence"),
        ("fine", "tuned"),
        ("fine", "tuning"),
        ("pre", "trained"),
        ("pre", "extracted"),
        ("post", "processing"),
        ("open", "source"),
        ("full", "width"),
        ("zero", "shot"),
        ("few", "shot"),
        ("non", "trivial"),
        ("non", "merged"),
        ("non", "hyphenated"),
        ("state-of-the", "art"),
        ("up-to", "date"),
        ("co", "operate"),
        ("re", "evaluate"),
        ("re", "read"),
        ("layout", "aware"),
        ("vision", "language"),
        ("anti", "hallucination"),
        ("whitespace", "separated"),
        ("border", "less"),
        ("rule", "based"),
        ("data", "driven"),
        ("x", "axis"),
        ("y", "axis"),
        ("t", "cell"),
        ("a", "b"),
    }
)

# High-confidence split-word joins for common OCR/academic vocabulary (plus general morphological rules).
_KNOWN_SPLIT_WORDS: frozenset[str] = frozenset(
    {
        "algorithm", "algorithms", "algorithmic",
        "architecture", "architectures", "attention", "accuracy", "analysis", "application",
        "boundary", "boundaries", "benchmark",
        "classification", "classified", "column", "columns", "component", "components",
        "confidence", "configuration", "consistency", "continuity", "continuation", "coordinate", "coordinates",
        "dehyphenation", "demonstrates", "description", "detection", "deterministic", "document", "documents",
        "efficiency", "evaluation", "execution", "extraction", "extracted",
        "formatting", "footnote", "footnotes", "framework",
        "generation", "geometry", "grounding",
        "hallucination", "hallucinations", "hierarchical", "hyphenation", "hyphenated",
        "identification", "implementation", "implementations", "incomplete", "independent", "information",
        "integration", "interpretation", "introduction",
        "latency", "limitations",
        "markdown", "metadata", "methodology", "multipage",
        "normalization", "normalized",
        "optimization", "orchestration", "overlapping",
        "paragraph", "paragraphs", "parameters", "parsing", "performance", "pipeline", "precision",
        "processing", "punctuation",
        "recognition", "reconstruction", "reconstructed", "references", "regression", "representation", "resolution",
        "segmentation", "semantic", "sentence", "sentences", "separate", "separated", "similarity", "structure", "structures", "structurally", "syntactic",
        "temperature", "threshold", "tokenization", "transformer", "transformers", "transformation",
        "uncertainty", "understanding", "unrelated",
        "validation", "verbatim", "verification", "vocabulary",
    }
)

_COMMON_WORD_SUFFIXES: tuple[str, ...] = (
    "tion", "sion", "ment", "ness", "ity", "ical", "ious", "eous", "able", "ible",
    "ance", "ence", "ism", "ist", "ize", "ise", "ify", "ate", "ary", "ory",
    "ing", "ers", "ors", "thm", "thms", "ture", "graph", "line", "ward", "wise",
)

_HEADING_START_RE = re.compile(
    r"^(?:(?:section|chapter|appendix)\s+[A-Z0-9]+|\d+(?:\.\d+)+\s+[A-Z]|table\s+\d+|figure\s+\d+|fig\.\s+\d+)",
    re.IGNORECASE,
)

_NEW_LIST_START_RE = re.compile(r"^\s*(?:[•◦▪‣\*]|[-–—]\s+|\d+[.)]\s+|[a-zA-Z][.)]\s+)")


def has_unclosed_delimiter(text: str) -> bool:
    if text.count("(") > text.count(")"):
        return True
    if text.count("[") > text.count("]"):
        return True
    if text.count('"') % 2 == 1:
        return True
    if text.count("“") > text.count("”"):
        return True
    return False


def has_terminal_punctuation(text: str) -> bool:
    stripped = text.rstrip()
    if not stripped:
        return True
    # Strip trailing closing quotes/parens to inspect underlying punctuation
    trimmed = stripped.rstrip("\"'”’)]")
    if not trimmed:
        return True
    return trimmed[-1] in ".!?:…"


def ends_with_page_break_hyphen(text: str) -> tuple[str, str] | None:
    """Return (prefix_before_word, left_token) if text ends with a break hyphen."""
    stripped = text.rstrip()
    if not stripped or not stripped.endswith(("-", "\u00ad")):
        return None
    if stripped.endswith(("--", " -", "–", "—")):
        return None
    m = re.search(r"([A-Za-z][A-Za-z0-9-]*)[-\u00ad]$", stripped)
    if not m:
        return None
    return stripped[: m.start()], m.group(1)


def _should_dehyphenate(
    left_token: str,
    right_token: str,
    context: str,
    vlm: VLMAdjudicator | None = None,
    config: PipelineConfig | None = None,
) -> tuple[bool, bool, str]:
    """Decide whether to remove the hyphen between left_token and right_token.

    Returns ``(join_without_hyphen, is_uncertain, reason)``.
    """
    l_low = left_token.lower()
    r_low = right_token.lower()
    combined = l_low + r_low

    # Digits/acronyms/proper-noun compounds always keep hyphen (e.g. 2025-2026, Indo-European)
    if any(ch.isdigit() for ch in left_token) or any(ch.isdigit() for ch in right_token):
        return False, False, "numeric_or_code_compound"
    if right_token and right_token[0].isupper():
        return False, False, "proper_noun_compound"
    if len(left_token) == 1 or len(right_token) == 1:
        return False, False, "single_char_compound"

    # Explicit compound pair check (handles chained compounds like end-to- + end)
    if (l_low, r_low) in _KNOWN_COMPOUND_PAIRS:
        return False, False, "known_compound_pair"
    if "-" in l_low:
        # e.g., state-of-the- + art -> preserve hyphen
        if l_low in _COMPOUND_PREFIXES or l_low.endswith(("-to", "-of", "-by", "-in", "-on", "-the")):
            return False, False, "multi_part_compound"

    # Known non-hyphenated dictionary word
    if combined in _KNOWN_SPLIT_WORDS:
        return True, False, "known_split_word"

    # Check common compound prefixes (preserve hyphen conservatively unless clearly a known split word)
    if l_low in _COMPOUND_PREFIXES:
        return False, False, "compound_prefix"

    # Optional VLM adjudication for genuinely ambiguous pairs
    if vlm is not None and config is not None and config.vlm_mode in ("always", "hybrid"):
        decision = vlm.adjudicate_dehyphenation(left_token, right_token, context)
        return decision, False, "vlm_adjudication"

    # Morphological heuristic: right side looks like a word-fragment suffix (not a standalone root)
    if (
        len(left_token) >= 2
        and len(right_token) >= 3
        and r_low.endswith(_COMMON_WORD_SUFFIXES)
        and r_low not in {
            "attention", "learning", "processing", "parsing", "testing", "training",
            "tuning", "source", "term", "time", "width", "level", "page", "column",
            "precision", "line", "graph", "supervised", "extracted", "separated",
        }
    ):
        return True, True, "morphological_suffix_heuristic"

    # Ambiguous unknown pair: preserve hyphen conservatively and mark uncertain
    return False, True, "ambiguous_preserve_hyphen"


def _evaluate_stitch_pair(
    prev_blk: LayoutBlock,
    next_blk: LayoutBlock,
    config: PipelineConfig,
    vlm: VLMAdjudicator | None,
) -> tuple[bool, bool, str, bool | None, int, int]:
    """Evaluate strict 3-condition cross-page merge gate.

    Returns ``(should_merge, is_ambiguous, reason, dehyphen_override, vlm_in, vlm_out)``.
    """
    vlm_in = 0
    vlm_out = 0

    # Condition 1: last block of Page N must be paragraph or list_item
    if prev_blk.label not in MERGEABLE_SOURCE_LABELS:
        return False, False, f"prev_label_not_mergeable:{prev_blk.label.value}", None, 0, 0

    # Condition 3 (hard guard): next block of Page N+1 must be paragraph
    # (never heading, title, table, figure, caption, footnote, sidebar, or a new list item)
    if next_blk.label != RegionLabel.PARAGRAPH:
        return False, False, f"next_label_not_paragraph:{next_blk.label.value}", None, 0, 0

    prev_text = prev_blk.text.rstrip()
    next_text = next_blk.text.lstrip()
    if not prev_text or not next_text:
        return False, False, "empty_block", None, 0, 0

    # Guard: next block starts like a heading or new bullet item even if mislabeled paragraph
    if _HEADING_START_RE.match(next_text) or _NEW_LIST_START_RE.match(next_text):
        return False, False, "next_looks_like_heading_or_list", None, 0, 0

    # Condition 2: lacks terminal punctuation OR has explicit continuation cue
    hyphen_match = ends_with_page_break_hyphen(prev_text)
    unclosed = has_unclosed_delimiter(prev_text)
    ends_comma_or_semi = prev_text.endswith((",", ";"))
    last_word_m = re.search(r"([A-Za-z]+)\s*$", prev_text)
    ends_with_conj = bool(last_word_m and last_word_m.group(1).lower() in _CONTINUATION_WORDS)
    no_terminal = not has_terminal_punctuation(prev_text)

    cond2 = bool(hyphen_match or unclosed or ends_comma_or_semi or ends_with_conj or no_terminal)
    if not cond2:
        return False, False, "prev_has_terminal_punctuation", None, 0, 0

    # Check Condition 3 continuation cues
    first_alpha = next((ch for ch in next_text if ch.isalpha()), "")
    starts_lowercase = first_alpha.islower() if first_alpha else False
    starts_closing_delim = next_text[0] in ")]},;."
    starts_continuation_word = bool(
        re.match(r"^(?:and|or|but|which|that|who|where|when|while|because|however|therefore|thus|including|such\s+as|as\s+well)\b", next_text, re.IGNORECASE)
    )

    # Strong deterministic merge signals
    if hyphen_match and starts_lowercase:
        return True, False, "hyphen_lowercase_continuation", None, 0, 0
    if unclosed and (starts_lowercase or starts_closing_delim):
        return True, False, "unclosed_delimiter_continuation", None, 0, 0
    if no_terminal and (starts_lowercase or starts_continuation_word):
        return True, False, "incomplete_sentence_lowercase_continuation", None, 0, 0
    if (ends_comma_or_semi or ends_with_conj) and (starts_lowercase or starts_continuation_word):
        return True, False, "explicit_cue_continuation", None, 0, 0

    # Short ALL-CAPS or Title Case without period is almost certainly a heading missed by Stage 1
    if len(prev_text) <= 75 and not prev_text.endswith((",", ";", "-")) and prev_text.istitle():
        return False, False, "prev_looks_like_title_case_heading", None, 0, 0

    # Ambiguous boundary: Page N lacks terminal punctuation, but Page N+1 starts uppercase
    if vlm is not None and config.vlm_mode in ("always", "hybrid"):
        decision = vlm.adjudicate_boundary(
            page_n=prev_blk.page,
            tail_blocks=[prev_blk],
            page_next=next_blk.page,
            head_blocks=[next_blk],
        )
        vlm_in += vlm.last_usage.input_chars
        vlm_out += vlm.last_usage.output_chars
        if decision.action == "merge_paragraph" and decision.confidence >= 0.6:
            return True, decision.confidence < 0.8, f"vlm:{decision.reason}", decision.dehyphenate, vlm_in, vlm_out
        return False, False, f"vlm_keep_separate:{decision.reason}", None, vlm_in, vlm_out

    # Without VLM, if uppercase start on Page N+1 without hyphen/comma/unclosed delimiter,
    # flag as ambiguous cross-page join and avoid a false-positive merge.
    if hyphen_match or unclosed or ends_comma_or_semi or ends_with_conj:
        return True, True, "cue_with_uppercase_start", None, 0, 0
    return False, True, "ambiguous_uppercase_start", None, 0, 0


def join_text_verbatim(
    prev_text: str,
    next_text: str,
    vlm: VLMAdjudicator | None = None,
    config: PipelineConfig | None = None,
    dehyphen_override: bool | None = None,
) -> tuple[str, list[tuple[str, str, str]], bool, bool, bool]:
    """Join two texts verbatim while handling trailing hyphenation conservatively.

    Returns ``(joined, dehyphenations, was_joined, was_preserved, is_uncertain)``.
    """
    p = prev_text.rstrip()
    n = next_text.lstrip()
    hm = ends_with_page_break_hyphen(p)
    if hm:
        prefix, left_token = hm
        rm = re.match(r"^([A-Za-z0-9-]+)(.*)$", n, re.DOTALL)
        if rm:
            right_token, rest = rm.group(1), rm.group(2)
            if dehyphen_override is not None:
                join_no_hyphen, is_uncertain, reason = dehyphen_override, False, "vlm_override"
            else:
                ctx = f"{p[-80:]} {n[:80]}"
                join_no_hyphen, is_uncertain, reason = _should_dehyphenate(
                    left_token, right_token, ctx, vlm=vlm, config=config
                )
            if join_no_hyphen:
                # Remove soft/trailing hyphen verbatim without altering any other chars
                joined = f"{prefix}{left_token}{right_token}{rest}"
                return joined, [(left_token + "-", right_token, left_token + right_token)], True, False, is_uncertain
            else:
                joined = f"{prefix}{left_token}-{right_token}{rest}"
                return joined, [(left_token + "-", right_token, f"{left_token}-{right_token}")], False, True, is_uncertain

    # Non-hyphen join: single space only, zero paraphrasing or grammar smoothing
    return f"{p} {n}", [], False, False, False


def dehyphenate_within_block(
    block: LayoutBlock,
    vlm: VLMAdjudicator | None = None,
    config: PipelineConfig | None = None,
) -> tuple[int, int, list[ParsingWarning]]:
    """De-hyphenate intra-block line breaks (e.g. ``algo-\\nrithm`` -> ``algorithm``)."""
    warnings: list[ParsingWarning] = []
    if "\n" not in block.text:
        return 0, 0, warnings

    joined_count = 0
    preserved_count = 0
    lines = block.text.splitlines()
    if len(lines) <= 1:
        return 0, 0, warnings

    acc = lines[0]
    for nxt in lines[1:]:
        acc_merged, deh, was_j, was_p, is_unc = join_text_verbatim(
            acc, nxt, vlm=vlm, config=config
        )
        acc = acc_merged
        block.dehyphenations.extend(deh)
        if was_j:
            joined_count += 1
        if was_p:
            preserved_count += 1
        if is_unc and deh:
            l_tok, r_tok, out_tok = deh[-1]
            warnings.append(
                ParsingWarning(
                    kind="uncertain_dehyphenation",
                    pages=list(block.source_pages),
                    block_id=block.id,
                    message=f"Uncertain de-hyphenation '{l_tok}' + '{r_tok}' -> '{out_tok}'.",
                )
            )
    block.text = acc
    return joined_count, preserved_count, warnings


def stitch_cross_page_boundary(
    prev_blk: LayoutBlock,
    next_blk: LayoutBlock,
    config: PipelineConfig,
    vlm: VLMAdjudicator | None = None,
) -> tuple[bool, int, int, int, int, list[ParsingWarning]]:
    """Attempt to stitch ``prev_blk`` (tail of Page N) and ``next_blk`` (head of Page N+1).

    Mutates ``prev_blk`` when merged.
    Returns ``(merged, joined_cnt, preserved_cnt, vlm_in, vlm_out, warnings)``.
    """
    warnings: list[ParsingWarning] = []
    should_merge, is_ambig, reason, deh_override, vlm_in, vlm_out = _evaluate_stitch_pair(
        prev_blk, next_blk, config, vlm
    )

    if not should_merge:
        if is_ambig:
            warnings.append(
                ParsingWarning(
                    kind="ambiguous_cross_page_join",
                    pages=[prev_blk.page, next_blk.page],
                    block_id=prev_blk.id,
                    message=(
                        f"Kept blocks separate across pages {prev_blk.page}->{next_blk.page} "
                        f"due to ambiguity ({reason})."
                    ),
                )
            )
        return False, 0, 0, vlm_in, vlm_out, warnings

    joined_text, deh, was_j, was_p, is_unc = join_text_verbatim(
        prev_blk.text, next_blk.text, vlm=vlm, config=config, dehyphen_override=deh_override
    )
    prev_blk.text = joined_text
    if prev_blk.raw_text is not None and next_blk.raw_text is not None:
        prev_blk.raw_text = f"{prev_blk.raw_text.rstrip()} {next_blk.raw_text.lstrip()}"
    prev_blk.source_pages = sorted(set(prev_blk.source_pages + next_blk.source_pages))
    prev_blk.merged_from_ids.append(next_blk.id)
    prev_blk.dehyphenations.extend(deh)
    prev_blk.confidence = min(prev_blk.confidence, next_blk.confidence)
    prev_blk.occluded = prev_blk.occluded or next_blk.occluded
    prev_blk.attached_blocks.extend(next_blk.attached_blocks)

    if is_ambig:
        warnings.append(
            ParsingWarning(
                kind="ambiguous_cross_page_join",
                pages=list(prev_blk.source_pages),
                block_id=prev_blk.id,
                message=f"Merged blocks across pages {prev_blk.page}->{next_blk.page} with low certainty ({reason}).",
            )
        )
    if is_unc and deh:
        l_tok, r_tok, out_tok = deh[-1]
        warnings.append(
            ParsingWarning(
                kind="uncertain_dehyphenation",
                pages=list(prev_blk.source_pages),
                block_id=prev_blk.id,
                message=f"Uncertain cross-page de-hyphenation '{l_tok}' + '{r_tok}' -> '{out_tok}'.",
            )
        )

    return True, int(was_j), int(was_p), vlm_in, vlm_out, warnings
