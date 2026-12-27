"""Multilingual, Blind Language (Braille), and Unique Code Translation Engine.

Supports translating from & to:
- Natural languages (via Gemini API when configured, with strict numeric/currency/marker
  preservation and offline graceful notice):
  - ``en``: English
  - ``hi``: Hindi (हिन्दी - Devanagari)
  - ``ta``: Tamil (தமிழ்)
  - ``sa``: Sanskrit (संस्कृतम् - Devanagari)
  - ``te``: Telugu (తెలుగు)
  - ``kn``: Kannada (ಕನ್ನಡ)
- Blind language (100% deterministic, offline, bi-directional Unicode Braille U+2800..U+28FF):
  - ``braille_en``: English Grade-1 Braille
  - ``braille_bharati``: Bharati Braille (Unified Indian Braille for hi, sa, ta, te, kn)
- Unique codes (100% deterministic, offline, bi-directional):
  - ``unicode``: Unicode code points (``U+0048 U+0069 ...``)
  - ``morse``: International Morse code (ITU)
  - ``binary``: UTF-8 8-bit binary
  - ``hex``: UTF-8 hexadecimal bytes
  - ``base64``: Base64 encoding
  - ``nato``: NATO phonetic alphabet
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from docreconstruct.models import LayoutBlock, ReconstructedDocument, RegionLabel

LangCode = Literal[
    "auto",
    "en",
    "hi",
    "ta",
    "sa",
    "te",
    "kn",
    "braille_en",
    "braille_bharati",
    "unicode",
    "morse",
    "binary",
    "hex",
    "base64",
    "nato",
]


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name: str
    native_name: str
    category: Literal["language", "braille", "code"]
    deterministic: bool


LANGUAGES: dict[str, LanguageSpec] = {
    "en": LanguageSpec("en", "English", "English", "language", False),
    "hi": LanguageSpec("hi", "Hindi", "हिन्दी", "language", False),
    "ta": LanguageSpec("ta", "Tamil", "தமிழ்", "language", False),
    "sa": LanguageSpec("sa", "Sanskrit", "संस्कृतम्", "language", False),
    "te": LanguageSpec("te", "Telugu", "తెలుగు", "language", False),
    "kn": LanguageSpec("kn", "Kannada", "ಕನ್ನಡ", "language", False),
    "braille_en": LanguageSpec("braille_en", "Braille (English Grade-1)", "⠃⠗⠁⠊⠇⠇⠑", "braille", True),
    "braille_bharati": LanguageSpec("braille_bharati", "Braille (Bharati / Indic)", "⠃⠓⠁⠗⠁⠞⠊", "braille", True),
    "unicode": LanguageSpec("unicode", "Unicode Code Points", "U+XXXX", "code", True),
    "morse": LanguageSpec("morse", "Morse Code", "· − ·", "code", True),
    "binary": LanguageSpec("binary", "Binary (UTF-8)", "01001000", "code", True),
    "hex": LanguageSpec("hex", "Hexadecimal (UTF-8)", "48 69", "code", True),
    "base64": LanguageSpec("base64", "Base64", "SGk=", "code", True),
    "nato": LanguageSpec("nato", "NATO Phonetic Code", "Alpha Bravo", "code", True),
}

NATURAL_LANGS: frozenset[str] = frozenset({"en", "hi", "ta", "sa", "te", "kn"})
INDIC_LANGS: frozenset[str] = frozenset({"hi", "ta", "sa", "te", "kn"})
BRAILLE_LANGS: frozenset[str] = frozenset({"braille_en", "braille_bharati"})
CODE_LANGS: frozenset[str] = frozenset({"unicode", "morse", "binary", "hex", "base64", "nato"})


# ---------------------------------------------------------------------------
# English Grade-1 Braille (Unicode U+2800..U+28FF)
# ---------------------------------------------------------------------------
_EN_TO_BRAILLE: dict[str, str] = {
    "a": "⠁", "b": "⠃", "c": "⠉", "d": "⠙", "e": "⠑",
    "f": "⠋", "g": "⠛", "h": "⠓", "i": "⠊", "j": "⠚",
    "k": "⠅", "l": "⠇", "m": "⠍", "n": "⠝", "o": "⠕",
    "p": "⠏", "q": "⠟", "r": "⠗", "s": "⠎", "t": "⠞",
    "u": "⠥", "v": "⠧", "w": "⠺", "x": "⠭", "y": "⠽", "z": "⠵",
    " ": " ", "\n": "\n", "\t": "\t",
    ".": "⠲", ",": "⠂", ";": "⠆", ":": "⠒", "?": "⠦", "!": "⠖",
    "-": "⠤", "'": "⠄", "/": "⠌", "(": "⠶", ")": "⠶",
}
_BRAILLE_NUM_SIGN = "⠼"
_BRAILLE_CAP_SIGN = "⠠"
_DIGIT_TO_BRAILLE_CELL: dict[str, str] = {
    "1": "⠁", "2": "⠃", "3": "⠉", "4": "⠙", "5": "⠑",
    "6": "⠋", "7": "⠛", "8": "⠓", "9": "⠊", "0": "⠚",
}
_BRAILLE_CELL_TO_DIGIT: dict[str, str] = {v: k for k, v in _DIGIT_TO_BRAILLE_CELL.items()}
_BRAILLE_TO_EN: dict[str, str] = {v: k for k, v in _EN_TO_BRAILLE.items() if k not in ("(", ")")}
_BRAILLE_TO_EN["⠶"] = "("  # toggled contextually during decode


def text_to_braille_en(text: str) -> str:
    out: list[str] = []
    in_num = False
    for ch in text:
        if ch.isdigit():
            if not in_num:
                out.append(_BRAILLE_NUM_SIGN)
                in_num = True
            out.append(_DIGIT_TO_BRAILLE_CELL[ch])
        else:
            if in_num and ch not in (".", ","):
                in_num = False
            if ch.isupper():
                out.append(_BRAILLE_CAP_SIGN)
                out.append(_EN_TO_BRAILLE.get(ch.lower(), ch))
            else:
                out.append(_EN_TO_BRAILLE.get(ch, ch))
    return "".join(out)


def braille_en_to_text(text: str) -> str:
    out: list[str] = []
    in_num = False
    cap_next = False
    open_paren = True
    for ch in text:
        if ch == _BRAILLE_NUM_SIGN:
            in_num = True
            continue
        if ch == _BRAILLE_CAP_SIGN:
            cap_next = True
            continue
        if in_num and ch in _BRAILLE_CELL_TO_DIGIT:
            out.append(_BRAILLE_CELL_TO_DIGIT[ch])
            continue
        if in_num and ch in ("⠲", "⠂"):
            out.append("." if ch == "⠲" else ",")
            continue
        in_num = False
        if ch == "⠶":
            out.append("(" if open_paren else ")")
            open_paren = not open_paren
            continue
        decoded = _BRAILLE_TO_EN.get(ch, ch)
        if cap_next and decoded.isalpha():
            decoded = decoded.upper()
            cap_next = False
        elif cap_next:
            cap_next = False
        out.append(decoded)
    return "".join(out)


# ---------------------------------------------------------------------------
# Bharati Braille (Unified Indian Braille for Devanagari, Tamil, Telugu, Kannada)
# Uses Unicode Indic block relative offset mapping (ISCII-aligned offsets 0x01..0x70)
# ---------------------------------------------------------------------------
_SCRIPT_OFFSETS: dict[str, int] = {
    "hi": 0x0900,  # Devanagari
    "sa": 0x0900,  # Devanagari
    "ta": 0x0B80,  # Tamil
    "te": 0x0C00,  # Telugu
    "kn": 0x0C80,  # Kannada
}

# Standard Bharati Braille cell table indexed by ISCII/Unicode Indic relative offset.
_INDIC_OFFSET_TO_BRAILLE: dict[int, str] = {
    # Signs
    0x02: "⠰",  # anusvara
    0x03: "⠠",  # visarga
    0x01: "⠈",  # chandrabindu
    # Independent vowels
    0x05: "⠁",  # a
    0x06: "⠜",  # aa
    0x07: "⠊",  # i
    0x08: "⠔",  # ii
    0x09: "⠥",  # u
    0x0A: "⠳",  # uu
    0x0B: "⠐⠗",  # ri
    0x0E: "⠢",  # short e (ta/te/kn)
    0x0F: "⠑",  # e / ee
    0x10: "⠌",  # ai
    0x12: "⠭",  # short o (ta/te/kn)
    0x13: "⠕",  # o / oo
    0x14: "⠪",  # au
    # Consonants
    0x15: "⠅",  # ka
    0x16: "⠨",  # kha
    0x17: "⠛",  # ga
    0x18: "⠣",  # gha
    0x19: "⠬",  # nga
    0x1A: "⠉",  # ca
    0x1B: "⠡",  # cha
    0x1C: "⠚",  # ja
    0x1D: "⠴",  # jha
    0x1E: "⠒",  # nya
    0x1F: "⠾",  # tta
    0x20: "⠺",  # ttha
    0x21: "⠫",  # dda
    0x22: "⠿",  # ddha
    0x23: "⠼",  # nna
    0x24: "⠞",  # ta
    0x25: "⠹",  # tha
    0x26: "⠙",  # da
    0x27: "⠮",  # dha
    0x28: "⠝",  # na
    0x29: "⠝",  # nnna (ta)
    0x2A: "⠏",  # pa
    0x2B: "⠖",  # pha
    0x2C: "⠃",  # ba
    0x2D: "⠘",  # bha
    0x2E: "⠍",  # ma
    0x2F: "⠽",  # ya
    0x30: "⠗",  # ra
    0x31: "⠻",  # rra
    0x32: "⠇",  # la
    0x33: "⠸",  # lla
    0x34: "⠷",  # llla
    0x35: "⠧",  # va
    0x36: "⠩",  # sha
    0x37: "⠯",  # ssa
    0x38: "⠎",  # sa
    0x39: "⠓",  # ha
    # Dependent vowel signs (matras) -> map cleanly to same vowel cells
    0x3E: "⠜",  # aa
    0x3F: "⠊",  # i
    0x40: "⠔",  # ii
    0x41: "⠥",  # u
    0x42: "⠳",  # uu
    0x43: "⠐⠗",  # ri
    0x46: "⠢",  # short e
    0x47: "⠑",  # e
    0x48: "⠌",  # ai
    0x4A: "⠭",  # short o
    0x4B: "⠕",  # o
    0x4C: "⠪",  # au
    0x4D: "⠈",  # virama / halant
    # Devanagari danda
    0x64: "⠲",
    0x65: "⠲⠲",
}

# Build reverse map preferring canonical independent vowels/consonants (0x05..0x39)
_BRAILLE_TO_INDIC_OFFSET: dict[str, int] = {}
for off, cell in _INDIC_OFFSET_TO_BRAILLE.items():
    if 0x05 <= off <= 0x39 and cell not in _BRAILLE_TO_INDIC_OFFSET:
        _BRAILLE_TO_INDIC_OFFSET[cell] = off
for off, cell in _INDIC_OFFSET_TO_BRAILLE.items():
    if cell not in _BRAILLE_TO_INDIC_OFFSET:
        _BRAILLE_TO_INDIC_OFFSET[cell] = off


def _detect_indic_base(text: str) -> int:
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            return 0x0900
        if 0x0B80 <= cp <= 0x0BFF:
            return 0x0B80
        if 0x0C00 <= cp <= 0x0C7F:
            return 0x0C00
        if 0x0C80 <= cp <= 0x0CFF:
            return 0x0C80
    return 0x0900  # default Devanagari


def indic_to_braille_bharati(text: str) -> str:
    """Convert Devanagari/Hindi/Sanskrit, Tamil, Telugu, or Kannada to Bharati Braille."""
    out: list[str] = []
    in_num = False
    for ch in text:
        cp = ord(ch)
        # Convert Indic digits (offset 0x66..0x6F) or ASCII digits
        digit_val: str | None = None
        if ch.isdigit() and ch.isascii():
            digit_val = ch
        else:
            for base in (0x0900, 0x0B80, 0x0C00, 0x0C80):
                if base + 0x66 <= cp <= base + 0x6F:
                    digit_val = str(cp - (base + 0x66))
                    break
        if digit_val is not None:
            if not in_num:
                out.append(_BRAILLE_NUM_SIGN)
                in_num = True
            out.append(_DIGIT_TO_BRAILLE_CELL[digit_val])
            continue
        in_num = False

        mapped: str | None = None
        for base in (0x0900, 0x0B80, 0x0C00, 0x0C80):
            if base <= cp <= base + 0x7F:
                off = cp - base
                mapped = _INDIC_OFFSET_TO_BRAILLE.get(off)
                break
        if mapped is not None:
            out.append(mapped)
        elif ch in _EN_TO_BRAILLE:
            out.append(_EN_TO_BRAILLE[ch])
        else:
            out.append(ch)
    return "".join(out)


def braille_bharati_to_indic(text: str, target_lang: str = "hi") -> str:
    """Decode Bharati Braille cells into Devanagari (hi/sa), Tamil (ta), Telugu (te), or Kannada (kn)."""
    base = _SCRIPT_OFFSETS.get(target_lang, 0x0900)
    out: list[str] = []
    i = 0
    in_num = False
    n = len(text)
    while i < n:
        ch = text[i]
        # Handle multi-cell sequence first (ri = ⠐⠗, double danda = ⠲⠲)
        if i + 1 < n:
            pair = text[i : i + 2]
            if pair in _BRAILLE_TO_INDIC_OFFSET:
                out.append(chr(base + _BRAILLE_TO_INDIC_OFFSET[pair]))
                i += 2
                continue
        if ch == _BRAILLE_NUM_SIGN:
            # Check if followed by digit cells; otherwise treat as nna (0x23)
            if i + 1 < n and text[i + 1] in _BRAILLE_CELL_TO_DIGIT:
                in_num = True
                i += 1
                continue
            out.append(chr(base + 0x23))
            i += 1
            continue
        if in_num and ch in _BRAILLE_CELL_TO_DIGIT:
            out.append(_BRAILLE_CELL_TO_DIGIT[ch])
            i += 1
            continue
        in_num = False
        if ch in _BRAILLE_TO_INDIC_OFFSET:
            out.append(chr(base + _BRAILLE_TO_INDIC_OFFSET[ch]))
        elif ch in (" ", "\n", "\t"):
            out.append(ch)
        else:
            out.append(_BRAILLE_TO_EN.get(ch, ch))
        i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Unique Codes: Unicode Code Points, Morse, Binary, Hex, Base64, NATO
# ---------------------------------------------------------------------------
_MORSE_MAP: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "!": "-.-.--", "-": "-....-",
    "/": "-..-.", ":": "---...", ";": "-.-.-.", "(": "-.--.", ")": "-.--.-",
    "$": "...-..-", "@": ".--.-.", "'": ".----.",
}
_MORSE_REV: dict[str, str] = {v: k for k, v in _MORSE_MAP.items()}

_NATO_MAP: dict[str, str] = {
    "A": "Alpha", "B": "Bravo", "C": "Charlie", "D": "Delta", "E": "Echo",
    "F": "Foxtrot", "G": "Golf", "H": "Hotel", "I": "India", "J": "Juliett",
    "K": "Kilo", "L": "Lima", "M": "Mike", "N": "November", "O": "Oscar",
    "P": "Papa", "Q": "Quebec", "R": "Romeo", "S": "Sierra", "T": "Tango",
    "U": "Uniform", "V": "Victor", "W": "Whiskey", "X": "X-ray", "Y": "Yankee",
    "Z": "Zulu",
    "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
    "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
}
_NATO_REV: dict[str, str] = {v.lower(): k for k, v in _NATO_MAP.items()}


def encode_code(text: str, code_type: str) -> str:
    if code_type == "unicode":
        return " ".join(f"U+{ord(ch):04X}" for ch in text)
    if code_type == "hex":
        return " ".join(f"{b:02X}" for b in text.encode("utf-8"))
    if code_type == "binary":
        return " ".join(f"{b:08b}" for b in text.encode("utf-8"))
    if code_type == "base64":
        return base64.b64encode(text.encode("utf-8")).decode("ascii")
    if code_type == "morse":
        tokens: list[str] = []
        for ch in text.upper():
            if ch == " ":
                tokens.append("/")
            elif ch == "\n":
                tokens.append("//")
            elif ch in _MORSE_MAP:
                tokens.append(_MORSE_MAP[ch])
            else:
                tokens.append(f"[{ch}]")
        return " ".join(tokens)
    if code_type == "nato":
        words: list[str] = []
        for word in text.split(" "):
            parts = []
            for ch in word:
                up = ch.upper()
                if up in _NATO_MAP:
                    parts.append(_NATO_MAP[up])
                else:
                    parts.append(ch)
            words.append(" ".join(parts))
        return " / ".join(words)
    raise ValueError(f"Unsupported code_type: {code_type}")


def decode_code(text: str, code_type: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    if code_type == "unicode":
        cps = re.findall(r"U\+([0-9A-Fa-f]{4,6})", stripped)
        if not cps:
            return stripped
        return "".join(chr(int(cp, 16)) for cp in cps)
    if code_type == "hex":
        clean = re.sub(r"[^0-9A-Fa-f]", "", stripped)
        if len(clean) % 2 == 1:
            clean = clean[:-1]
        return bytes.fromhex(clean).decode("utf-8", errors="replace")
    if code_type == "binary":
        bits = re.findall(r"[01]{8}", stripped)
        return bytes(int(b, 2) for b in bits).decode("utf-8", errors="replace")
    if code_type == "base64":
        padded = stripped + "=" * ((4 - len(stripped) % 4) % 4)
        return base64.b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")
    if code_type == "morse":
        out: list[str] = []
        for tok in stripped.split():
            if tok == "/":
                out.append(" ")
            elif tok == "//":
                out.append("\n")
            elif tok.startswith("[") and tok.endswith("]") and len(tok) == 3:
                out.append(tok[1])
            else:
                out.append(_MORSE_REV.get(tok, tok))
        return "".join(out)
    if code_type == "nato":
        words_out: list[str] = []
        for group in stripped.split("/"):
            chars = []
            for tok in group.strip().split():
                chars.append(_NATO_REV.get(tok.lower(), tok))
            words_out.append("".join(chars))
        return " ".join(words_out)
    raise ValueError(f"Unsupported code_type: {code_type}")


def detect_language(text: str) -> str:
    """Heuristically detect script, Braille, or unique code format."""
    s = text.strip()
    if not s:
        return "en"
    if re.fullmatch(r"(?:U\+[0-9A-Fa-f]{4,6}\s*)+", s):
        return "unicode"
    if re.fullmatch(r"(?:[01]{8}\s*)+", s):
        return "binary"
    if re.fullmatch(r"(?:[.\-/\s]+)", s) and any(c in s for c in ".-"):
        return "morse"
    if re.fullmatch(r"(?:[0-9A-Fa-f]{2}\s+)+[0-9A-Fa-f]{2}", s):
        return "hex"
    # Check Braille Unicode block U+2800..U+28FF
    braille_chars = sum(1 for c in s if 0x2800 <= ord(c) <= 0x28FF)
    if braille_chars > 0 and braille_chars >= len(s.replace(" ", "")) * 0.4:
        return "braille_en"
    # Indic script ranges
    for ch in s:
        cp = ord(ch)
        if 0x0B80 <= cp <= 0x0BFF:
            return "ta"
        if 0x0C00 <= cp <= 0x0C7F:
            return "te"
        if 0x0C80 <= cp <= 0x0CFF:
            return "kn"
        if 0x0900 <= cp <= 0x097F:
            return "hi"
    return "en"


# ---------------------------------------------------------------------------
# Public Translation API (Text + Full ReconstructedDocument)
# ---------------------------------------------------------------------------
class TranslationResult(BaseModel):
    source_lang: str
    target_lang: str
    text: str
    engine: Literal["deterministic", "gemini", "passthrough", "unavailable_offline"]
    notice: str = ""


class DocumentTranslation(BaseModel):
    source_lang: str
    target_lang: str
    engine: str
    notice: str = ""
    # Keyed distinctly by zone so UI keeps Header / Context / Tables / Footer colors aligned!
    page_headers: dict[int, list[str]] = Field(default_factory=dict)
    page_footers: dict[int, list[str]] = Field(default_factory=dict)
    page_numbers: dict[int, list[str]] = Field(default_factory=dict)
    block_texts: dict[str, str] = Field(default_factory=dict)
    table_cells: dict[str, list[list[str]]] = Field(default_factory=dict)
    attached_texts: dict[str, str] = Field(default_factory=dict)


def translate_text(
    text: str,
    target_lang: str,
    source_lang: str = "auto",
    vlm_client: Any | None = None,
) -> TranslationResult:
    """Translate text between en/hi/ta/sa/te/kn, Braille, and unique codes."""
    if not text.strip():
        return TranslationResult(
            source_lang=source_lang if source_lang != "auto" else "en",
            target_lang=target_lang,
            text=text,
            engine="passthrough",
        )

    src = detect_language(text) if source_lang == "auto" else source_lang
    tgt = target_lang
    if src == tgt:
        return TranslationResult(source_lang=src, target_lang=tgt, text=text, engine="passthrough")

    # Step 1: Decode source to intermediate plain text if source is Braille or a unique code
    intermediate = text
    src_decoded = False
    if src in CODE_LANGS:
        intermediate = decode_code(text, src)
        src_decoded = True
        src = detect_language(intermediate)
    elif src == "braille_en":
        intermediate = braille_en_to_text(text)
        src_decoded = True
        src = "en"
    elif src == "braille_bharati":
        indic_tgt = tgt if tgt in INDIC_LANGS else "hi"
        intermediate = braille_bharati_to_indic(text, target_lang=indic_tgt)
        src_decoded = True
        src = indic_tgt

    # Step 2: If target is already satisfied by decoding step
    if tgt == src and src_decoded:
        return TranslationResult(
            source_lang=source_lang if source_lang != "auto" else "braille",
            target_lang=tgt,
            text=intermediate,
            engine="deterministic",
        )

    # Step 3: Natural language translation (needed if src != tgt and tgt is natural,
    # or if braille_bharati needs Indic pivot from English, etc.)
    needs_nat_lang = False
    nat_target = tgt
    if tgt in NATURAL_LANGS and src != tgt:
        needs_nat_lang = True
        nat_target = tgt
    elif tgt == "braille_bharati" and src == "en":
        needs_nat_lang = True
        nat_target = "hi"
    elif tgt == "braille_en" and src in INDIC_LANGS:
        needs_nat_lang = True
        nat_target = "en"

    engine: Literal["deterministic", "gemini", "passthrough", "unavailable_offline"] = "deterministic"
    notice = ""
    working = intermediate

    if needs_nat_lang:
        if vlm_client is not None and hasattr(vlm_client, "translate_texts"):
            translated_list = vlm_client.translate_texts([working], src, nat_target)
            if translated_list:
                working = translated_list[0]
                engine = "gemini"
        elif tgt in CODE_LANGS or tgt in BRAILLE_LANGS:
            # Direct deterministic encoding of the original script without Gemini
            working = intermediate
            engine = "deterministic"
            notice = (
                f"Direct deterministic conversion applied. Start Gemma 4 (Ollama) for "
                f"semantic {src}->{nat_target} translation prior to encoding."
            )
        else:
            return TranslationResult(
                source_lang=src,
                target_lang=tgt,
                text=intermediate,
                engine="unavailable_offline",
                notice=(
                    f"Natural-language translation ({LANGUAGES.get(src, LanguageSpec(src, src, src, 'language', False)).name} "
                    f"-> {LANGUAGES.get(tgt, LanguageSpec(tgt, tgt, tgt, 'language', False)).name}) requires "
                    f"Gemma 4 (Ollama: `ollama serve` + `ollama signin`, or `OLLAMA_API_KEY`). Braille and unique codes work 100% offline."
                ),
            )

    # Step 4: Encode target if target is Braille or unique code
    if tgt in CODE_LANGS:
        encoded = encode_code(working, tgt)
        return TranslationResult(source_lang=src, target_lang=tgt, text=encoded, engine=engine, notice=notice)
    if tgt == "braille_en":
        return TranslationResult(
            source_lang=src,
            target_lang=tgt,
            text=text_to_braille_en(working),
            engine=engine,
            notice=notice,
        )
    if tgt == "braille_bharati":
        return TranslationResult(
            source_lang=src,
            target_lang=tgt,
            text=indic_to_braille_bharati(working),
            engine=engine,
            notice=notice,
        )

    return TranslationResult(source_lang=src, target_lang=tgt, text=working, engine=engine, notice=notice)


def translate_document(
    doc: ReconstructedDocument,
    target_lang: str,
    source_lang: str = "auto",
    vlm_client: Any | None = None,
) -> DocumentTranslation:
    """Translate every zone of a ReconstructedDocument while preserving strict separation.

    Headers, footers, page numbers, body blocks, tables (cell-by-cell), and footnotes/captions
    are translated in dedicated slots so columns, numbers, and [ILLEGIBLE] markers never drift.
    """
    # Collect all strings for a single batched Gemini call when natural-language translation is active
    items: list[tuple[str, str]] = []
    for pnum, meta in doc.page_metadata.items():
        for i, h in enumerate(meta.get("headers", [])):
            items.append((f"hdr:{pnum}:{i}", h))
        for i, f in enumerate(meta.get("footers", [])):
            items.append((f"ftr:{pnum}:{i}", f))
        for i, pn in enumerate(meta.get("page_numbers", [])):
            items.append((f"pgn:{pnum}:{i}", pn))

    for blk in doc.blocks:
        if blk.label == RegionLabel.TABLE and blk.table is not None:
            matrix = blk.table.to_matrix()
            for r_idx, row in enumerate(matrix):
                for c_idx, cell in enumerate(row):
                    items.append((f"tbl:{blk.id}:{r_idx}:{c_idx}", cell))
        else:
            items.append((f"blk:{blk.id}", blk.text))
        for a_idx, att in enumerate(blk.attached_blocks):
            items.append((f"att:{blk.id}:{a_idx}", att.text))

    # Determine if batched Gemini call can handle all items at once
    sample_text = " ".join(v for _, v in items[:5])
    src = detect_language(sample_text) if source_lang == "auto" else source_lang

    translated_map: dict[str, str] = {}
    engine = "deterministic"
    notice = ""

    if target_lang in NATURAL_LANGS and src != target_lang and src not in CODE_LANGS and src not in BRAILLE_LANGS:
        if vlm_client is not None and hasattr(vlm_client, "translate_texts"):
            raw_list = [v for _, v in items]
            out_list = vlm_client.translate_texts(raw_list, src, target_lang)
            for (k, _), tr in zip(items, out_list):
                translated_map[k] = tr
            engine = "gemini"
        else:
            for k, v in items:
                translated_map[k] = v
            engine = "unavailable_offline"
            notice = (
                f"Document translation ({src} -> {target_lang}) requires Gemma 4 (Ollama). "
                "Showing original text. Try Braille (English / Bharati) or Unique Codes for instant offline conversion."
            )
    else:
        for k, v in items:
            # Never encode [ILLEGIBLE] into meaningless Morse/Braille confusion if empty
            if not v:
                translated_map[k] = ""
                continue
            res = translate_text(v, target_lang=target_lang, source_lang=src, vlm_client=vlm_client)
            translated_map[k] = res.text
            if res.engine == "gemini":
                engine = "gemini"
            if res.notice and not notice:
                notice = res.notice

    # Rebuild zone-separated structure
    out = DocumentTranslation(
        source_lang=src,
        target_lang=target_lang,
        engine=engine,
        notice=notice,
    )
    for pnum, meta in doc.page_metadata.items():
        out.page_headers[pnum] = [translated_map.get(f"hdr:{pnum}:{i}", h) for i, h in enumerate(meta.get("headers", []))]
        out.page_footers[pnum] = [translated_map.get(f"ftr:{pnum}:{i}", f) for i, f in enumerate(meta.get("footers", []))]
        out.page_numbers[pnum] = [translated_map.get(f"pgn:{pnum}:{i}", pn) for i, pn in enumerate(meta.get("page_numbers", []))]

    for blk in doc.blocks:
        if blk.label == RegionLabel.TABLE and blk.table is not None:
            matrix = blk.table.to_matrix()
            out.table_cells[blk.id] = [
                [translated_map.get(f"tbl:{blk.id}:{r}:{c}", cell) for c, cell in enumerate(row)]
                for r, row in enumerate(matrix)
            ]
        else:
            out.block_texts[blk.id] = translated_map.get(f"blk:{blk.id}", blk.text)
        for a_idx, att in enumerate(blk.attached_blocks):
            out.attached_texts[f"{blk.id}:{a_idx}"] = translated_map.get(f"att:{blk.id}:{a_idx}", att.text)

    return out
