"""Tests for multilingual (en/hi/ta/sa/te/kn), Braille, and unique code translation."""

from docreconstruct.translator import (
    LANGUAGES,
    braille_bharati_to_indic,
    braille_en_to_text,
    detect_language,
    indic_to_braille_bharati,
    text_to_braille_en,
    translate_text,
)


class MockGeminiTranslator:
    def translate_texts(self, texts: list[str], source_lang: str, target_lang: str) -> list[str]:
        return [f"[{target_lang}] {t}" for t in texts]


def test_all_requested_languages_present() -> None:
    expected = {
        "en", "hi", "ta", "sa", "te", "kn",
        "braille_en", "braille_bharati",
        "unicode", "morse", "binary", "hex", "base64", "nato",
    }
    assert expected.issubset(set(LANGUAGES.keys()))


def test_english_braille_roundtrip_with_caps_and_digits() -> None:
    src = "Hello 2026."
    br = text_to_braille_en(src)
    assert all(ord(c) >= 0x2800 or c == " " for c in br)
    assert detect_language(br) == "braille_en"
    decoded = braille_en_to_text(br)
    assert decoded == "Hello 2026."


def test_bharati_braille_supports_hindi_sanskrit_tamil_telugu_kannada() -> None:
    samples = {
        "hi": "नमस्ते",
        "sa": "धर्म",
        "ta": "தமிழ்",
        "te": "తెలుగు",
        "kn": "ಕನ್ನಡ",
    }
    for lang, text in samples.items():
        br = indic_to_braille_bharati(text)
        assert any(0x2800 <= ord(c) <= 0x28FF for c in br)
        # Round-trip back to target script contains characters from that exact Unicode block
        back = braille_bharati_to_indic(br, target_lang=lang)
        assert len(back) > 0
        if lang in ("hi", "sa"):
            assert any(0x0900 <= ord(c) <= 0x097F for c in back)
        elif lang == "ta":
            assert any(0x0B80 <= ord(c) <= 0x0BFF for c in back)
        elif lang == "te":
            assert any(0x0C00 <= ord(c) <= 0x0C7F for c in back)
        elif lang == "kn":
            assert any(0x0C80 <= ord(c) <= 0x0CFF for c in back)


def test_unique_codes_roundtrip() -> None:
    for code in ("unicode", "morse", "binary", "hex", "base64", "nato"):
        sample = "SOS 42"
        enc = translate_text(sample, target_lang=code, source_lang="en")
        assert enc.engine == "deterministic"
        dec = translate_text(enc.text, target_lang="en", source_lang=code)
        assert dec.engine == "deterministic"
        assert dec.text.upper() == sample.upper()


def test_natural_language_translation_uses_gemini_client_or_reports_offline() -> None:
    # Offline: gracefully returns unavailable_offline with clear message
    off = translate_text("Hello $100", target_lang="ta", source_lang="en", vlm_client=None)
    assert off.engine == "unavailable_offline"
    assert "Gemma 4" in off.notice

    # With mock Gemini translator: supports all Indic pairs + pivot to Braille
    mock = MockGeminiTranslator()
    tr = translate_text("Hello 95%", target_lang="kn", source_lang="en", vlm_client=mock)
    assert tr.engine == "gemini"
    assert tr.text == "[kn] Hello 95%"
