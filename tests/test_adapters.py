"""Tests for PaddleOCR, Surya, Docling, Cloud OCR, and Generic adapters."""

from docreconstruct.adapters import detect_adapter, load_pages
from docreconstruct.models import RegionLabel


def test_paddle_adapter() -> None:
    payload = {
        "pages": [
            {
                "page_number": 1,
                "width": 1000,
                "height": 1400,
                "items": [
                    {
                        "type": "title",
                        "bbox": [100, 100, 900, 160],
                        "res": [{"text": "Paddle Report", "confidence": 0.99, "text_region": [[100, 100], [900, 100], [900, 160], [100, 160]]}],
                    },
                    {
                        "type": "text",
                        "bbox": [100, 200, 900, 300],
                        "res": [{"text": "Body text.", "confidence": 0.95, "text_region": [[100, 200], [900, 200], [900, 300], [100, 300]]}],
                    },
                ],
            }
        ]
    }
    assert detect_adapter(payload) == "paddle"
    pages = load_pages(payload)
    assert len(pages) == 1
    assert pages[0].blocks[0].label == RegionLabel.TITLE
    assert pages[0].blocks[1].text == "Body text."


def test_surya_adapter() -> None:
    payload = {
        "results": [
            {
                "page": 1,
                "image_bbox": [0, 0, 800, 1000],
                "layout_blocks": [
                    {"label": "Section-header", "bbox": [50, 80, 600, 120], "text": "Intro", "confidence": 0.98},
                    {"label": "Text", "bbox": [50, 150, 700, 260], "text": "Surya body.", "confidence": 0.97},
                ],
            }
        ]
    }
    assert detect_adapter(payload) == "surya"
    pages = load_pages(payload)
    assert pages[0].blocks[0].label == RegionLabel.HEADING
    assert pages[0].blocks[1].text == "Surya body."


def test_docling_adapter() -> None:
    payload = {
        "schema_name": "DoclingDocument",
        "pages": {"1": {"page_no": 1, "size": {"width": 612, "height": 792}}},
        "texts": [
            {
                "self_ref": "#/texts/0",
                "label": "section_header",
                "level": 2,
                "text": "Methods",
                "prov": [{"page_no": 1, "bbox": {"l": 50, "t": 700, "r": 300, "b": 670, "coord_origin": "BOTTOMLEFT"}}],
            }
        ],
        "tables": [],
    }
    assert detect_adapter(payload) == "docling"
    pages = load_pages(payload)
    assert pages[0].blocks[0].label == RegionLabel.HEADING
    assert pages[0].blocks[0].bbox.y0 == 92.0


def test_cloud_ocr_azure_adapter() -> None:
    payload = {
        "analyzeResult": {
            "pages": [{"pageNumber": 1, "width": 8.5, "height": 11.0}],
            "paragraphs": [
                {
                    "role": "pageHeader",
                    "content": "Running Header",
                    "boundingRegions": [{"pageNumber": 1, "polygon": [0.5, 0.2, 8.0, 0.2, 8.0, 0.5, 0.5, 0.5]}],
                },
                {
                    "content": "Azure paragraph text.",
                    "boundingRegions": [{"pageNumber": 1, "polygon": [0.5, 1.5, 8.0, 1.5, 8.0, 2.5, 0.5, 2.5]}],
                },
            ],
            "tables": [],
        }
    }
    assert detect_adapter(payload) == "cloud_ocr"
    pages = load_pages(payload)
    assert pages[0].blocks[0].label == RegionLabel.HEADER
    assert pages[0].blocks[1].text == "Azure paragraph text."
