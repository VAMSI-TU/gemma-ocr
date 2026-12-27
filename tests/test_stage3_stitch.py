"""Challenges 3 & 4: Cross-page stitching, de-hyphenation, real hyphens, heading guard."""

from docreconstruct.models import BBox, LayoutBlock, PageDocument, PipelineConfig, RegionLabel
from docreconstruct.pipeline import ReconstructionPipeline


def _two_page(prev_text: str, next_text: str, prev_label: RegionLabel = RegionLabel.PARAGRAPH, next_label: RegionLabel = RegionLabel.PARAGRAPH) -> list[PageDocument]:
    return [
        PageDocument(
            page_number=1,
            width=612,
            height=792,
            blocks=[
                LayoutBlock(
                    id="b1",
                    page=1,
                    label=prev_label,
                    text=prev_text,
                    bbox=BBox(x0=50, y0=600, x1=550, y1=680),
                )
            ],
        ),
        PageDocument(
            page_number=2,
            width=612,
            height=792,
            blocks=[
                LayoutBlock(
                    id="b2",
                    page=2,
                    label=next_label,
                    text=next_text,
                    bbox=BBox(x0=50, y0=120, x1=550, y1=200),
                )
            ],
        ),
    ]


def test_dehyphenate_split_word_across_pages() -> None:
    pages = _two_page("The proposed algo-", "rithm runs in linear time.")
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_paragraph_merges == 1
    assert doc.stats.dehyphenations_joined == 1
    assert doc.blocks[0].text == "The proposed algorithm runs in linear time."


def test_preserve_intentional_compound_hyphens() -> None:
    pages1 = _two_page("We evaluated an end-to-", "end pipeline on scans.")
    doc1 = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages1)
    assert doc1.stats.cross_page_paragraph_merges == 1
    assert doc1.stats.compound_hyphens_preserved == 1
    assert doc1.blocks[0].text == "We evaluated an end-to-end pipeline on scans."

    pages2 = _two_page("The encoder relies on self-", "attention layers.")
    doc2 = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages2)
    assert doc2.blocks[0].text == "The encoder relies on self-attention layers."


def test_heading_without_period_never_merges() -> None:
    pages = _two_page("1.2 Experimental Setup", "our dataset contains 500 PDFs.", prev_label=RegionLabel.HEADING)
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_paragraph_merges == 0
    assert len(doc.blocks) == 2


def test_sentence_with_terminal_punctuation_does_not_merge() -> None:
    pages = _two_page("This sentence is complete.", "next paragraph begins here.")
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_paragraph_merges == 0
    assert len(doc.blocks) == 2


def test_list_item_continuation_merges_with_lowercase_paragraph() -> None:
    pages = _two_page(
        "- First, strip headers, footers, and",
        "page numbers before stitching.",
        prev_label=RegionLabel.LIST_ITEM,
        next_label=RegionLabel.PARAGRAPH,
    )
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_paragraph_merges == 1
    assert doc.blocks[0].text == "- First, strip headers, footers, and page numbers before stitching."


def test_unclosed_parenthesis_merges_across_pages() -> None:
    pages = _two_page("Values were normalized (using z-score", "scaling across batches).")
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_paragraph_merges == 1
    assert doc.blocks[0].text == "Values were normalized (using z-score scaling across batches)."


def test_ambiguous_uppercase_without_vlm_emits_warning_and_stays_separate() -> None:
    pages = _two_page("The report highlights three main findings", "Revenue grew by 12% in Q4.")
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_paragraph_merges == 0
    assert any(w.kind == "ambiguous_cross_page_join" for w in doc.warnings)
    assert "## Parsing Warnings" in doc.markdown
