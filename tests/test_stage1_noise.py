"""Challenge 1: Headers, Footers, and Page Numbers stripped before stitching."""

from docreconstruct.models import BBox, LayoutBlock, PageDocument, PipelineConfig, RegionLabel
from docreconstruct.pipeline import ReconstructionPipeline


def test_running_header_footer_and_page_num_stripped_before_stitching() -> None:
    pages = [
        PageDocument(
            page_number=1,
            width=612,
            height=792,
            blocks=[
                # Intentionally mislabeled as paragraph by noisy OCR!
                LayoutBlock(
                    id="h1",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="Quarterly Engineering Report 2026",
                    bbox=BBox(x0=50, y0=20, x1=560, y1=45),
                ),
                LayoutBlock(
                    id="p1_body",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="Our new layout-aware pipeline significantly improves recall across",
                    bbox=BBox(x0=50, y0=120, x1=560, y1=650),
                ),
                LayoutBlock(
                    id="f1",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="Acme Corp Confidential — Internal Use Only",
                    bbox=BBox(x0=50, y0=740, x1=450, y1=760),
                ),
                LayoutBlock(
                    id="pn1",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="Page 1 of 3",
                    bbox=BBox(x0=480, y0=740, x1=560, y1=760),
                ),
            ],
        ),
        PageDocument(
            page_number=2,
            width=612,
            height=792,
            blocks=[
                LayoutBlock(
                    id="h2",
                    page=2,
                    label=RegionLabel.PARAGRAPH,
                    text="Quarterly Engineering Report 2026",
                    bbox=BBox(x0=50, y0=20, x1=560, y1=45),
                ),
                LayoutBlock(
                    id="p2_body",
                    page=2,
                    label=RegionLabel.PARAGRAPH,
                    text="multi-column scanned documents with complex tables.",
                    bbox=BBox(x0=50, y0=120, x1=560, y1=260),
                ),
                LayoutBlock(
                    id="f2",
                    page=2,
                    label=RegionLabel.PARAGRAPH,
                    text="Acme Corp Confidential — Internal Use Only",
                    bbox=BBox(x0=50, y0=740, x1=450, y1=760),
                ),
                LayoutBlock(
                    id="pn2",
                    page=2,
                    label=RegionLabel.PARAGRAPH,
                    text="Page 2 of 3",
                    bbox=BBox(x0=480, y0=740, x1=560, y1=760),
                ),
            ],
        ),
    ]

    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)

    # All 6 noise blocks (2 headers + 2 footers + 2 page numbers) stripped into metadata
    assert doc.stats.stripped_noise_blocks == 6
    assert doc.stats.cross_page_paragraph_merges == 1
    assert len(doc.blocks) == 1
    assert doc.blocks[0].text == (
        "Our new layout-aware pipeline significantly improves recall across "
        "multi-column scanned documents with complex tables."
    )
    assert "Quarterly Engineering Report" not in doc.markdown
    assert "Confidential" not in doc.markdown
    assert "Page 1 of 3" not in doc.markdown
    # No <!-- Page 2 --> comment mid-sentence!
    assert "<!-- Page 2 -->" not in doc.markdown
    # Preserved in metadata
    assert doc.page_metadata[1]["headers"] == ["Quarterly Engineering Report 2026"]
    assert doc.page_metadata[2]["page_numbers"] == ["Page 2 of 3"]
