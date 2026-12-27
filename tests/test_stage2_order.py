"""Challenge 2: Multi-column reading order + footnote/caption/sidebar isolation."""

from docreconstruct.models import BBox, LayoutBlock, PageDocument, PipelineConfig, RegionLabel
from docreconstruct.pipeline import ReconstructionPipeline


def test_two_column_reading_order_with_spanning_title() -> None:
    page = PageDocument(
        page_number=1,
        width=600,
        height=800,
        blocks=[
            LayoutBlock(
                id="title",
                page=1,
                label=RegionLabel.TITLE,
                text="Document Parsing Study",
                bbox=BBox(x0=60, y0=50, x1=540, y1=95),
                font_size=22,
            ),
            # Interleaved deliberately: right col top has smaller y than left col bottom
            LayoutBlock(
                id="c2_top",
                page=1,
                label=RegionLabel.PARAGRAPH,
                text="Column two top.",
                bbox=BBox(x0=320, y0=120, x1=550, y1=260),
                font_size=11,
            ),
            LayoutBlock(
                id="c1_top",
                page=1,
                label=RegionLabel.PARAGRAPH,
                text="Column one top.",
                bbox=BBox(x0=50, y0=120, x1=280, y1=300),
                font_size=11,
            ),
            LayoutBlock(
                id="c1_bot",
                page=1,
                label=RegionLabel.PARAGRAPH,
                text="Column one bottom.",
                bbox=BBox(x0=50, y0=320, x1=280, y1=500),
                font_size=11,
            ),
            LayoutBlock(
                id="c2_bot",
                page=1,
                label=RegionLabel.PARAGRAPH,
                text="Column two bottom.",
                bbox=BBox(x0=320, y0=280, x1=550, y1=480),
                font_size=11,
            ),
        ],
    )

    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run([page])
    assert doc.page_metadata[1]["num_columns"] == 2
    assert [b.id for b in doc.blocks] == ["title", "c1_top", "c1_bot", "c2_top", "c2_bot"]


def test_footnote_caption_sidebar_do_not_cause_false_positive_merge() -> None:
    pages = [
        PageDocument(
            page_number=1,
            width=600,
            height=800,
            blocks=[
                LayoutBlock(
                    id="p1_body",
                    page=1,
                    label=RegionLabel.PARAGRAPH,
                    text="The baseline model achieved strong results[1].",
                    bbox=BBox(x0=50, y0=120, x1=430, y1=220),
                    font_size=11,
                ),
                LayoutBlock(
                    id="fig1",
                    page=1,
                    label=RegionLabel.FIGURE,
                    text="Architecture diagram",
                    bbox=BBox(x0=50, y0=260, x1=430, y1=420),
                ),
                LayoutBlock(
                    id="cap1",
                    page=1,
                    label=RegionLabel.CAPTION,
                    text="Figure 1: Pipeline overview without trailing period",
                    bbox=BBox(x0=50, y0=430, x1=430, y1=455),
                    font_size=9,
                ),
                LayoutBlock(
                    id="sidebar1",
                    page=1,
                    label=RegionLabel.SIDEBAR,
                    text="Quick note without period",
                    bbox=BBox(x0=460, y0=180, x1=580, y1=320),
                    font_size=9,
                ),
                LayoutBlock(
                    id="fn1",
                    page=1,
                    label=RegionLabel.FOOTNOTE,
                    text="[1] Evaluated on internal dataset without period",
                    bbox=BBox(x0=50, y0=690, x1=430, y1=720),
                    font_size=8,
                ),
            ],
        ),
        PageDocument(
            page_number=2,
            width=600,
            height=800,
            blocks=[
                LayoutBlock(
                    id="p2_body",
                    page=2,
                    label=RegionLabel.PARAGRAPH,
                    text="further experiments were conducted on latency.",
                    bbox=BBox(x0=50, y0=120, x1=430, y1=200),
                    font_size=11,
                ),
            ],
        ),
    ]

    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    # Neither footnote, caption, nor sidebar should merge with p2_body!
    assert doc.stats.cross_page_paragraph_merges == 0
    assert "Evaluated on internal dataset without period further experiments" not in doc.markdown
    assert "Figure 1: Pipeline overview without trailing period further experiments" not in doc.markdown
    assert "Quick note without period further experiments" not in doc.markdown
    # Footnote stayed attached to p1_body as a separate block (not merged into paragraph prose)
    p1 = next(b for b in doc.blocks if b.id == "p1_body")
    assert p1.text == "The baseline model achieved strong results[1]."
    assert any(a.label == RegionLabel.FOOTNOTE for a in p1.attached_blocks)
