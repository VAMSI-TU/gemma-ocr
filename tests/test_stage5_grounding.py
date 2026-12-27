"""Challenge 7: Anti-hallucination, verbatim grounding, and [ILLEGIBLE]/[UNCERTAIN] markers."""

from docreconstruct.models import (
    BBox,
    LayoutBlock,
    PageDocument,
    PipelineConfig,
    RegionLabel,
    TableCell,
    TableData,
)
from docreconstruct.pipeline import ReconstructionPipeline


def test_blocks_vlm_paraphrase_and_altered_numbers() -> None:
    page = PageDocument(
        page_number=1,
        blocks=[
            LayoutBlock(
                id="b_para",
                page=1,
                label=RegionLabel.PARAGRAPH,
                text="Total revenue reached $1,250.00 on 2026-05-01.",
                raw_text="Total revenue reached $1,250.00 on 2026-05-01.",
                # Simulate VLM altering a number and smoothing wording
                vlm_proposed_text="Overall revenue hit $1,250.50 on 2026-05-01.",
                bbox=BBox(x0=50, y0=120, x1=550, y1=180),
            )
        ],
    )
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run([page])
    assert doc.stats.hallucinations_blocked == 1
    assert doc.blocks[0].text == "Total revenue reached $1,250.00 on 2026-05-01."
    assert any(w.kind == "vlm_hallucination_blocked" for w in doc.warnings)


def test_blocks_vlm_autofilled_empty_cell_and_marks_low_confidence() -> None:
    tbl = TableData(
        num_rows=3,
        num_cols=2,
        header_rows=1,
        cells=[
            TableCell(text="Metric", raw_text="Metric", row=0, col=0, is_header=True),
            TableCell(text="Value", raw_text="Value", row=0, col=1, is_header=True),
            # VLM autofilled an empty source cell!
            TableCell(text="Latency", raw_text="Latency", row=1, col=0),
            TableCell(text="42ms", raw_text="", row=1, col=1),
            # Low confidence & occluded cells
            TableCell(text="99.1%", raw_text="99.1%", row=2, col=0, confidence=0.52),
            TableCell(text="blurry", raw_text="blurry", row=2, col=1, occluded=True),
        ],
    )
    page = PageDocument(
        page_number=1,
        blocks=[
            LayoutBlock(
                id="tbl",
                page=1,
                label=RegionLabel.TABLE,
                bbox=BBox(x0=50, y0=120, x1=550, y1=300),
                table=tbl,
            )
        ],
    )
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run([page])
    assert doc.stats.hallucinations_blocked == 1
    assert doc.stats.uncertain_markers == 1
    assert doc.stats.illegible_markers == 1
    matrix = doc.blocks[0].table.to_matrix()  # type: ignore[union-attr]
    assert matrix[1][1] == ""  # reverted autofill
    assert matrix[2][0] == "[UNCERTAIN: 99.1%]"
    assert matrix[2][1] == "[ILLEGIBLE]"
    assert "## Parsing Warnings" in doc.markdown
