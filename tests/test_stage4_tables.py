"""Challenges 3 & 5: Borderless tables, rowspan/colspan HTML, and cross-page split tables."""

from docreconstruct.models import (
    BBox,
    LayoutBlock,
    PageDocument,
    PipelineConfig,
    RegionLabel,
    TableCell,
    TableData,
    TextSpan,
)
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.stage4_tables import render_table


def test_borderless_table_preserves_empty_cell_without_shifting() -> None:
    # Column x-bands: [50,140] Item | [220,300] Q1 | [380,460] Q2
    # Row 2 ("Beta") has NO value in Q1 -> MUST stay empty in Q1, "$400" MUST stay in Q2!
    spans = [
        # Header
        TextSpan(text="Item", bbox=BBox(x0=50, y0=100, x1=100, y1=115)),
        TextSpan(text="Q1", bbox=BBox(x0=220, y0=100, x1=250, y1=115)),
        TextSpan(text="Q2", bbox=BBox(x0=380, y0=100, x1=410, y1=115)),
        # Row 1
        TextSpan(text="Alpha", bbox=BBox(x0=50, y0=130, x1=110, y1=145)),
        TextSpan(text="$100", bbox=BBox(x0=220, y0=130, x1=270, y1=145)),
        TextSpan(text="$200", bbox=BBox(x0=380, y0=130, x1=430, y1=145)),
        # Row 2 (empty Q1!)
        TextSpan(text="Beta", bbox=BBox(x0=50, y0=160, x1=100, y1=175)),
        TextSpan(text="$400", bbox=BBox(x0=380, y0=160, x1=430, y1=175)),
    ]
    page = PageDocument(
        page_number=1,
        width=600,
        height=800,
        blocks=[
            LayoutBlock(
                id="tbl1",
                page=1,
                label=RegionLabel.TABLE,
                bbox=BBox(x0=40, y0=95, x1=470, y1=190),
                spans=spans,
            )
        ],
    )
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run([page])
    tbl = doc.blocks[0].table
    assert tbl is not None
    assert tbl.borderless is True
    assert tbl.num_cols == 3
    matrix = tbl.to_matrix()
    assert matrix[0] == ["Item", "Q1", "Q2"]
    assert matrix[1] == ["Alpha", "$100", "$200"]
    assert matrix[2] == ["Beta", "", "$400"]
    assert "| Beta |  | $400 |" in doc.markdown


def test_merged_cells_and_multilevel_header_render_html() -> None:
    tbl = TableData(
        num_rows=3,
        num_cols=3,
        header_rows=2,
        cells=[
            TableCell(text="Region", row=0, col=0, rowspan=2, is_header=True),
            TableCell(text="Revenue", row=0, col=1, colspan=2, is_header=True),
            TableCell(text="2025", row=1, col=1, is_header=True),
            TableCell(text="2026", row=1, col=2, is_header=True),
            TableCell(text="APAC", row=2, col=0),
            TableCell(text="$1.2M", row=2, col=1),
            TableCell(text="$1.8M", row=2, col=2),
        ],
    )
    html_out = render_table(tbl)
    assert "<table>" in html_out
    assert '<th rowspan="2">Region</th>' in html_out
    assert '<th colspan="2">Revenue</th>' in html_out
    assert "<td>$1.8M</td>" in html_out


def test_split_table_with_duplicate_header_merges_and_drops_dup() -> None:
    t1 = TableData(
        num_rows=3,
        num_cols=3,
        header_rows=1,
        source_pages=[1],
        cells=[
            TableCell(text="Model", row=0, col=0, is_header=True),
            TableCell(text="F1", row=0, col=1, is_header=True),
            TableCell(text="Cost", row=0, col=2, is_header=True),
            TableCell(text="A", row=1, col=0),
            TableCell(text="91.2%", row=1, col=1),
            TableCell(text="$10", row=1, col=2),
            TableCell(text="B", row=2, col=0),
            TableCell(text="92.0%", row=2, col=1),
            TableCell(text="$12", row=2, col=2),
        ],
    )
    t2 = TableData(
        num_rows=2,
        num_cols=3,
        header_rows=1,
        source_pages=[2],
        cells=[
            TableCell(text="Model", row=0, col=0, is_header=True),
            TableCell(text="F1", row=0, col=1, is_header=True),
            TableCell(text="Cost", row=0, col=2, is_header=True),
            TableCell(text="C", row=1, col=0),
            TableCell(text="94.5%", row=1, col=1),
            TableCell(text="$15", row=1, col=2),
        ],
    )
    pages = [
        PageDocument(
            page_number=1,
            blocks=[LayoutBlock(id="t1", page=1, label=RegionLabel.TABLE, bbox=BBox(x0=50, y0=400, x1=550, y1=700), table=t1)],
        ),
        PageDocument(
            page_number=2,
            blocks=[LayoutBlock(id="t2", page=2, label=RegionLabel.TABLE, bbox=BBox(x0=50, y0=120, x1=550, y1=300), table=t2)],
        ),
    ]
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_table_merges == 1
    assert len(doc.blocks) == 1
    merged = doc.blocks[0].table
    assert merged is not None
    assert merged.dropped_duplicate_headers == 1
    assert merged.num_rows == 4
    # Header appears only ONCE in rendered Markdown
    assert doc.markdown.count("| Model | F1 | Cost |") == 1
    assert "| C | 94.5% | $15 |" in doc.markdown
    assert "<!-- Page 2 -->" not in doc.markdown


def test_split_table_with_omitted_header_merges_directly() -> None:
    t1 = TableData(
        num_rows=2,
        num_cols=2,
        header_rows=1,
        source_pages=[1],
        cells=[
            TableCell(text="Date", row=0, col=0, is_header=True),
            TableCell(text="Amount", row=0, col=1, is_header=True),
            TableCell(text="2026-01-01", row=1, col=0),
            TableCell(text="$500", row=1, col=1),
        ],
    )
    t2 = TableData(
        num_rows=2,
        num_cols=2,
        header_rows=0,
        source_pages=[2],
        cells=[
            TableCell(text="2026-01-02", row=0, col=0),
            TableCell(text="$750", row=0, col=1),
            TableCell(text="2026-01-03", row=1, col=0),
            TableCell(text="$900", row=1, col=1),
        ],
    )
    pages = [
        PageDocument(
            page_number=1,
            blocks=[LayoutBlock(id="t1", page=1, label=RegionLabel.TABLE, bbox=BBox(x0=50, y0=500, x1=550, y1=700), table=t1)],
        ),
        PageDocument(
            page_number=2,
            blocks=[LayoutBlock(id="t2", page=2, label=RegionLabel.TABLE, bbox=BBox(x0=50, y0=120, x1=550, y1=260), table=t2)],
        ),
    ]
    doc = ReconstructionPipeline(PipelineConfig(vlm_mode="off")).run(pages)
    assert doc.stats.cross_page_table_merges == 1
    assert doc.blocks[0].table is not None
    assert doc.blocks[0].table.num_rows == 4
    assert doc.blocks[0].table.dropped_duplicate_headers == 0
    assert "| 2026-01-02 | $750 |" in doc.markdown
