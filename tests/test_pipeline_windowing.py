"""Challenge 6: Sliding-window batching, mock VLM boundary calls, and CLI test."""

from pathlib import Path

from docreconstruct.cli import main as cli_main
from docreconstruct.models import BBox, LayoutBlock, PageDocument, PipelineConfig, RegionLabel
from docreconstruct.pipeline import ReconstructionPipeline
from docreconstruct.gemma4_client import BlockClassificationResult, BoundaryDecision, VLMUsage


class MockBoundaryVLM:
    def __init__(self) -> None:
        self.last_usage = VLMUsage()
        self.boundary_calls = 0

    def classify_page_blocks(self, page_number, blocks, image_path=None):
        return [BlockClassificationResult(block_id=b.id, label=b.label) for b in blocks]

    def adjudicate_boundary(self, page_n, tail_blocks, page_next, head_blocks, tail_image_path=None, head_image_path=None):
        self.boundary_calls += 1
        # Verify compact seam window (only tail/head blocks, never full doc!)
        assert len(tail_blocks) <= 2
        assert len(head_blocks) <= 2
        self.last_usage = VLMUsage(input_chars=120, output_chars=40)
        return BoundaryDecision(action="merge_paragraph", confidence=0.92, reason="mock_continuation")

    def adjudicate_dehyphenation(self, left_token, right_token, context):
        return False

    def reconstruct_table(self, block, image_path=None):
        return None


def test_fifty_page_sliding_window_and_hybrid_vlm_cost() -> None:
    pages = []
    for p in range(1, 51):
        pages.append(
            PageDocument(
                page_number=p,
                width=612,
                height=792,
                blocks=[
                    LayoutBlock(
                        id=f"h_{p}",
                        page=p,
                        label=RegionLabel.PARAGRAPH,
                        text="Annual Technical Specification",
                        bbox=BBox(x0=50, y0=20, x1=550, y1=45),
                    ),
                    LayoutBlock(
                        id=f"b_{p}",
                        page=p,
                        label=RegionLabel.PARAGRAPH,
                        # Every page except page 10 ends cleanly with a period -> VLM skipped!
                        text=(
                            f"Page {p} analysis covers key latency metrics"
                            if p == 10
                            else f"Page {p} analysis is complete."
                        ),
                        bbox=BBox(x0=50, y0=120, x1=550, y1=500),
                    ),
                    LayoutBlock(
                        id=f"pn_{p}",
                        page=p,
                        label=RegionLabel.PARAGRAPH,
                        text=f"Page {p} of 50",
                        bbox=BBox(x0=480, y0=740, x1=560, y1=760),
                    ),
                ],
            )
        )

    mock_vlm = MockBoundaryVLM()
    cfg = PipelineConfig(vlm_mode="hybrid", batch_size=10)
    doc = ReconstructionPipeline(config=cfg, vlm=mock_vlm).run(pages)

    assert doc.stats.total_pages == 50
    assert doc.stats.batch_windows == 5
    assert doc.stats.stripped_noise_blocks == 100
    # Only the single ambiguous seam (page 10 -> 11) triggered the VLM!
    assert mock_vlm.boundary_calls == 1
    assert doc.stats.vlm_calls == 1
    assert doc.stats.cross_page_paragraph_merges == 1


def test_cli_parses_sample_json_end_to_end(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_multipage.json"
    out_md = tmp_path / "out.md"
    rc = cli_main(["parse", str(sample), "-o", str(out_md), "--vlm-mode", "off"])
    assert rc == 0
    md = out_md.read_text(encoding="utf-8")
    assert "algorithm" in md
    assert "end-to-end" in md
    assert "Quarterly Engineering Report" not in md
    assert md.count("| Model | F1 | Latency |") == 1
    assert "| Beta |  | $400 |" in md
    assert "[ILLEGIBLE]" in md
    assert "## Parsing Warnings" in md
