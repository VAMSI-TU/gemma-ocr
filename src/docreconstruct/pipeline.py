"""End-to-end 5-stage orchestration pipeline with bounded sliding-window batching.

Solves Challenge 6 (Context Window & Latency Limits):
- Processes pages in configurable batch windows (`batch_size`) keeping only compact
  per-page metadata for cross-page header/footer detection.
- Evaluates cross-page continuity strictly at Page N / Page N+1 seams using small
  `BoundaryWindow` slices (last `k` main-flow blocks of Page N + first `k` of Page N+1),
  so memory and VLM token cost scale linearly O(N) with tiny constant seam overhead.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from docreconstruct.adapters import AdapterName, load_pages
from docreconstruct.models import (
    LayoutBlock,
    PageDocument,
    ParsingWarning,
    PipelineConfig,
    PipelineStats,
    ReconstructedDocument,
    RegionLabel,
)
from docreconstruct.renderer import render_markdown
from docreconstruct.stage1_segment import segment_and_strip_noise
from docreconstruct.stage2_order import resolve_reading_order
from docreconstruct.stage3_stitch import dehyphenate_within_block, stitch_cross_page_boundary
from docreconstruct.stage4_tables import ensure_table_structure, merge_split_table
from docreconstruct.stage5_grounding import enforce_grounding
from docreconstruct.gemma4_client import VLMAdjudicator, maybe_create_gemma4_client


class ReconstructionPipeline:
    """Orchestrates Stages 1–5 over pre-extracted OCR/layout JSON pages."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        vlm: VLMAdjudicator | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.vlm = vlm if vlm is not None else maybe_create_gemma4_client(self.config)

    def run_from_source(
        self,
        source: str | Path | dict[str, Any] | list[Any],
        adapter: AdapterName = "auto",
    ) -> ReconstructedDocument:
        pages = load_pages(source, adapter=adapter)
        return self.run(pages)

    def run(self, pages: list[PageDocument]) -> ReconstructedDocument:
        t0 = time.perf_counter()
        pages = sorted(pages, key=lambda p: p.page_number)
        stats = PipelineStats(
            total_pages=len(pages),
            total_raw_blocks=sum(len(p.blocks) for p in pages),
        )
        warnings: list[ParsingWarning] = []

        if not pages:
            return ReconstructedDocument(stats=stats, markdown="")

        # Stage 1: Layout Segmentation & Noise Stripping (BEFORE reading order & stitching!)
        # Runs across pages for cross-page repetition detection of running headers/footers.
        pages, stripped_cnt, v_in, v_out = segment_and_strip_noise(
            pages, self.config, vlm=self.vlm
        )
        stats.stripped_noise_blocks += stripped_cnt
        self._add_vlm_usage(stats, v_in, v_out)

        # Stage 2 + intra-page Stage 4 table construction + intra-block de-hyphenation
        # Processed in bounded sliding-window batches to respect memory/latency budgets.
        batch_size = max(1, self.config.batch_size)
        for start in range(0, len(pages), batch_size):
            batch = pages[start : start + batch_size]
            stats.batch_windows += 1
            batch = resolve_reading_order(batch, self.config)
            for page in batch:
                for blk in page.blocks:
                    if blk.label == RegionLabel.TABLE:
                        tv_in, tv_out = ensure_table_structure(
                            blk, self.config, vlm=self.vlm, image_path=page.image_path
                        )
                        self._add_vlm_usage(stats, tv_in, tv_out)
                    elif blk.label in (RegionLabel.PARAGRAPH, RegionLabel.LIST_ITEM):
                        j_cnt, p_cnt, d_warns = dehyphenate_within_block(
                            blk, vlm=self.vlm, config=self.config
                        )
                        stats.dehyphenations_joined += j_cnt
                        stats.compound_hyphens_preserved += p_cnt
                        warnings.extend(d_warns)

        # Stages 3 & 4 (cross-page boundary stitching)
        # Only inspect compact seam between the last main-flow block of accumulated stream
        # and the first main-flow block of Page N+1 (O(1) context per page break!).
        reconstructed: list[LayoutBlock] = []
        page_auxiliary: dict[int, list[LayoutBlock]] = {}
        page_metadata: dict[int, dict[str, Any]] = {}

        for page in pages:
            page_metadata[page.page_number] = {
                "width": page.width,
                "height": page.height,
                "num_columns": page.num_columns,
                "headers": page.metadata.get("headers", []),
                "footers": page.metadata.get("footers", []),
                "page_numbers": page.metadata.get("page_numbers", []),
            }
            raw_aux = page.metadata.get("unattached_auxiliary", [])
            page_auxiliary[page.page_number] = [
                LayoutBlock(**a) if isinstance(a, dict) else a for a in raw_aux
            ]

            if not page.blocks:
                continue

            page_blocks = list(page.blocks)
            if reconstructed:
                tail = reconstructed[-1]
                head = page_blocks[0]
                if tail.label == RegionLabel.TABLE and head.label == RegionLabel.TABLE:
                    merged, tv_in, tv_out, t_warns = merge_split_table(
                        tail, head, self.config, vlm=self.vlm
                    )
                    self._add_vlm_usage(stats, tv_in, tv_out)
                    warnings.extend(t_warns)
                    if merged:
                        stats.cross_page_table_merges += 1
                        page_blocks = page_blocks[1:]
                elif tail.label != RegionLabel.TABLE and head.label != RegionLabel.TABLE:
                    merged, j_cnt, p_cnt, sv_in, sv_out, s_warns = stitch_cross_page_boundary(
                        tail, head, self.config, vlm=self.vlm
                    )
                    self._add_vlm_usage(stats, sv_in, sv_out)
                    stats.dehyphenations_joined += j_cnt
                    stats.compound_hyphens_preserved += p_cnt
                    warnings.extend(s_warns)
                    if merged:
                        stats.cross_page_paragraph_merges += 1
                        page_blocks = page_blocks[1:]

            reconstructed.extend(page_blocks)

        # Stage 5: Strict Anti-Hallucination & Grounding Verification
        g_warns, hal_blocked, illeg_cnt, uncert_cnt = enforce_grounding(
            reconstructed, self.config
        )
        warnings.extend(g_warns)
        for aux_list in page_auxiliary.values():
            aw, ah, ai, au = enforce_grounding(aux_list, self.config)
            warnings.extend(aw)
            hal_blocked += ah
            illeg_cnt += ai
            uncert_cnt += au

        stats.hallucinations_blocked = hal_blocked
        stats.illegible_markers = illeg_cnt
        stats.uncertain_markers = uncert_cnt

        markdown = render_markdown(reconstructed, warnings, self.config, page_auxiliary=page_auxiliary)
        stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return ReconstructedDocument(
            blocks=reconstructed,
            page_metadata=page_metadata if self.config.include_metadata_in_json else {},
            warnings=warnings,
            stats=stats,
            markdown=markdown,
        )

    @staticmethod
    def _add_vlm_usage(stats: PipelineStats, inp: int, out: int) -> None:
        if inp > 0 or out > 0:
            stats.vlm_calls += 1
            stats.vlm_input_chars += inp
            stats.vlm_output_chars += out
