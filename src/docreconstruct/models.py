"""Canonical data models for layout-aware document reconstruction."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RegionLabel(str, Enum):
    """Exact 12-class region taxonomy required by the execution pipeline."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    SIDEBAR = "sidebar"
    HEADER = "header"
    FOOTER = "footer"
    PAGE_NUMBER = "page_number"


NOISE_LABELS: frozenset[RegionLabel] = frozenset(
    {RegionLabel.HEADER, RegionLabel.FOOTER, RegionLabel.PAGE_NUMBER}
)

AUXILIARY_LABELS: frozenset[RegionLabel] = frozenset(
    {RegionLabel.FOOTNOTE, RegionLabel.CAPTION, RegionLabel.SIDEBAR}
)

MAIN_FLOW_LABELS: frozenset[RegionLabel] = frozenset(
    {
        RegionLabel.TITLE,
        RegionLabel.HEADING,
        RegionLabel.PARAGRAPH,
        RegionLabel.LIST_ITEM,
        RegionLabel.TABLE,
        RegionLabel.FIGURE,
    }
)

MERGEABLE_SOURCE_LABELS: frozenset[RegionLabel] = frozenset(
    {RegionLabel.PARAGRAPH, RegionLabel.LIST_ITEM}
)


class BBox(BaseModel):
    """Axis-aligned bounding box in page coordinates (top-left origin)."""

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _validate_order(self) -> BBox:
        if self.x1 < self.x0:
            object.__setattr__(self, "x0", self.x1)
            object.__setattr__(self, "x1", self.x0)
        if self.y1 < self.y0:
            object.__setattr__(self, "y0", self.y1)
            object.__setattr__(self, "y1", self.y0)
        return self

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5

    def normalized(self, page_width: float, page_height: float) -> BBox:
        pw = page_width if page_width > 0 else 1.0
        ph = page_height if page_height > 0 else 1.0
        return BBox(
            x0=self.x0 / pw,
            y0=self.y0 / ph,
            x1=self.x1 / pw,
            y1=self.y1 / ph,
        )

    def horiz_overlap(self, other: BBox) -> float:
        return max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))

    def vert_overlap(self, other: BBox) -> float:
        return max(0.0, min(self.y1, other.y1) - max(self.y0, other.y0))

    def union(self, other: BBox) -> BBox:
        return BBox(
            x0=min(self.x0, other.x0),
            y0=min(self.y0, other.y0),
            x1=max(self.x1, other.x1),
            y1=max(self.y1, other.y1),
        )


class TextSpan(BaseModel):
    """Word/line-level span carrying exact bounding box and OCR confidence."""

    text: str
    bbox: BBox
    confidence: float = 1.0
    font_size: float | None = None
    bold: bool = False
    italic: bool = False
    occluded: bool = False


class TableCell(BaseModel):
    """Single table cell with optional span geometry and grounding metadata."""

    text: str
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False
    confidence: float = 1.0
    occluded: bool = False
    bbox: BBox | None = None
    raw_text: str | None = None


class TableData(BaseModel):
    """Structured table representation supporting GFM and HTML rowspan/colspan."""

    cells: list[TableCell] = Field(default_factory=list)
    num_rows: int = 0
    num_cols: int = 0
    header_rows: int = 1
    borderless: bool = False
    col_boundaries: list[tuple[float, float]] = Field(default_factory=list)
    source_pages: list[int] = Field(default_factory=list)
    dropped_duplicate_headers: int = 0
    ambiguous_merge: bool = False

    def has_spans_or_nested_headers(self) -> bool:
        if self.header_rows > 1:
            return True
        return any(c.rowspan > 1 or c.colspan > 1 for c in self.cells)

    def to_matrix(self) -> list[list[str]]:
        """Expand cells into a row x col grid for schema/GFM comparison."""
        if self.num_rows == 0 or self.num_cols == 0:
            return []
        grid = [["" for _ in range(self.num_cols)] for _ in range(self.num_rows)]
        for c in self.cells:
            for r_off in range(c.rowspan):
                for c_off in range(c.colspan):
                    rr = c.row + r_off
                    cc = c.col + c_off
                    if 0 <= rr < self.num_rows and 0 <= cc < self.num_cols:
                        if r_off == 0 and c_off == 0:
                            grid[rr][cc] = c.text
                        elif not grid[rr][cc]:
                            grid[rr][cc] = ""
        return grid


class LayoutBlock(BaseModel):
    """Single region block on a page before or after reconstruction."""

    id: str
    page: int
    label: RegionLabel = RegionLabel.PARAGRAPH
    raw_label: str | None = None
    text: str = ""
    raw_text: str | None = None
    bbox: BBox
    confidence: float = 1.0
    font_size: float | None = None
    bold: bool = False
    italic: bool = False
    heading_level: int | None = None
    list_marker: str | None = None
    occluded: bool = False
    is_table_header_row: bool = False
    spans: list[TextSpan] = Field(default_factory=list)
    table: TableData | None = None
    column_index: int | None = None
    reading_order: int = 0
    # Cross-page continuity & auxiliary attachment metadata
    source_pages: list[int] = Field(default_factory=list)
    merged_from_ids: list[str] = Field(default_factory=list)
    anchor_id: str | None = None
    attached_blocks: list[LayoutBlock] = Field(default_factory=list)
    dehyphenations: list[tuple[str, str, str]] = Field(default_factory=list)
    vlm_proposed_text: str | None = None
    vlm_verified: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_fields(self) -> LayoutBlock:
        if not self.source_pages:
            self.source_pages = [self.page]
        if self.raw_text is None and self.text:
            self.raw_text = self.text
        return self


class PageDocument(BaseModel):
    """Single page containing raw or classified OCR/layout blocks."""

    page_number: int
    width: float = 612.0
    height: float = 792.0
    image_path: str | None = None
    blocks: list[LayoutBlock] = Field(default_factory=list)
    stripped_headers: list[LayoutBlock] = Field(default_factory=list)
    stripped_footers: list[LayoutBlock] = Field(default_factory=list)
    stripped_page_numbers: list[LayoutBlock] = Field(default_factory=list)
    num_columns: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsingWarning(BaseModel):
    """Structured warning emitted into the final Parsing Warnings section."""

    kind: Literal[
        "illegible",
        "uncertain",
        "ambiguous_table_merge",
        "ambiguous_cross_page_join",
        "uncertain_dehyphenation",
        "vlm_hallucination_blocked",
        "reading_order_ambiguity",
        "vlm_error",
    ]
    pages: list[int] = Field(default_factory=list)
    block_id: str | None = None
    message: str


class PipelineStats(BaseModel):
    """Telemetry for latency, cost, and context-window efficiency."""

    total_pages: int = 0
    total_raw_blocks: int = 0
    stripped_noise_blocks: int = 0
    cross_page_paragraph_merges: int = 0
    cross_page_table_merges: int = 0
    dehyphenations_joined: int = 0
    compound_hyphens_preserved: int = 0
    vlm_calls: int = 0
    vlm_input_chars: int = 0
    vlm_output_chars: int = 0
    hallucinations_blocked: int = 0
    illegible_markers: int = 0
    uncertain_markers: int = 0
    batch_windows: int = 0
    elapsed_ms: float = 0.0


class PipelineConfig(BaseModel):
    """Configuration controlling all 5 stages and VLM-first behavior."""

    # Single-model configuration: Gemma 4 E2B (via Ollama local or :cloud)
    vlm_mode: Literal["always", "hybrid", "off"] = "hybrid"
    gemma4_model: str = "gemma4:e2b"
    gemma4_api_base: str = "http://localhost:11434/v1"
    gemma4_api_key_env: str = "OLLAMA_API_KEY"
    # Sliding-window / batching controls (Challenge 6)
    batch_size: int = 10
    boundary_context_blocks: int = 2
    max_boundary_chars: int = 4000
    # Stage 1: noise band ratios
    header_band_ratio: float = 0.12
    footer_band_ratio: float = 0.88
    repeat_min_pages: int = 2
    repeat_ratio_threshold: float = 0.5
    # Stage 2: multi-column gutter detection
    min_column_gutter_ratio: float = 0.025
    sidebar_margin_ratio: float = 0.18
    # Stage 4: tables
    table_col_merge_gap_ratio: float = 0.015
    table_schema_match_threshold: float = 0.65
    table_header_dup_threshold: float = 0.72
    # Stage 5: grounding thresholds
    illegible_confidence: float = 0.35
    uncertain_confidence: float = 0.65
    strict_verbatim: bool = True
    # Output
    output_page_comments: bool = True
    include_metadata_in_json: bool = True


class ReconstructedDocument(BaseModel):
    """Final output artifact from the reconstruction pipeline."""

    blocks: list[LayoutBlock] = Field(default_factory=list)
    page_metadata: dict[int, dict[str, Any]] = Field(default_factory=dict)
    warnings: list[ParsingWarning] = Field(default_factory=list)
    stats: PipelineStats = Field(default_factory=PipelineStats)
    markdown: str = ""
