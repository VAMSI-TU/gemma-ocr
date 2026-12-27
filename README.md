# docreconstruct — hOCR + Gemma 4 E2B Edition

**hOCR-first** layout-aware document parser powered by **Gemma 4 E2B** (`gemma4:e2b` via Ollama).

## Pipeline Flow
1. **Build / Parse hOCR Structure** (`hocr.py`): Extracts exact `ocr_page` → `ocr_carea` → `ocr_par` → `ocr_line` → `ocrx_word` XHTML with `bbox` and `x_wconf` confidence scores from any PDF, `.hocr` file, JSON, or TXT/MD.
2. **Refine with Gemma 4 E2B** (`gemma4_client.py`): Passes compact structured hOCR context to **`gemma4:e2b`** to fix OCR glitches and region labels while **locking bounding boxes, tables, and numbers** through Stage 5 grounding (unsafe numeric/currency edits are automatically blocked!).
3. **5-Stage Reconstruction & Explainer** (`stage1_segment.py` → `stage5_grounding.py`, `explainer.py`, `html_renderer.py`):
   - Strips headers, footers & page numbers before stitching
   - Multi-column reading order & footnote/caption isolation
   - Cross-page paragraph stitching & conservative de-hyphenation
   - Borderless x-axis tables, `rowspan`/`colspan` HTML, `Table 1.3`-safe phantom-column cleanup & **Table Beautifier**
   - Embedded PDF images/figures inline with context & tables
   - **Parallel Source Viewer** (sticky PDF/image | unified stretched reconstruction)
   - **Document Explainer** (instant grounded summary + **Explain with Gemma 4**)
   - **Multilingual / Blind Language (Braille) / Unique Codes** translator
   - **MCP Server** (`docreconstruct mcp` — see [examples/mcp_config.json](examples/mcp_config.json))

## Quick Start

```powershell
# Keep C: drive free — store Gemma 4 E2B (~7.2 GB) on E:
$env:OLLAMA_MODELS = "E:\ollama_models"
ollama pull gemma4:e2b
ollama serve

# Start the web UI (http://127.0.0.1:8765)
cd e:\ocr
E:\ocr\.venv\Scripts\python.exe -m docreconstruct.cli serve --host 127.0.0.1 --port 8765

# Export hOCR or color-coded HTML from CLI
E:\ocr\.venv\Scripts\python.exe -m docreconstruct.cli parse report.pdf --pages 1-20 -o out.hocr --format hocr
E:\ocr\.venv\Scripts\python.exe -m docreconstruct.cli parse out.hocr -o report.html --format html

# Run the MCP server
E:\ocr\.venv\Scripts\python.exe -m docreconstruct.cli mcp

# Run tests
uv run --no-sync pytest -v
```
