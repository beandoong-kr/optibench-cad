# OptiBench CAD

[![CI](https://github.com/beandoong-kr/optibench-cad/actions/workflows/ci.yml/badge.svg)](https://github.com/beandoong-kr/optibench-cad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Open-source, browser-based optical table CAD and Gaussian beamline designer** built with zero external web-framework dependencies (Python stdlib + NumPy + Matplotlib + vanilla HTML5 Canvas).

Design metric optical-bench layouts on a 25 mm M6 breadboard grid, trace exact vector reflections and $M^2$-embedded complex Gaussian $q$-parameter propagation in real time, audit surface fluence against laser-induced damage thresholds (LIDT), inspect live 2D-FFT focal-plane PSFs and Strehl ratios, and export directly to publication-ready **SVG**, **300-DPI PNG**, **AutoCAD R12 DXF**, and **Excel-ready BOM CSV**.

## Preview

| Dark Engineering Theme (4f Spatial Filter & 2× Relay) | Publication White Theme (90° OAP Ultrafast Focusing) |
|---|---|
| ![4f Spatial Filter & 2x Relay Telescope (Dark Theme)](docs/preview_4f_dark.png) | ![90-deg OAP Ultrafast Focusing Beamline (Paper Theme)](docs/preview_oap_paper.png) |

---

## Key Features

- **Physically Rigorous Ray & Gaussian Beam Kernel (`physics_engine.py`)**
  - Exact vector law of reflection $\mathbf{k}_{\text{out}} = \mathbf{k}_{\text{in}} - 2(\mathbf{k}_{\text{in}} \cdot \hat{\mathbf{n}})\hat{\mathbf{n}}$ on front high-reflectivity coatings.
  - Opaque rear-substrate blocking (`status='BLOCKED'`, 0% back-side transmission) on all reflective optics (`flat_mirror`, `focusing_mirror`, `oap`, `deformable_mirror`).
  - $M^2$-embedded complex Gaussian $q$-parameter ABCD propagation across free space, lenses, beamsplitters, off-axis spherical mirrors ($f_t = f\cos\theta$, $f_s = f/\cos\theta$), and off-axis parabolic mirrors (OAP).
  - Real-time clear-aperture clipping, surface fluence ($\mathrm{J/cm^2}$), LIDT percentage, peak focal intensity ($\mathrm{W/cm^2}$), and normalized vector potential $a_0$ auditing.
- **Live 2D-FFT Focal-Plane PSF & Strehl Analyzer**
  - Side-by-side 128×128 2D-FFT comparison of diffraction-limited Airy PSF vs. Zernike-aberrated focal PSF (Defocus, Astigmatism, Coma, Spherical) with Strehl ratio, RMS wavefront error, Airy radius ($1.22\lambda f/D$), and encircled energy radii ($EE_{50}$, $EE_{80}$).
- **Precision Engineering Web UI (`static/`)**
  - Millimeter rulers, 25 mm / 5 mm / free snap, interactive distance & angle measurement tool (`M`), Undo/Redo (`Ctrl+Z` / `Ctrl+Y`), one-click mirror Auto-Aim, Dark / Publication White canvas toggle, high-contrast **1:1 True / 3× Vis** Gaussian beam-envelope toggle, inline **Standard Catalog EFL Snap** (`15–2000 mm` metric series with collimation-preserving shift), and live **Mechanical Mount Collision & Beam-Edge Clearance (`CLR`)** visual overlays.
- **Physics-Verified Natural-Language AI Copilot (`copilot_engine.py`, `Ctrl+K`)**
  - **Codex CLI Mode (Local, Zero API Key)**: Automatically detects a locally signed-in `codex` CLI on `PATH` and runs read-only ephemeral sessions with automatic physics verification for free-form multilingual optical design.
  - **Built-In Mode (0-Cost, No Key)**: Instant rule-based natural-language parser for common optical bench commands (`set wavelength 532 nm`, `add lens at 850,400 f=250`, `auto-aim m1 to m2`, `snap efl`, `check clearance`, `fix safety`, `load preset oap`).
  - **OpenAI / Ollama Mode (BYOK)**: Works with OpenAI API or any local OpenAI-compatible server (`http://127.0.0.1:11434/v1` for Ollama) with an automatic **Physics Verification Repair Loop** — if an LLM proposes a reversed mirror (`BLOCKED`) or violates optical LIDT, the physics kernel feeds the exact violation back to the LLM to self-repair before applying changes. API keys stay strictly in browser `sessionStorage` and are never written to disk.
- **Free Local MCP Server (`mcp_server.py`)**
  - Zero-dependency Python stdio JSON-RPC 2.0 Model Context Protocol server (`0` external hosting cost). Connect Codex CLI, Claude, Cursor, or any MCP-compatible agent to design, trace, audit, compute focal PSFs, and export layouts while the browser canvas updates live via `/api/live-scene`.
- **Four One-Click Exporters (`exporters.py`)**
  - **Vector SVG** (`paper` or `dark` theme, optional $w(z)$ and fluence profiles)
  - **300-DPI PNG** (publication-ready Matplotlib figure)
  - **AutoCAD R12 DXF** (real-mm coordinates with layered geometry: `TABLE`, `GRID`, `OPTICS_BODY`, `OPTICS_COATING`, `MAIN_BEAM`, `SPLIT_BEAMS`, `CHAMBER`, `LABELS`)
  - **BOM CSV** (UTF-8-SIG spreadsheet-ready bill of materials with M6 hole coordinates, beam diameter, fluence, LIDT %, and safety status)
- **Four Built-in Textbook Optical Bench Presets (`presets.py`)**
  1. 4f Spatial Filter & 2× Relay Telescope (800 nm)
  2. 90° OAP Ultrafast Focusing Beamline (800 nm, 100 mJ, 30 fs)
  3. Mach-Zehnder Interferometer (632.8 nm He-Ne)
  4. Adaptive Optics Closed-Loop Focusing Bench (635 nm)

---

## Quick Start

```bash
git clone https://github.com/beandoong-kr/optibench-cad.git
cd optibench-cad
pip install -r requirements.txt
python server.py --port 8785
```

Open **http://127.0.0.1:8785** in your browser.

---

## Connecting the Free Local MCP Server

`mcp_server.py` runs completely locally over `stdio` (no cloud hosting or subscription fees). Add it to your MCP client configuration (e.g., Codex CLI, Claude Desktop/Code, or Cursor):

```json
{
  "mcpServers": {
    "optibench-cad": {
      "command": "python",
      "args": ["/path/to/optibench-cad/mcp_server.py"],
      "env": {
        "OPTIBENCH_URL": "http://127.0.0.1:8785"
      }
    }
  }
}
```

When `python server.py --port 8785` is open in your browser, edits sent from your AI agent through MCP automatically sync to the live CAD canvas (and can be undone anytime with `Ctrl+Z`).

---

## Running Tests

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

---

## HTTP API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Precision CAD web application |
| `/api/health` | `GET` | Server health & loaded module status |
| `/api/presets` | `GET` | Four built-in optical bench presets |
| `/api/live-scene` | `GET` / `POST` | Live scene state sync for MCP & browser (`?since=<ver>`) |
| `/api/copilot` | `POST` | Natural-language CAD command with physics verification loop |
| `/api/trace` | `POST` | Trace scene JSON (rays, Gaussian beam profile, safety audit, BOM) |
| `/api/focal-psf` | `POST` | Compute 128×128 2D-FFT focal PSF (Airy vs. aberrated) & Strehl metrics |
| `/api/export/svg` | `POST` | Download vector SVG layout |
| `/api/export/png` | `POST` | Download 300-DPI PNG layout |
| `/api/export/dxf` | `POST` | Download AutoCAD R12 DXF (units: mm) |
| `/api/export/bom` | `POST` | Download UTF-8-SIG BOM CSV |

---

## License

Released under the [MIT License](LICENSE). All optical physics routines, UI components, presets, and exporters are original open-source implementations using standard textbook optics and open scientific Python libraries (`numpy`, `matplotlib`).
