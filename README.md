# OptiBench CAD

[![CI](https://github.com/beandoong-kr/optibench-cad/actions/workflows/ci.yml/badge.svg)](https://github.com/beandoong-kr/optibench-cad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Open-source, browser-based optical table CAD and Gaussian beamline designer** built with zero external web-framework dependencies (Python stdlib + NumPy + Matplotlib + vanilla HTML5 Canvas).

Design metric optical-bench layouts on a 25 mm M6 breadboard grid, trace exact vector reflections and $M^2$-embedded complex Gaussian $q$-parameter propagation in real time, audit surface fluence against laser-induced damage thresholds (LIDT), inspect live 2D-FFT focal-plane PSFs and Strehl ratios, and export directly to publication-ready **SVG**, **300-DPI PNG**, **AutoCAD R12 DXF**, and **Excel-ready BOM CSV**.

## Preview

### Publication Exports (Dark & White Paper Themes)

| Dark Engineering Theme (4f Spatial Filter & 2× Relay) | Publication White Theme (90° OAP Ultrafast Focusing) |
|---|---|
| ![4f Spatial Filter & 2x Relay Telescope (Dark Theme)](docs/preview_4f_dark.png) | ![90-deg OAP Ultrafast Focusing Beamline (Paper Theme)](docs/preview_oap_paper.png) |

### Interactive CAD UI, Ultrafast Dispersion, Polarization Circuits, Polychromatic Fans, Closed-Loop DM, 2-Mirror Beam Walk & Raw 16-Bit Annular Beam Compare (v1.3–v2.1)

| High-Contrast 1:1 Beam Envelope & Standard EFL Snap | 3× Vis Toggle & Collimation-Preserving AI Copilot Snap |
|---|---|
| ![High-Contrast 1:1 Beam Envelope and Standard EFL Snap](docs/ui_v13_envelope_efl.png) | ![3x Visual Exaggeration and Copilot Snap Log](docs/ui_v13_3x_copilot.png) |

| 2D OBB Mount Collision & Beam-Edge Clearance (`CLR`) | Treacy Grating Compressor, Anamorphic Beam & GDD/B-Integral |
|---|---|
| ![Mechanical Mount Collision and Beam-Edge Clearance Overlay](docs/ui_v13_clearance.png) | ![Treacy Grating Pair Compressor and GDD/B-Integral Panel](docs/ui_v14_grating_gdd.png) |

| Annular Hole Mirror, 8°-Tilted Fabry-Pérot Etalon, Prism & 1-Click Copilot Fix | Alignment Sensitivity Tornado & Monte Carlo Tolerance (`Tab 5`) |
|---|---|
| ![Annular Hole Mirror, Tilted Etalon, Dispersing Prism and Copilot Audit](docs/ui_v14_etalon_prism.png) | ![Alignment Sensitivity Tornado and Monte Carlo Tolerance Scatter](docs/ui_v16_tolerance_mc.png) |

| Raw-Data Measured Beam Profile Upload vs. Simulated ABCD Gaussian (`Tab 6`) | Polarization Isolator (`PBS` + `QWP`), `D-Cut` Pickoff & Camera Nyquist (`v1.7`) |
|---|---|
| ![Raw-Data Measured Beam Profile Upload vs Simulated ABCD Gaussian](docs/ui_v16_beam_compare.png) | ![PBS + QWP Polarization Isolator, D-Cut Pickoff and Camera Nyquist Audit](docs/ui_v17_pbs_isolator_dcut.png) |

| Polychromatic Multi-Wavelength Dispersion Fan & PFT (`POLY`, `v1.8`) | Closed-Loop DM Zernike Conjugation & Layout Optimizer (`v1.9`) |
|---|---|
| ![Polychromatic Multi-Wavelength Dispersion Fan in Treacy Compressor](docs/ui_v18_polychromatic_fan.png) | ![Closed-Loop Deformable Mirror Zernike Conjugation and Strehl=1.000 Focal PSF](docs/ui_v19_dm_optimizer.png) |

| Raw 16-Bit Annular Beam Profiler & Central-Hole Concentricity (`Tab 6`, `v2.0`) | 2-Mirror Kinematic Beam Walk & Alignment DOF Audit (`Tab 2`, `v2.1`) |
|---|---|
| ![Raw 16-Bit Annular Doughnut Beam Profiler and Concentricity Audit](docs/ui_v20_annular_beam.png) | ![2-Mirror Kinematic Beam Walk and Alignment DOF Audit](docs/ui_v21_beam_walk.png) |

---

## Key Features

- **Physically Rigorous Ray, Gaussian Beam & Ultrafast Dispersion Kernel (`physics_engine.py`)**
  - Exact vector law of reflection $\mathbf{k}_{\text{out}} = \mathbf{k}_{\text{in}} - 2(\mathbf{k}_{\text{in}} \cdot \hat{\mathbf{n}})\hat{\mathbf{n}}$ on front high-reflectivity coatings, plus opaque rear-substrate blocking (`status='BLOCKED'`, 0% back-side transmission) on all reflective optics (`flat_mirror`, `focusing_mirror`, `oap`, `deformable_mirror`, `grating`, `hole_mirror`).
  - $M^2$-embedded complex Gaussian $q$-parameter ABCD propagation across free space, lenses, beamsplitters, off-axis spherical mirrors ($f_t = f\cos\theta$, $f_s = f/\cos\theta$), off-axis parabolic mirrors (OAP), anamorphic diffraction gratings ($M_t = \cos\beta/\cos\alpha$), Sellmeier dispersing prisms, and central-hole annular mirrors.
  - **Ultrafast Sellmeier Material Dispersion (GDD/TOD), Pulse Broadening & Nonlinear B-Integral**: Real-time tracking across `Fused Silica`, `N-BK7`, `CaF₂`, `Sapphire`, `Air` (exact ray-box vacuum-chamber clipping + Gouy-angle focal quadrature), and `Vacuum`, exact single-pass Treacy parallel grating-pair negative GDD/positive TOD compression, initial CPA chirp propagation, and tiered `B ≥ 1 rad` (`WARN`) / `B ≥ 3 rad` (`DANGER`) self-focusing alerts.
  - **Narrowband Interference Filter & Fabry-Pérot Etalon Audit**: Angle-tilt resonance blueshift $\lambda(\theta)$, converging-beam ($f/\#$) cone broadening, effective passband $\mathrm{FWHM}_{\text{eff}}$, FSR/finesse, and peak transmission degradation alerts.
  - **Polychromatic Multi-Wavelength Dispersion Fan, Coddington Astigmatism & Periodic Etalon IndWFE (`POLY`, `/api/polychromatic`, MCP)**: Simultaneously traces 3–7 spectral rays across $\lambda_0 \pm \Delta\lambda/2$ with exact Sellmeier singlet focal shift, paraxial off-axis thin-lens chief-ray refraction ($\Delta\theta = -y/f$), path-consistent lateral/angular dispersion, spatial chirp, and Bor/Martínez pulse-front tilt ($\mathrm{PFT} = -(\lambda_0/c)\,d\theta/d\lambda$), alongside exact Coddington oblique spherical focal-line separation ($\Delta z_{\text{astig}}$ & circle of least confusion $w_t(z) = w_s(z)$) and periodic Airy Fabry-Pérot / multi-cavity converging-cone induced wavefront error ($\mathrm{IndWFE}$).
  - **Jones Polarization Circuits (`pbs`, `waveplate`, Fresnel Brewster)**: Exact 2×2 complex Jones calculus (`P`/`S`/`±45°`/`RCP`/`LCP`), zero-order `QWP`/`HWP` retarders (with reciprocal vs. non-reciprocal forward/return pass geometry), polarizing beamsplitter cubes (`T_p`/`R_s` + extinction ratio leakage tracking), and signed air-dielectric Fresnel amplitudes (`r_s`, `r_p` with exact Brewster-angle phase reversal).
  - **D-Cut Pickoff Clearance, 1st-Order AR Ghost Focus, Camera Nyquist & Multi-Shot `S-on-1` / Hotspot LIDT**: Sharp-edge `d_mirror` pickoff geometry & custom mount footprints, upstream AR ghost-focus & laser-feedback hazard auditing (passing through open apertures), dual-axis camera diffraction/speckle Nyquist sampling (`λ·f/# / p`), and near-field `hotspot_factor` + `S-on-1` multi-shot fatigue LIDT margin controls (protected by LLM anti-cheating invariants).
  - Real-time clear-aperture clipping (including decentered ray offset & sagittal width, `WARN > 75%`, `DANGER ≥ 125%`), native CW irradiance ($I = 2P/(\pi w_t w_s)$) vs. pulsed surface fluence ($\mathrm{J/cm^2}$) and LIDT percentage, peak focal intensity ($\mathrm{W/cm^2}$), normalized vector potential $a_0$, and 2D OBB mechanical mount-collision / passing beam-edge clearance auditing.
- **Live 2D-FFT Focal-Plane PSF, Parity-Aware DM Wavefront Coupling & Deterministic Layout Optimizer (`Tab 3`, `/api/optimize`, MCP)**
  - Side-by-side 128×128 2D-FFT comparison of diffraction-limited Airy PSF vs. Zernike-aberrated focal PSF (Defocus, Astigmatism 0°/45°, Coma, Spherical) on a strictly fixed upstream pupil amplitude $|A_{\text{pupil}}(k_\perp)|$, propagating cumulative upstream `deformable_mirror` wavefronts with exact in-plane reflection parity inversion (`Astig 45°`, `Coma`) and automatic **DM oblique-incidence ($\mathrm{AOI} > 15^\circ$ $\cos\theta$ OPD/elongation) & pupil-underfill ($< 40\%$ CA)** engineering warnings.
  - One-click **fail-closed deterministic layout optimizer** (`POST /api/optimize`, Copilot `optimize gdd` / `optimize dm` / `optimize beam <mm>` / `optimize beamwalk`, MCP `optimize_layout`): tunes parallel Treacy grating-pair slant separation to $|{\rm GDD}| < 1\ \mathrm{fs}^2$ with rigid downstream translation, closes deformable-mirror adaptive optics loops to Strehl `1.000` (clamped at `±10 rad` actuator stroke), retunes 2-lens Keplerian/Galilean relays (with optional standard catalog EFL snapping), and runs analytical **2-mirror kinematic beam walking (`beam_walk`)** on rotated mirror planes to zero both near-field offset and far-field pointing error while enforcing unrounded clear-aperture fill ($\le 95\%$) and per-element optical/mechanical safety bounds.
  - **Alignment DOF (2-Mirror Beam-Walking) Audit (`Tab 2`, Inspector, Copilot `check dof` / `add steering pair`)**: Verifies upstream 2-mirror steering availability across every non-blocked branch and computes the thin-element paraxial ABCD effective optical lever arm $|B_{12}|$ (flagging both `< 2` steering mirrors and optically conjugate mirror pairs separated by imaging optics) before every alignment-critical optic (`deformable_mirror`, `oap`, `grating`, `etalon`, `pbs`, `aperture`), plus fail-closed `add_steering_pair` Z-dogleg insertion that preserves per-source lineage, table OBB bounds, and laser-feedback isolation.
- **Alignment Sensitivity Tornado & Monte Carlo Tolerance Analyzer (`Tab 5`, `/api/tolerance`, MCP)**
  - Deterministic per-element angular (`±0.05°`) and positional (`±0.5 mm`) Jacobian tornado ranking (`mm/mrad` beam wander + fixed-pupil $k$-space Strehl drop on focusing optics/OAPs) paired with reproducible simultaneous Gaussian Monte Carlo trials (`N = 10–500`), live 2D detector-wander scatter plotting, hit/safety pass rates, and RMS/P95 wander statistics.
- **Raw-Data 8/16-Bit TIFF & Annular Beam Profile Comparison (`Tab 6`, `/api/beam-compare`, `v2.0`)**
  - Upload measured 2D camera bitmaps (`PNG`/`JPG`/`BMP`), **raw 16-bit grayscale `TIFF`** (preserving full `0–65535 ADU` dynamic range without downscaling), or `1D`/`2D CSV` intensity files in both **`GAUSS`** and **`ANNULAR`** (doughnut) analysis modes.
  - Compares exact **unsmoothed raw pixel cross-sections** directly against OptiBench's simulated ABCD Gaussian or hole-mirror projected annular beam with ISO 11146 $D4\sigma$, hole-invariant outer Gaussian $1/e^2$ diameter, inner hole FWHM diameter, linear/area obscuration ratio, hole-to-outer concentricity offset ($\Delta r$), central extinction %, Pearson $R^2$, and normalized RMSE.
- **OptiBench-Gym Verifiable RLVR Optical Design Benchmark (`optibench_gym.py`, `v2.1`)**
  - Zero-dependency Gymnasium-compatible environment (`reset(seed)` / `step(action)` / `evaluate_policy()`) covering 6 verifiable optical bench tasks (`beam_expander_12mm`, `oap_safe_focus`, `treacy_zero_gdd`, `pbs_isolation_max`, `dm_strehl_recovery`, `beam_walk_alignment`) accepting structured action dicts or natural-language commands (100% oracle pass rate across deterministic and randomized seeds).
  - Enforces strict per-task mutable-DOF allowlists, exact frozen-field equality, optical-path ancestry verification, physical aperture blocking (honoring 150 µm pinholes), transactional rollback, and path-independent potential-based reward shaping.
- **Precision Engineering Web UI (`static/`)**
  - Millimeter rulers, 25 mm / 5 mm / free snap, interactive distance & angle measurement tool (`M`), Undo/Redo (`Ctrl+Z` / `Ctrl+Y`), one-click mirror Auto-Aim, Dark / Publication White canvas toggle, high-contrast **1:1 True / 3× Vis** Gaussian beam-envelope toggle, inline **Standard Catalog EFL Snap** (`15–2000 mm` metric series with collimation-preserving shift), and live **Mechanical Mount Collision & Beam-Edge Clearance (`CLR`)** visual overlays.
- **Physics-Verified Natural-Language AI Copilot (`copilot_engine.py`, `Ctrl+K`)**
  - **Codex CLI Mode (Local, Zero API Key)**: Automatically detects a locally signed-in `codex` CLI on `PATH` and runs read-only ephemeral sessions with automatic physics verification for free-form multilingual optical design.
  - **Built-In Mode (0-Cost, No Key)**: Instant rule-based natural-language parser for common optical bench commands (`set wavelength 532 nm`, `add lens at 850,400 f=250`, `auto-aim m1 to m2`, `snap efl`, `check clearance`, `fix safety`, `load preset oap`).
  - **OpenAI / Ollama Mode (BYOK)**: Works with OpenAI API or any local OpenAI-compatible server (`http://127.0.0.1:11434/v1` for Ollama) with a **fail-closed Physics Verification Repair Loop** — if an LLM proposes a reversed mirror (`BLOCKED`), clipping, collision, or LIDT/B-integral violation, the physics kernel feeds the exact violation back to the LLM to self-repair; if verification still fails after retries, candidate mutations are rejected rather than committed to the live bench. API keys stay strictly in browser `sessionStorage` and are never written to disk or forwarded across arbitrary base URLs.
- **Free Local MCP Server (`mcp_server.py`)**
  - Zero-dependency Python stdio JSON-RPC 2.0 Model Context Protocol server (`0` external hosting cost). Connect Codex CLI, Claude, Cursor, or any MCP-compatible agent to design, trace, audit, compute focal PSFs, and export layouts while the browser canvas updates live via `/api/live-scene`.
- **Four One-Click Exporters (`exporters.py`)**
  - **Vector SVG** (`paper` or `dark` theme, optional $w(z)$ and fluence profiles)
  - **300-DPI PNG** (publication-ready Matplotlib figure)
  - **AutoCAD R12 DXF** (real-mm coordinates with layered geometry: `TABLE`, `GRID`, `OPTICS_BODY`, `OPTICS_COATING`, `MAIN_BEAM`, `SPLIT_BEAMS`, `CHAMBER`, `LABELS`)
  - **BOM CSV** (UTF-8-SIG spreadsheet-ready bill of materials with M6 hole coordinates, beam diameter, fluence, LIDT %, and safety status)
- **Seven Built-in Textbook Optical Bench Presets (`presets.py`)**
  1. 4f Spatial Filter & 2× Relay Telescope (800 nm, 150 µm pinhole)
  2. 90° OAP Ultrafast Focusing Beamline (800 nm, 100 mJ, 30 fs, vacuum beamline + 50 µm pellicle sampler)
  3. Mach-Zehnder Interferometer (632.8 nm, 5 mW CW He-Ne)
  4. Adaptive Optics Closed-Loop Focusing Bench (635 nm, 1.2 mW CW diode, M1+M2 input steering pair + near-normal 7.8° DM + 2:1 4f DM→SHWFS pupil relay)
  5. Grating Compressor & Dispersion Audit Bench (800 nm, 30 fs TL, M1+M2 input steering pair + 1200 l/mm Treacy Pair in vacuum)
  6. Annular Hole-Mirror, Prism & Etalon Diagnostic Bench (800 nm)
  7. Polarization Isolator (`PBS` + `QWP`) & `D-Cut` Pickoff Bench (800 nm, M1+M2 input steering pair)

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

## OptiBench-Gym RLVR Benchmark Quick Start

```python
from optibench_gym import OptiBenchEnv, evaluate_policy, list_tasks, oracle_policy

print([t["id"] for t in list_tasks()])
env = OptiBenchEnv("dm_strehl_recovery", max_steps=6)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step("optimize dm")
print(info["solved"], obs["task_metrics"]["strehl"], obs["task_metrics"]["pupil_energy_ratio"])

# Benchmark any policy across all 6 optical engineering tasks
report = evaluate_policy(oracle_policy, seeds=(0, 1), randomize=True)
print(report["pass_rate_pct"])  # 100.0 (12/12 episodes)
```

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
| `/api/presets` | `GET` | Seven built-in optical bench presets |
| `/api/live-scene` | `GET` / `POST` | Live scene state sync for MCP & browser (`?since=<ver>`) |
| `/api/copilot` | `POST` | Natural-language CAD command with physics verification loop |
| `/api/trace` | `POST` | Trace scene JSON (rays, Gaussian beam profile, safety audit, BOM) |
| `/api/focal-psf` | `POST` | Compute 128×128 2D-FFT focal PSF (Airy vs. aberrated) & Strehl metrics |
| `/api/polychromatic` | `POST` | Trace multi-wavelength dispersion fan, spatial chirp, PFT & Coddington astigmatism |
| `/api/optimize` | `POST` | Fail-closed deterministic optimizer (`compress_gdd`, `dm_strehl`, `target_beam_diameter`, `beam_walk`) |
| `/api/tolerance` | `POST` | Run deterministic alignment sensitivity tornado & Monte Carlo tolerance audit |
| `/api/beam-compare` | `POST` | Analyze raw 8/16-bit TIFF/PNG/CSV Gaussian or annular beam profile against ABCD simulation |
| `/api/export/svg` | `POST` | Download vector SVG layout |
| `/api/export/png` | `POST` | Download 300-DPI PNG layout |
| `/api/export/dxf` | `POST` | Download AutoCAD R12 DXF (units: mm) |
| `/api/export/bom` | `POST` | Download UTF-8-SIG BOM CSV (with spreadsheet formula neutralization) |

---

## Physics Scope & Modeling Assumptions

OptiBench CAD is engineered for rapid, physically honest 2D optical-table layout design, beam-envelope verification, and safety auditing:

- **Paraxial 2D Planar Geometry**: All optical axes lie in the $x\text{–}y$ breadboard plane; lenses and mirrors are modeled as thin paraxial ABCD elements (with oblique spherical astigmatism $f_t = f\cos\theta$, $f_s = f/\cos\theta$ and stigmatic OAPs at design OAA).
- **Gaussian Beam & Dispersion**: Tracks $M^2$-embedded complex $q_t, q_s$, Sellmeier material GDD/TOD, single-pass parallel Treacy grating-pair GDD/TOD, and cumulative Kerr B-integral (vacuum chambers and `table.ambient = "vacuum"` suppress air dispersion and $n_2$ automatically). Pulse broadening uses the closed-form GDD-only Gaussian formula $\tau = \tau_0\sqrt{1 + (4\ln 2\cdot\mathrm{GDD}/\tau_0^2)^2}$; residual TOD ($\mathrm{fs^3}$) is tracked and reported separately rather than convolved into pulse duration. Optical path length (`OPL`) reports geometric path length in millimeters.
- **CW vs. Pulsed Radiometry**: CW sources (`cw: true`, or `power_mw` with no pulse duration/energy) compute exact peak irradiance $I = 2P/(\pi w_t w_s)$ and audit against CW irradiance limits; pulsed sources (femtosecond through nanosecond/microsecond Q-switched pulses) compute surface fluence $F = 2E\cos\theta/(\pi w_t w_s)$ against LIDT and Gaussian-pulse peak intensity $I_0 = 0.9394\,E/(\tau_{\text{FWHM}}\cdot\frac{\pi}{2}w_t w_s)$.
- **Dispersive & Spectral Optics**: Prisms use Sellmeier minimum-deviation deflection; Fabry-Pérot etalons evaluate FSR, finesse, tilt blueshift, and $f/\#$ cone broadening assuming on-resonance peak alignment at normal incidence; 2D-FFT focal PSFs model circular Gaussian-apodized pupils with user-supplied Zernike phase weights at the traced hit wavelength.
- **Local Security Model**: `server.py` enforces loopback `Host` header validation, same-origin `POST` checks, `application/json` `Content-Type`, a 2 MiB JSON payload cap (6 MiB on `/api/beam-compare` for base64 16-bit TIFF uploads), and confined static-file resolution; `mcp_server.py` confines optional `output_path` exports inside `OPTIBENCH_EXPORT_DIR` (default `./_exports`).

---

## License

Released under the [MIT License](LICENSE). All optical physics routines, UI components, presets, and exporters are original open-source implementations using standard textbook optics and open scientific Python libraries (`numpy`, `matplotlib`).
