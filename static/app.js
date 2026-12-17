/* OptiBench CAD v1.0 — Open-Source Optical Bench CAD Frontend
 * Coordinate Convention (strictly aligned with physics_engine.py):
 *   Origin (0, 0) = top-left of optical table in mm; +x right, +y down.
 *   angle_deg = clockwise from +x:
 *     - laser_source: beam propagation direction (0 deg = +x)
 *     - reflectors (flat_mirror, focusing_mirror, oap, deformable_mirror):
 *       outward FRONT high-reflectivity surface normal n_hat. Rear (-n_hat) is opaque hatched substrate.
 */

'use strict';

const REFLECTOR_TYPES = new Set([
  'flat_mirror', 'd_mirror', 'focusing_mirror', 'oap', 'deformable_mirror', 'grating', 'hole_mirror'
]);

const FOCUS_OPTIC_TYPES = new Set(['lens', 'focusing_mirror', 'oap']);

const STANDARD_EFL_MM = [
  15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80,
  100, 125, 150, 175, 200, 250, 300, 350, 400,
  500, 600, 750, 1000, 1500, 2000,
];

function snapStandardEflLocal(fVal) {
  const f = Number(fVal);
  if (!Number.isFinite(f) || Math.abs(f) < 1e-6) return null;
  const sign = f < 0 ? -1 : 1;
  const mag = Math.abs(f);
  let best = STANDARD_EFL_MM[0];
  let bestD = Math.abs(best - mag);
  for (const v of STANDARD_EFL_MM) {
    const d = Math.abs(v - mag);
    if (d < bestD) { best = v; bestD = d; }
  }
  const nearest = sign * best;
  const delta = nearest - f;
  const deltaPct = (100 * delta) / f;
  return {
    focal_length_mm: f,
    nearest_mm: nearest,
    delta_mm: delta,
    delta_pct: deltaPct,
    is_standard: Math.abs(delta) <= 0.25,
  };
}

const TYPE_META = {
  laser_source:      { code: 'SRC',  name: 'Laser Source',      dia: 40.0,  ca: 25.0, thick: 60.0, f: null,  lidt: 99.0 },
  flat_mirror:       { code: 'FM',   name: 'Flat Mirror',       dia: 50.8,  ca: 45.0, thick: 9.0,  f: null,  lidt: 1.0  },
  d_mirror:          { code: 'DMIR', name: 'D-Cut Mirror',      dia: 50.8,  ca: 25.4, thick: 6.0,  f: null,  lidt: 1.0  },
  focusing_mirror:   { code: 'CM',   name: 'Concave Mirror',    dia: 50.8,  ca: 45.0, thick: 10.0, f: 500.0, lidt: 1.0  },
  oap:               { code: 'OAP',  name: 'OAP Mirror',        dia: 76.2,  ca: 70.0, thick: 16.0, f: 250.0, lidt: 1.0  },
  deformable_mirror: { code: 'DM',   name: 'Deformable Mirror', dia: 50.0,  ca: 44.0, thick: 14.0, f: null,  lidt: 0.8  },
  grating:           { code: 'GRT',  name: 'Diffraction Grating',dia: 76.2, ca: 68.0, thick: 12.0, f: null,  lidt: 0.6  },
  hole_mirror:       { code: 'HM',   name: 'Hole Mirror',       dia: 50.8,  ca: 45.0, thick: 9.5,  f: null,  lidt: 1.0  },
  lens:              { code: 'LENS', name: 'Lens / Objective',  dia: 50.8,  ca: 45.0, thick: 8.0,  f: 200.0, lidt: 1.5  },
  prism:             { code: 'PRM',  name: 'Dispersing Prism',  dia: 40.0,  ca: 34.0, thick: 20.0, f: null,  lidt: 2.0  },
  beamsplitter:      { code: 'BS',   name: 'Beamsplitter',      dia: 50.8,  ca: 45.0, thick: 6.0,  f: null,  lidt: 0.8  },
  pbs:               { code: 'PBS',  name: 'PBS Cube',          dia: 25.4,  ca: 22.0, thick: 25.4, f: null,  lidt: 1.0  },
  waveplate:         { code: 'WP',   name: 'Waveplate (QWP/HWP)',dia: 25.4, ca: 22.0, thick: 2.0,  f: null,  lidt: 2.0  },
  filter:            { code: 'FLT',  name: 'Filter / Window',   dia: 50.8,  ca: 45.0, thick: 5.0,  f: null,  lidt: 0.6  },
  etalon:            { code: 'ETL',  name: 'Fabry-Perot Etalon',dia: 38.1,  ca: 32.0, thick: 4.0,  f: null,  lidt: 1.0  },
  aperture:          { code: 'IRIS', name: 'Iris / Stop',       dia: 50.8,  ca: 25.0, thick: 4.0,  f: null,  lidt: 5.0  },
  camera:            { code: 'CAM',  name: 'Camera / Sensor',   dia: 36.0,  ca: 24.0, thick: 22.0, f: null,  lidt: 0.1  },
  target:            { code: 'TGT',  name: 'Target / Dump',     dia: 40.0,  ca: 35.0, thick: 16.0, f: null,  lidt: 5.0  },
  chamber:           { code: 'VAC',  name: 'Vacuum Chamber',    dia: 300.0, ca: 300.0,thick: 4.0,  f: null,  lidt: 99.0 },
};

const STATE = {
  presets: [],
  scene: {
    name: 'OptiBench Scene',
    table: { width_mm: 1200, height_mm: 600, grid_mm: 25 },
    elements: [],
  },
  trace: null,
  selectedId: null,
  snapMm: 25,
  tool: 'select', // 'select' | 'measure'
  paperMode: false,
  beamVisScale: 1, // 1 = true physical 1/e^2 width, 3 = 3x visual exaggeration
  showClearance: true,
  showPoly: false,
  polyResult: null,
  dockTab: 'profile',
  dockCollapsed: false,
  // Viewport transform: screen = pan + world * zoom
  zoom: 0.85,
  panX: 40,
  panY: 40,
  // Interaction state
  mouseWorld: { x: 0, y: 0 },
  mouseScreen: { x: 0, y: 0 },
  spaceDown: false,
  dragMode: null, // 'pan' | 'move' | 'rotate'
  dragStartScreen: { x: 0, y: 0 },
  dragStartPan: { x: 0, y: 0 },
  dragElemOrig: null,
  dragChanged: false,
  // Measure tool points in world mm
  measurePts: [],
  // Undo / Redo history of serialized scenes
  undoStack: [],
  redoStack: [],
  // Async trace debounce
  traceTimer: null,
  traceSeq: 0,
  sceneRev: 0,
  psfSeq: 0,
  psfCacheKey: '',
  psfLoading: false,
  liveVersion: 0,
  livePushTimer: null,
  copilotBusy: false,
  tolResult: null,
  tolBusy: false,
  bcResult: null,
  bcAxis: 'x',
  bcMode: 'gaussian',
  bcLastPayload: null,
  // Cached hatch patterns
  hatchDark: null,
  hatchPaper: null,
};

// DOM references
const dom = {};

function $(id) { return document.getElementById(id); }

function cloneScene(sc) {
  return JSON.parse(JSON.stringify(sc));
}

function normAngle(deg) {
  let a = ((Number(deg) || 0) % 360 + 360) % 360;
  if (a > 180) a -= 360;
  return Math.round(a * 1000) / 1000;
}

function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  const n = Number(v);
  if (!Number.isFinite(n)) return '-';
  return n.toFixed(digits);
}

function fmtSci(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  const n = Number(v);
  if (!Number.isFinite(n) || n === 0) return '0';
  if (Math.abs(n) >= 1e4 || Math.abs(n) < 1e-2) return n.toExponential(digits);
  return n.toFixed(digits);
}

function wavelengthColor(nm, paperMode) {
  const w = Number(nm) || 800;
  if (w < 440) return paperMode ? '#6d28d9' : '#a855f7';
  if (w < 500) return paperMode ? '#0284c7' : '#38bdf8';
  if (w < 570) return paperMode ? '#15803d' : '#22c55e';
  if (w < 610) return paperMode ? '#b45309' : '#f59e0b';
  if (w < 700) return paperMode ? '#dc2626' : '#ff3b5c';
  if (w < 920) return paperMode ? '#be123c' : '#ff4d8d';
  return paperMode ? '#c2410c' : '#ff7b29';
}

function setStatus(msg) {
  if (dom.statusMsg) dom.statusMsg.textContent = msg;
}

// =========================================================================
// UNDO / REDO HISTORY
// =========================================================================
function pushUndoSnapshot() {
  const snap = JSON.stringify(STATE.scene);
  if (STATE.undoStack.length && STATE.undoStack[STATE.undoStack.length - 1] === snap) return;
  STATE.undoStack.push(snap);
  if (STATE.undoStack.length > 80) STATE.undoStack.shift();
  STATE.redoStack.length = 0;
  updateUndoButtons();
}

function updateUndoButtons() {
  dom.btnUndo.disabled = STATE.undoStack.length === 0;
  dom.btnRedo.disabled = STATE.redoStack.length === 0;
}

function doUndo() {
  if (!STATE.undoStack.length) return;
  STATE.redoStack.push(JSON.stringify(STATE.scene));
  STATE.scene = JSON.parse(STATE.undoStack.pop());
  if (STATE.selectedId && !getSelectedElement()) STATE.selectedId = null;
  updateUndoButtons();
  onSceneChanged(false);
  setStatus('UNDO');
}

function doRedo() {
  if (!STATE.redoStack.length) return;
  STATE.undoStack.push(JSON.stringify(STATE.scene));
  STATE.scene = JSON.parse(STATE.redoStack.pop());
  if (STATE.selectedId && !getSelectedElement()) STATE.selectedId = null;
  updateUndoButtons();
  onSceneChanged(false);
  setStatus('REDO');
}

// =========================================================================
// COORDINATE TRANSFORMS & SNAP
// =========================================================================
function worldToScreen(wx, wy) {
  return { x: STATE.panX + wx * STATE.zoom, y: STATE.panY + wy * STATE.zoom };
}

function screenToWorld(sx, sy) {
  return { x: (sx - STATE.panX) / STATE.zoom, y: (sy - STATE.panY) / STATE.zoom };
}

function snapCoord(v) {
  if (!STATE.snapMm || STATE.snapMm <= 0) return Math.round(v * 10) / 10;
  return Math.round(v / STATE.snapMm) * STATE.snapMm;
}

function fitToView() {
  const rect = dom.canvasWrap.getBoundingClientRect();
  if (rect.width < 20 || rect.height < 20) return;
  const tw = (STATE.scene.table && STATE.scene.table.width_mm) || 1200;
  const th = (STATE.scene.table && STATE.scene.table.height_mm) || 600;
  const padX = 72;
  const padY = 50;
  const zx = (rect.width - padX * 2) / tw;
  const zy = (rect.height - padY * 2) / th;
  STATE.zoom = Math.max(0.15, Math.min(4.0, Math.min(zx, zy)));
  STATE.panX = (rect.width - tw * STATE.zoom) * 0.5;
  STATE.panY = (rect.height - th * STATE.zoom) * 0.5;
  renderAll();
}

// =========================================================================
// SCENE ELEMENT HELPERS
// =========================================================================
function getSelectedElement() {
  if (!STATE.selectedId) return null;
  return (STATE.scene.elements || []).find(e => e.id === STATE.selectedId) || null;
}

function nextElementId(type) {
  const prefix = (TYPE_META[type] ? TYPE_META[type].code : 'EL').toLowerCase();
  const used = new Set((STATE.scene.elements || []).map(e => e.id));
  for (let i = 1; i < 999; i++) {
    const id = `${prefix}_${i}`;
    if (!used.has(id)) return id;
  }
  return `${prefix}_${Date.now()}`;
}

function defaultParamsForType(type) {
  if (type === 'laser_source') {
    return { wavelength_nm: 800, energy_mj: 10.0, pulse_fs: 30, w0_mm: 5.0, z0_mm: 0.0, m2: 1.1, rep_hz: 10, polarization: 'P' };
  }
  if (type === 'd_mirror') {
    return { reflectivity_pct: 99.5, cut_fraction: 0.5, cut_side: 1 };
  }
  if (type === 'pbs') {
    return { T_p_pct: 98.0, R_s_pct: 99.5, extinction_ratio: 1000.0, material: 'bk7' };
  }
  if (type === 'waveplate') {
    return { retarder: 'qwp', fast_axis_deg: 45.0, transmission_pct: 99.5, material: 'fused_silica' };
  }
  if (type === 'oap') {
    return { efl_mm: 250.0, oaa_deg: 90.0, deflect_sign: 1, defocus_rad: 0.2, astig_rad: 0.4, coma_rad: -0.3, spherical_rad: 0.15 };
  }
  if (type === 'grating') {
    return { groove_density_lpmm: 1200.0, order: 1, reflectivity_pct: 92.0 };
  }
  if (type === 'hole_mirror') {
    return { hole_dia_mm: 10.0, reflectivity_pct: 99.5 };
  }
  if (type === 'prism') {
    return { apex_deg: 60.0, material: 'fused_silica', deflect_sign: -1, transmission_pct: 98.0 };
  }
  if (type === 'etalon') {
    return { thickness_um: 75.0, n_eff: 1.46, reflectivity_pct: 92.0, transmission_pct: 85.0, material: 'fused_silica' };
  }
  if (type === 'beamsplitter') {
    return { R_pct: 50.0, T_pct: 50.0 };
  }
  if (type === 'lens') {
    return { na: 0.25, is_objective: false, transmission_pct: 99.0 };
  }
  if (type === 'camera') {
    return { sensor_width_mm: 12.4, pixel_um: 5.5, bit_depth: 12, role: 'beam_profiler' };
  }
  if (type === 'target') {
    return { sensor_width_mm: 20.0, pixel_um: 5.5, bit_depth: 12, role: 'beam_dump' };
  }
  if (type === 'chamber') {
    return { width_mm: 400.0, height_mm: 300.0 };
  }
  return {};
}

function addElement(type) {
  pushUndoSnapshot();
  const meta = TYPE_META[type] || TYPE_META.flat_mirror;
  const tw = (STATE.scene.table && STATE.scene.table.width_mm) || 1200;
  const th = (STATE.scene.table && STATE.scene.table.height_mm) || 600;
  // Place near viewport center clamped onto table
  const rect = dom.canvasWrap.getBoundingClientRect();
  const centerW = screenToWorld(rect.width * 0.5, rect.height * 0.5);
  let x = snapCoord(Math.max(50, Math.min(tw - 50, centerW.x)));
  let y = snapCoord(Math.max(50, Math.min(th - 50, centerW.y)));
  // Avoid stacking directly on top of another element
  const existing = STATE.scene.elements || [];
  let tries = 0;
  while (existing.some(e => Math.hypot(e.x - x, e.y - y) < 12) && tries < 12) {
    x = snapCoord(Math.min(tw - 50, x + 25));
    y = snapCoord(Math.min(th - 50, y + 25));
    tries++;
  }
  const id = nextElementId(type);
  const countSame = existing.filter(e => e.type === type).length + 1;
  const el = {
    id,
    type,
    label: `${meta.code}${countSame}`,
    x,
    y,
    angle_deg: type === 'laser_source' ? 0.0 : (type === 'pbs' ? -135.0 : (REFLECTOR_TYPES.has(type) ? 135.0 : 0.0)),
    diameter_mm: meta.dia,
    clear_aperture_mm: meta.ca,
    thickness_mm: meta.thick,
    focal_length_mm: meta.f,
    lidt_j_cm2: meta.lidt,
    params: defaultParamsForType(type),
  };
  STATE.scene.elements.push(el);
  STATE.selectedId = id;
  onSceneChanged(true);
  setStatus(`ADDED ${el.label} (${type}) at (${el.x}, ${el.y}) mm`);
}

function duplicateSelected() {
  const el = getSelectedElement();
  if (!el) return;
  pushUndoSnapshot();
  const copy = JSON.parse(JSON.stringify(el));
  copy.id = nextElementId(el.type);
  copy.label = el.label + '_2';
  copy.x = snapCoord(el.x + 25);
  copy.y = snapCoord(el.y + 25);
  STATE.scene.elements.push(copy);
  STATE.selectedId = copy.id;
  onSceneChanged(true);
  setStatus(`DUPLICATED ${copy.label}`);
}

function deleteSelected() {
  const el = getSelectedElement();
  if (!el) return;
  pushUndoSnapshot();
  STATE.scene.elements = STATE.scene.elements.filter(e => e.id !== el.id);
  STATE.selectedId = null;
  onSceneChanged(true);
  setStatus(`DELETED ${el.label}`);
}

// Exact law-of-reflection Auto-Aim: sets reflector outward normal n_hat = normalize(u_out - u_in)
function autoAimSelectedTo(targetId) {
  const el = getSelectedElement();
  if (!el) return;
  const tgt = (STATE.scene.elements || []).find(e => e.id === targetId);
  if (!tgt) return;

  const dxOut = tgt.x - el.x;
  const dyOut = tgt.y - el.y;
  const lenOut = Math.hypot(dxOut, dyOut);
  if (lenOut < 1e-6) return;
  const uOut = { x: dxOut / lenOut, y: dyOut / lenOut };

  // Find incoming main/split beam direction arriving at this element from trace
  let uIn = null;
  if (STATE.trace && STATE.trace.segments) {
    let bestD = 1e9;
    for (const seg of STATE.trace.segments) {
      if (seg.branch === 'ref') continue;
      const d = Math.hypot(seg.x2 - el.x, seg.y2 - el.y);
      if (d < Math.max(25, (el.diameter_mm || 50) * 0.65) && d < bestD) {
        const sl = Math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1);
        if (sl > 1e-4) {
          bestD = d;
          uIn = { x: (seg.x2 - seg.x1) / sl, y: (seg.y2 - seg.y1) / sl };
        }
      }
    }
  }
  // Fallback: look for laser_source or previous element in list
  if (!uIn) {
    const idx = STATE.scene.elements.findIndex(e => e.id === el.id);
    const prev = idx > 0 ? STATE.scene.elements[idx - 1] : STATE.scene.elements.find(e => e.type === 'laser_source');
    if (prev && prev.id !== el.id) {
      const dx = el.x - prev.x;
      const dy = el.y - prev.y;
      const l = Math.hypot(dx, dy);
      if (l > 1e-4) uIn = { x: dx / l, y: dy / l };
    }
  }

  pushUndoSnapshot();
  if (el.type === 'laser_source') {
    el.angle_deg = normAngle(Math.atan2(uOut.y, uOut.x) * 180 / Math.PI);
  } else if (REFLECTOR_TYPES.has(el.type) || el.type === 'beamsplitter') {
    if (!uIn) uIn = { x: 1, y: 0 };
    // Bisector of (-uIn) and uOut is proportional to (uOut - uIn)
    const nx = uOut.x - uIn.x;
    const ny = uOut.y - uIn.y;
    const nl = Math.hypot(nx, ny);
    if (nl < 1e-6) {
      // Retroreflection: normal points directly back along -uIn
      el.angle_deg = normAngle(Math.atan2(-uIn.y, -uIn.x) * 180 / Math.PI);
    } else {
      el.angle_deg = normAngle(Math.atan2(ny, nx) * 180 / Math.PI);
    }
  } else {
    // Camera / lens / target: face directly toward target (or incoming beam)
    el.angle_deg = normAngle(Math.atan2(uOut.y, uOut.x) * 180 / Math.PI);
  }

  onSceneChanged(true);
  setStatus(`AUTO-AIMED ${el.label} -> ${tgt.label} (angle = ${el.angle_deg.toFixed(2)}°)`);
}

// =========================================================================
// BACKEND API CALLS
// =========================================================================
async function loadPresetsFromServer() {
  try {
    const res = await fetch('/api/presets');
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    STATE.presets = data.presets || [];
    dom.presetSelect.innerHTML = STATE.presets.map(p =>
      `<option value="${escHtml(p.id)}">${escHtml(p.name)}</option>`
    ).join('');
    dom.connLed.classList.remove('err');
    // Preserve an active server live scene across page reloads before falling back to preset 0
    try {
      const liveRes = await fetch('/api/live-scene?since=0');
      if (liveRes.ok) {
        const liveData = await liveRes.json();
        if (liveData && liveData.scene && Number(liveData.version) > 1) {
          STATE.liveVersion = Number(liveData.version);
          STATE.scene = liveData.scene;
          STATE.selectedId = null;
          STATE.measurePts = [];
          STATE.psfCacheKey = '';
          fitToView();
          onSceneChanged(true, true);
          if (liveData.note) {
            appendCopilotLog(`[LIVE SCENE v${liveData.version}] ${liveData.note}`, 'mcp');
          }
          setStatus(`RESTORED LIVE SCENE v${liveData.version}: ${liveData.scene.name || 'Optical Bench'}`);
          return;
        }
      }
    } catch (_) {}
    if (STATE.presets.length > 0) {
      loadPresetById(STATE.presets[0].id, false, true);
    }
  } catch (err) {
    dom.connLed.classList.add('err');
    setStatus(`BACKEND ERROR: ${err.message}`);
  }
}

function loadPresetById(presetId, recordUndo = true, skipLivePush = false) {
  const p = STATE.presets.find(x => x.id === presetId);
  if (!p || !p.scene) return;
  if (recordUndo) pushUndoSnapshot();
  STATE.scene = cloneScene(p.scene);
  STATE.selectedId = null;
  STATE.measurePts = [];
  STATE.psfCacheKey = '';
  STATE.tolResult = null;
  STATE.bcResult = null;
  STATE.polyResult = null;
  if (dom.dockTolBadge) { dom.dockTolBadge.textContent = 'READY'; dom.dockTolBadge.className = 'dock-badge'; }
  fitToView();
  onSceneChanged(true, skipLivePush);
  if (STATE.dockTab === 'tolerance') setTimeout(runToleranceAudit, 120);
  if (STATE.dockTab === 'beamcmp') setTimeout(() => runBeamCompare(null), 120);
  setStatus(`LOADED PRESET: ${p.name}`);
}

function scheduleTrace(immediate = false) {
  if (STATE.traceTimer) clearTimeout(STATE.traceTimer);
  if (immediate) {
    runTraceNow();
  } else {
    STATE.traceTimer = setTimeout(runTraceNow, 45);
  }
}

async function runTraceNow() {
  const seq = ++STATE.traceSeq;
  try {
    const res = await fetch('/api/trace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(STATE.scene),
    });
    const data = await res.json();
    if (seq !== STATE.traceSeq) return;
    if (!res.ok || data.error) {
      dom.connLed.classList.add('err');
      setStatus(`TRACE ERROR: ${data.error || res.status}`);
      return;
    }
    dom.connLed.classList.remove('err');
    STATE.trace = data;
    updateDerivedUI();
    renderAll();
    if (STATE.showPoly) runPolychromaticFan(seq);
    if (STATE.dockTab === 'psf') {
      maybeRefreshPsf();
    }
  } catch (err) {
    dom.connLed.classList.add('err');
    setStatus(`TRACE LINK ERR: ${err.message}`);
  }
}

async function refreshFocalPsf(force = false) {
  const focusElems = (STATE.scene.elements || []).filter(e => FOCUS_OPTIC_TYPES.has(e.type));
  if (!focusElems.length) {
    dom.psfImgBox.innerHTML = '<span style="font-family:var(--mono);font-size:11px;color:var(--muted)">No focusing optic in scene. Add a Lens, Concave Mirror, or OAP from the left palette.</span>';
    dom.psfMetricsGrid.innerHTML = '';
    return;
  }
  let targetId = dom.psfElemSelect.value;
  if (!focusElems.some(e => e.id === targetId)) {
    const sel = getSelectedElement();
    targetId = (sel && FOCUS_OPTIC_TYPES.has(sel.type)) ? sel.id : focusElems[0].id;
    dom.psfElemSelect.value = targetId;
  }
  const el = focusElems.find(e => e.id === targetId);
  const key = JSON.stringify({ el, hits: (STATE.trace && STATE.trace.hits) ? STATE.trace.hits.filter(h => h.element_id === targetId) : [] });
  if (!force && key === STATE.psfCacheKey) return;
  const reqSeq = ++STATE.psfSeq;
  STATE.psfLoading = true;
  dom.btnRefreshPsf.disabled = true;
  dom.btnRefreshPsf.textContent = 'Computing FFT...';
  try {
    const res = await fetch('/api/focal-psf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scene: STATE.scene, element_id: targetId }),
    });
    const data = await res.json();
    const stillExists = (STATE.scene.elements || []).some(e => e.id === targetId);
    if (reqSeq !== STATE.psfSeq || !stillExists) return;
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    STATE.psfCacheKey = key;
    if (data.png_base64) {
      const src = data.png_base64.startsWith('data:') ? data.png_base64 : `data:image/png;base64,${data.png_base64}`;
      dom.psfImgBox.innerHTML = `<img src="${src}" alt="2D FFT Focal PSF (Airy vs Aberrated)" />`;
    }
    renderPsfMetrics(el, data.metrics || {}, data.hit || {});
  } catch (err) {
    if (reqSeq !== STATE.psfSeq) return;
    dom.psfImgBox.innerHTML = `<span style="font-family:var(--mono);font-size:11px;color:var(--danger)">PSF ERROR: ${escHtml(err.message)}</span>`;
  } finally {
    if (reqSeq === STATE.psfSeq) {
      STATE.psfLoading = false;
      dom.btnRefreshPsf.disabled = false;
      dom.btnRefreshPsf.textContent = 'Refresh FFT';
    }
  }
}

async function runPolychromaticFan(expectedSeq = null) {
  try {
    const res = await fetch('/api/polychromatic', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scene: STATE.scene, n_waves: 5 }),
    });
    const data = await res.json();
    if (expectedSeq !== null && expectedSeq !== STATE.traceSeq) return;
    if (!res.ok || !data.ok) return;
    STATE.polyResult = data;
    renderAll();
    renderProfileChart();
    const pm = data.metrics || {};
    setStatus(
      `POLYCHROMATIC FAN (${data.n_waves}λ, Δλ=${fmtNum(data.bandwidth_nm, 1)} nm): ` +
      `Δx=${fmtNum(pm.spatial_chirp_mm, 2)} mm · Δf=${fmtNum(pm.longitudinal_shift_mm, 2)} mm · PFT=${fmtNum(pm.pft_fs_per_mm, 0)} fs/mm`
    );
  } catch (_) {}
}

function maybeRefreshPsf() {
  refreshFocalPsf(false);
}

function renderPsfMetrics(el, m, hit) {
  const cards = [
    ['Strehl Ratio', m.strehl !== undefined ? fmtNum(m.strehl, 3) : '-'],
    ['RMS WFE (λ)', m.wfe_rms_waves !== undefined ? `${fmtNum(m.wfe_rms_waves, 3)} λ` : '-'],
    ['RMS WFE (nm)', m.wfe_rms_nm !== undefined ? `${fmtNum(m.wfe_rms_nm, 1)} nm` : '-'],
    ['Airy Radius', m.airy_radius_um !== undefined ? `${fmtNum(m.airy_radius_um, 2)} µm` : '-'],
    ['EE50 Radius', m.ee50_radius_um !== undefined ? `${fmtNum(m.ee50_radius_um, 2)} µm` : '-'],
    ['EE80 Radius', m.ee80_radius_um !== undefined ? `${fmtNum(m.ee80_radius_um, 2)} µm` : '-'],
    ['Effective f/#', m.f_number !== undefined ? `f/${fmtNum(m.f_number, 1)}` : '-'],
    ['Pupil Dia 2w', m.pupil_dia_mm !== undefined ? `${fmtNum(m.pupil_dia_mm, 2)} mm` : (hit && hit.beam_dia_mm ? `${fmtNum(hit.beam_dia_mm, 2)} mm` : '-')],
  ];
  dom.psfMetricsGrid.innerHTML = cards.map(([k, v]) =>
    `<div class="psf-mcard"><div class="mk">${escHtml(k)}</div><div class="mv">${escHtml(v)}</div></div>`
  ).join('');
  if (dom.psfFootnote) {
    const up = m.upstream_zernike || {};
    const hasUp = Object.values(up).some(v => Math.abs(Number(v) || 0) > 1e-4);
    const hasDm = (STATE.scene.elements || []).some(e => e.type === 'deformable_mirror');
    if (hasUp) {
      const srcTag = hasDm ? 'Fixed-pupil DM coupling active' : 'Fixed-pupil upstream wavefront active';
      dom.psfFootnote.textContent =
        `${srcTag} | Upstream Zernike (rad): def=${fmtNum(up.defocus_rad, 2)}, ast=${fmtNum(up.astig_rad, 2)}, ` +
        `ast45=${fmtNum(up.astig45_rad, 2)}, coma=${fmtNum(up.coma_rad, 2)}, sph=${fmtNum(up.spherical_rad, 2)} | ` +
        `Pupil energy ratio=${fmtNum(m.pupil_energy_ratio ?? 1, 4)}`;
    } else {
      dom.psfFootnote.textContent =
        'Left: Diffraction-limited Airy PSF. Right: Zernike-aberrated PSF on fixed upstream pupil (click Close DM Loop or adjust Zernike weights in Inspector).';
    }
  }
}

async function runOptimizeLayout(goal, extraParams = {}) {
  const btn = goal === 'dm_strehl' ? dom.btnCloseDmLoop : (goal === 'beam_walk' ? dom.btnBeamWalk : null);
  const idleLabel = goal === 'dm_strehl' ? 'Close DM Loop' : (goal === 'beam_walk' ? 'Beam Walk' : '');
  const startRev = STATE.sceneRev;
  if (btn) { btn.disabled = true; btn.textContent = 'Optimizing...'; }
  setStatus(`OPTIMIZING LAYOUT (${goal})...`);
  try {
    const res = await fetch('/api/optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scene: STATE.scene, goal, ...extraParams }),
    });
    const data = await res.json();
    if (STATE.sceneRev !== startRev) {
      setStatus('OPTIMIZER RESULT DISCARDED (SCENE CHANGED IN FLIGHT)');
      return;
    }
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (!data.ok) {
      setStatus(`OPTIMIZER ABORTED: ${data.error || 'Unable to converge'}`);
      appendCopilotLog(`[OPTIMIZER | ${goal}] Aborted: ${data.error || 'Unable to converge'}`, 'warn');
      return;
    }
    pushUndoSnapshot();
    STATE.scene = data.scene;
    if (data.trace) STATE.trace = data.trace;
    STATE.psfCacheKey = '';
    onSceneChanged(false, false);
    updateDerivedUI();
    if (data.psf_after && dom.psfImgBox) {
      const psf = data.psf_after;
      if (psf.png_base64) {
        const src = psf.png_base64.startsWith('data:') ? psf.png_base64 : `data:image/png;base64,${psf.png_base64}`;
        dom.psfImgBox.innerHTML = `<img src="${src}" alt="2D FFT Focal PSF (Airy vs Conjugated)" />`;
      }
      const focusEl = (STATE.scene.elements || []).find(e => e.id === data.focus_id);
      const focusHit = (STATE.trace && STATE.trace.hits) ? STATE.trace.hits.find(h => h.element_id === data.focus_id) : {};
      if (focusEl && dom.psfElemSelect) dom.psfElemSelect.value = focusEl.id;
      renderPsfMetrics(focusEl || {}, psf.metrics || {}, focusHit || {});
    }
    const msg = data.message || `Optimized (${goal})`;
    setStatus(`OPTIMIZER OK // ${msg}`);
    appendCopilotLog(`[OPTIMIZER | ${goal}] ${msg}`, 'ok');
  } catch (err) {
    setStatus(`OPTIMIZER ERROR: ${err.message}`);
    appendCopilotLog(`[OPTIMIZER ERROR] ${err.message}`, 'err');
  } finally {
    if (btn) {
      btn.textContent = idleLabel;
      if (goal === 'dm_strehl') updatePsfSelector();
      else renderBomTable();
    }
  }
}

async function triggerExport(endpoint, payload, fallbackName) {
  setStatus(`EXPORTING ${endpoint} ...`);
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try { const j = await res.json(); if (j.error) msg = j.error; } catch (_) {}
      throw new Error(msg);
    }
    const blob = await res.blob();
    const cd = res.headers.get('Content-Disposition') || '';
    const m = cd.match(/filename="?([^"]+)"?/i);
    const fname = m ? m[1] : fallbackName;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fname;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    setStatus(`EXPORTED: ${fname} (${(blob.size / 1024).toFixed(1)} KB)`);
  } catch (err) {
    setStatus(`EXPORT FAILED: ${err.message}`);
  }
}

// =========================================================================
// UI UPDATES (SCENE TREE, INSPECTOR, BOM TABLE, PROFILE CHART)
// =========================================================================
function onSceneChanged(immediateTrace = false, skipLivePush = false) {
  STATE.sceneRev++;
  renderSceneTree();
  renderInspector();
  updatePsfSelector();
  renderAll();
  scheduleTrace(immediateTrace);
  if (!skipLivePush) scheduleLivePush();
}

function scheduleLivePush() {
  clearTimeout(STATE.livePushTimer);
  STATE.livePushTimer = setTimeout(async () => {
    try {
      const res = await fetch('/api/live-scene', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scene: STATE.scene, updated_by: 'ui', note: STATE.scene.name || '' }),
      });
      if (res.ok) {
        const d = await res.json();
        if (d.version) STATE.liveVersion = Math.max(STATE.liveVersion, Number(d.version));
      }
    } catch (_) {}
  }, 400);
}

function appendCopilotLog(text, cls = 'ok', options = []) {
  if (!dom.copilotLog) return;
  const div = document.createElement('div');
  div.className = `cp-entry ${cls}`;
  const bodyEl = document.createElement('div');
  bodyEl.textContent = text;
  div.appendChild(bodyEl);

  if (Array.isArray(options) && options.length) {
    const optBar = document.createElement('div');
    optBar.className = 'cp-options';
    options.forEach((opt, idx) => {
      if (!opt || !opt.label) return;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'cp-opt-btn';
      btn.textContent = `[${idx + 1}] ${opt.label}`;
      btn.addEventListener('click', () => {
        if (Array.isArray(opt.actions) && opt.actions.length) {
          runCopilotCommand(opt.label, opt.actions);
        } else if (opt.prompt) {
          runCopilotCommand(opt.prompt, null);
        }
      });
      optBar.appendChild(btn);
    });
    if (optBar.children.length) div.appendChild(optBar);
  }

  dom.copilotLog.prepend(div);
  while (dom.copilotLog.children.length > 40) {
    dom.copilotLog.lastChild.remove();
  }
}

async function runCopilotCommand(customPrompt = null, directActions = null) {
  if (STATE.copilotBusy) return;
  const prompt = (customPrompt !== null ? customPrompt : (dom.copilotPrompt.value || '')).trim();
  if (!prompt && !directActions) return;
  const mode = dom.copilotMode.value || 'local';
  const llm_config = mode === 'openai' ? {
    base_url: (dom.llmBaseUrl.value || '').trim(),
    model: (dom.llmModel.value || '').trim(),
    api_key: (dom.llmApiKey.value || '').trim(),
  } : {};

  STATE.copilotBusy = true;
  dom.btnRunCopilot.disabled = true;
  dom.btnRunCopilot.textContent = '...';
  setStatus(`COPILOT (${mode.toUpperCase()}): ${prompt}`);
  try {
    const payload = { prompt, mode, scene: STATE.scene, llm_config };
    if (Array.isArray(directActions) && directActions.length) {
      payload.actions = directActions;
    }
    const res = await fetch('/api/copilot', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    const acts = data.actions || [];
    const applied = data.applied !== false;
    if (acts.length > 0 && applied && data.scene) {
      pushUndoSnapshot();
      STATE.scene = data.scene;
      STATE.selectedId = null;
      if (data.live_version) STATE.liveVersion = Math.max(STATE.liveVersion, Number(data.live_version));
      if (acts.some(a => a.op === 'load_preset')) fitToView();
      onSceneChanged(true, true);
    }
    const ver = data.verification || {};
    const missedN = Array.isArray(ver.unhit_detectors) ? ver.unhit_detectors.length : 0;
    const passTag = !applied
      ? `NOT APPLIED — FAILED VERIFICATION (blocked=${ver.blocked_count || 0}, danger=${ver.optical_danger_count || 0}, missed=${missedN})`
      : (ver.passed
        ? 'PHYSICS PASS'
        : `PHYSICS ALERT (blocked=${ver.blocked_count || 0}, danger=${ver.optical_danger_count || 0}, missed=${missedN})`);
    const lines = [
      `[${(data.mode || mode).toUpperCase()} | ${passTag}${data.repair_rounds ? ` · repaired x${data.repair_rounds}` : ''}] > ${prompt}`,
      data.explanation || '',
    ];
    if (data.telemetry_line && !(data.explanation || '').includes(data.telemetry_line)) {
      lines.push(`  [${data.telemetry_line}]`);
    }
    if (data.action_log && data.action_log.length) {
      lines.push(...data.action_log.map(x => `  • ${x}`));
    }
    if (ver.issues && ver.issues.length) {
      lines.push(...ver.issues.map(x => `  ! ${x}`));
    }
    appendCopilotLog(lines.filter(Boolean).join('\n'), ver.passed ? 'ok' : 'warn', data.options || []);
    if (customPrompt === null) dom.copilotPrompt.value = '';
    setStatus(`COPILOT DONE // ${passTag}`);
  } catch (err) {
    appendCopilotLog(`[ERROR] > ${prompt}\n${err.message}`, 'err');
    setStatus(`COPILOT ERROR: ${err.message}`);
  } finally {
    STATE.copilotBusy = false;
    dom.btnRunCopilot.disabled = false;
    dom.btnRunCopilot.textContent = 'RUN';
  }
}

function startLiveSyncPoller() {
  setInterval(async () => {
    if (STATE.dragMode || STATE.copilotBusy) return;
    try {
      const res = await fetch(`/api/live-scene?since=${STATE.liveVersion}`);
      if (!res.ok) return;
      const d = await res.json();
      if (d.changed && d.scene && Number(d.version) > STATE.liveVersion) {
        STATE.liveVersion = Number(d.version);
        if (d.updated_by && d.updated_by !== 'ui') {
          pushUndoSnapshot();
          STATE.scene = d.scene;
          STATE.selectedId = null;
          onSceneChanged(true, true);
          appendCopilotLog(`[MCP SYNC v${d.version}] ${d.note || 'Updated scene externally'}`, 'mcp');
          setStatus(`LIVE SYNC (${d.updated_by.toUpperCase()}): ${d.note || 'Scene updated'}`);
        }
      }
    } catch (_) {}
  }, 2000);
}

function updateDerivedUI() {
  renderSceneTree();
  renderInspectorDiagnosticsOnly();
  renderBomTable();
  renderProfileChart();
  updateSummaryBar();
}

function getWorstHitForElement(eid) {
  if (!STATE.trace || !STATE.trace.hits) return null;
  const order = { BLOCKED: 4, DANGER: 3, WARN: 2, OK: 1 };
  let worst = null;
  for (const h of STATE.trace.hits) {
    if (h.element_id !== eid) continue;
    if (!worst || (order[h.status] || 0) > (order[worst.status] || 0)) worst = h;
  }
  return worst;
}

function renderSceneTree() {
  const elems = STATE.scene.elements || [];
  dom.elemCountTag.textContent = String(elems.length);
  dom.sceneTree.innerHTML = elems.map(e => {
    const meta = TYPE_META[e.type] || { code: e.type.slice(0, 4).toUpperCase() };
    const hit = getWorstHitForElement(e.id);
    const st = hit ? hit.status : '';
    const selCls = e.id === STATE.selectedId ? ' selected' : '';
    return `<div class="tree-row${selCls}" data-eid="${escHtml(e.id)}">
      <span class="tree-type">${escHtml(meta.code)}</span>
      <span class="tree-lbl">${escHtml(e.label || e.id)}</span>
      <span class="st-dot ${escHtml(st)}" title="${escHtml(st || 'NO HIT')}"></span>
    </div>`;
  }).join('');
}

function updatePsfSelector() {
  const focusElems = (STATE.scene.elements || []).filter(e => FOCUS_OPTIC_TYPES.has(e.type));
  dom.dockFocusBadge.textContent = `${focusElems.length} OPTICS`;
  const cur = dom.psfElemSelect.value;
  dom.psfElemSelect.innerHTML = focusElems.map(e => {
    const rawLbl = `${e.label || e.id} (${e.id})`;
    const shortLbl = rawLbl.length > 34 ? rawLbl.slice(0, 33) + '…' : rawLbl;
    return `<option value="${escHtml(e.id)}" title="${escHtml(rawLbl)}">${escHtml(shortLbl)}</option>`;
  }).join('');
  const sel = getSelectedElement();
  if (sel && FOCUS_OPTIC_TYPES.has(sel.type)) {
    dom.psfElemSelect.value = sel.id;
  } else if (focusElems.some(e => e.id === cur)) {
    dom.psfElemSelect.value = cur;
  }
  if (dom.btnCloseDmLoop) {
    const hasDm = (STATE.scene.elements || []).some(e => e.type === 'deformable_mirror');
    dom.btnCloseDmLoop.disabled = !hasDm || !focusElems.length;
    dom.btnCloseDmLoop.title = hasDm
      ? 'Closed-loop DM Zernike conjugation on fixed pupil'
      : 'Add a Deformable Mirror (DM) upstream of a focusing optic to close the AO loop';
  }
  updateDetectorSelectors();
}

function updateDetectorSelectors() {
  const elems = STATE.scene.elements || [];
  const dets = elems.filter(e => e.type === 'camera' || e.type === 'target');
  const pool = dets.length ? dets : elems.filter(e => e.type !== 'laser_source' && e.type !== 'chamber');
  const htmlOpts = pool.map(e => {
    const rawLbl = `${e.label || e.id} (${e.id})`;
    const shortLbl = rawLbl.length > 26 ? rawLbl.slice(0, 25) + '…' : rawLbl;
    return `<option value="${escHtml(e.id)}" title="${escHtml(rawLbl)}">${escHtml(shortLbl)}</option>`;
  }).join('');
  for (const selEl of [dom.tolDetSelect, dom.bcDetSelect]) {
    if (!selEl) continue;
    const prev = selEl.value;
    selEl.innerHTML = htmlOpts;
    if (pool.some(e => e.id === prev)) {
      selEl.value = prev;
    } else if (pool.length) {
      selEl.value = pool[pool.length - 1].id;
    }
  }
}

function updateSummaryBar() {
  const s = (STATE.trace && STATE.trace.summary) || {};
  const warns = Number(s.warnings_count || 0);
  const dangers = Number(s.dangers_count || 0);
  const blocked = Number(s.blocked_count || 0);
  const mountColl = Number(s.mount_collision_count || 0);
  const tightMount = Number(s.tight_mount_count || 0);
  const beamClr = Number(s.beam_clearance_count || 0);
  const ghostCnt = Number(s.ghost_hazard_count || 0);
  const mech = (STATE.trace && STATE.trace.mechanical_audit) || {};
  const beamClips = (mech.beam_clearances || []).filter(b => b.severity === 'CLIP').length;
  const ghostDangers = (mech.ghost_hazards || []).filter(g => g.severity === 'DANGER').length;
  const totalDanger = dangers + blocked + mountColl + beamClips + ghostDangers;
  const totalWarn = warns + tightMount + Math.max(0, beamClr - beamClips) + Math.max(0, ghostCnt - ghostDangers);

  dom.hudOpl.textContent = `OPL: ${fmtNum(s.total_opl_mm, 1)} mm`;
  dom.sbWaist.textContent = `Min Waist: ${s.min_waist_um ? fmtNum(s.min_waist_um, 1) + ' µm' : '-'}`;
  dom.sbIntensity.textContent = `Peak I: ${s.max_intensity_w_cm2 ? fmtSci(s.max_intensity_w_cm2, 2) + ' W/cm²' : '-'}`;
  dom.sbA0.textContent = `Max a0: ${s.max_a0 ? fmtSci(s.max_a0, 2) : '-'}`;
  dom.sbAlerts.textContent = `Warn: ${totalWarn} · Danger: ${totalDanger}${mountColl || beamClr ? ` · Clr: ${mountColl + beamClr}` : ''}${ghostCnt ? ` · Ghost: ${ghostCnt}` : ''}`;

  if (totalDanger > 0) {
    dom.dockAlertBadge.className = 'dock-badge danger';
    dom.dockAlertBadge.textContent = `${totalDanger} DANGER`;
  } else if (totalWarn > 0) {
    dom.dockAlertBadge.className = 'dock-badge warn';
    dom.dockAlertBadge.textContent = `${totalWarn} WARN`;
  } else {
    dom.dockAlertBadge.className = 'dock-badge ok';
    dom.dockAlertBadge.textContent = 'ALL OK';
  }
  dom.dockSummaryText.textContent = `OPL ${fmtNum(s.total_opl_mm, 1)} mm | Min 2w0 ${s.min_waist_um ? fmtNum(s.min_waist_um * 2, 1) + ' µm' : '-'}`;
}

function renderInspector() {
  const el = getSelectedElement();
  if (!el) {
    dom.inspSelTag.textContent = 'TABLE';
    const t = STATE.scene.table || { width_mm: 1200, height_mm: 600, grid_mm: 25 };
    const normLidtMode = (m) => {
      const k = String(m || '1-on-1').trim().toLowerCase().replace(/_/g, '-').replace(/ /g, '-');
      return ['s-on-1', 'son1', 'multi', 'multishot', 'multi-shot', 'fatigue'].includes(k) ? 'S-on-1' : '1-on-1';
    };
    const hsVal = Math.min(10, Math.max(1, Number(t.hotspot_factor) || 1.0));
    const lmVal = normLidtMode(t.lidt_mode);
    dom.inspectorBody.innerHTML = `
      <div class="insp-sec">
        <div class="insp-sec-hdr"><span>OPTICAL TABLE PROPERTIES</span><span>M6 METRIC</span></div>
        <div class="insp-grid">
          <label class="insp-lbl">Scene Name</label>
          <input class="insp-inp" id="tblName" type="text" value="${escHtml(STATE.scene.name || '')}" />
          <label class="insp-lbl">Width (mm)</label>
          <input class="insp-inp" id="tblW" type="number" step="25" min="200" max="6000" value="${escHtml(t.width_mm)}" />
          <label class="insp-lbl">Height (mm)</label>
          <input class="insp-inp" id="tblH" type="number" step="25" min="200" max="4000" value="${escHtml(t.height_mm)}" />
          <label class="insp-lbl">Hole Grid (mm)</label>
          <input class="insp-inp" id="tblG" type="number" step="5" min="5" max="100" value="${escHtml(t.grid_mm || 25)}" />
          <label class="insp-lbl">Hotspot (×)</label>
          <input class="insp-inp" id="tblHotspot" type="number" step="0.1" min="1.0" max="10.0" value="${escHtml(hsVal)}" title="Near-field modulation factor (1.0 ideal, 1.5 lab, 2.0 conservative)" />
          <label class="insp-lbl">LIDT Mode</label>
          <select class="insp-sel" id="tblLidtMode">
            <option value="1-on-1" ${lmVal !== 'S-on-1' ? 'selected' : ''}>1-on-1 (Single Shot)</option>
            <option value="S-on-1" ${lmVal === 'S-on-1' ? 'selected' : ''}>S-on-1 (Multi-Shot ×0.70)</option>
          </select>
        </div>
      </div>
      <div class="insp-sec">
        <div class="insp-sec-hdr"><span>QUICK GUIDE</span><span>CAD</span></div>
        <div style="padding:8px;font-size:11px;color:var(--muted);line-height:1.6">
          • Click an element on the canvas to select and drag<br>
          • Drag the front-normal <strong style="color:var(--accent)">n̂ handle</strong> to rotate<br>
          • Hold <strong>Shift</strong> while rotating for 5° snap<br>
          • Press <strong>M</strong> to measure distance and angle between two points<br>
          • Rear-side incidence on hatched mirror substrates is <strong>BLOCKED (0% transmission)</strong>
        </div>
      </div>`;
    const bindTbl = () => {
      pushUndoSnapshot();
      STATE.scene.name = $('tblName').value;
      STATE.scene.table.width_mm = Math.max(200, Number($('tblW').value) || 1200);
      STATE.scene.table.height_mm = Math.max(200, Number($('tblH').value) || 600);
      STATE.scene.table.grid_mm = Math.max(5, Number($('tblG').value) || 25);
      STATE.scene.table.hotspot_factor = Number($('tblHotspot').value) || 1.0;
      STATE.scene.table.lidt_mode = $('tblLidtMode').value || '1-on-1';
      onSceneChanged(false);
    };
    ['tblName', 'tblW', 'tblH', 'tblG', 'tblHotspot', 'tblLidtMode'].forEach(id => $(id).addEventListener('change', bindTbl));
    return;
  }

  dom.inspSelTag.textContent = el.id.toUpperCase();
  const p = el.params || (el.params = {});
  const meta = TYPE_META[el.type] || { name: el.type };

  const otherElems = (STATE.scene.elements || []).filter(o => o.id !== el.id && o.type !== 'chamber');
  const aimOptions = otherElems.map(o => `<option value="${escHtml(o.id)}">${escHtml(o.label)} (${escHtml(o.x)}, ${escHtml(o.y)})</option>`).join('');

  // Build type-specific param rows
  const paramRows = [];
  const addP = (key, label, type = 'number', step = 'any') => {
    const val = p[key] ?? '';
    if (type === 'bool') {
      paramRows.push(`<label class="insp-lbl">${label}</label><input class="insp-inp" data-pkey="${key}" type="checkbox" style="width:16px" ${val ? 'checked' : ''} />`);
    } else if (type === 'role') {
      const roles = ['main_focus', 'beam_profiler', 'interferometer', 'shwfs', 'beam_dump'];
      paramRows.push(`<label class="insp-lbl">${label}</label><select class="insp-sel" data-pkey="${key}">${roles.map(r => `<option value="${r}" ${val === r ? 'selected' : ''}>${r}</option>`).join('')}</select>`);
    } else if (type === 'material') {
      const mats = ['fused_silica', 'bk7', 'caf2', 'sapphire', 'air', 'vacuum'];
      const curM = val || 'fused_silica';
      paramRows.push(`<label class="insp-lbl">${label}</label><select class="insp-sel" data-pkey="${key}">${mats.map(m => `<option value="${m}" ${curM === m ? 'selected' : ''}>${m}</option>`).join('')}</select>`);
    } else if (type === 'pol') {
      const pols = ['P', 'S', '+45', '-45', 'RCP', 'LCP'];
      const curP = String(val || 'P').toUpperCase();
      paramRows.push(`<label class="insp-lbl">${label}</label><select class="insp-sel" data-pkey="${key}">${pols.map(pm => `<option value="${pm}" ${curP === pm ? 'selected' : ''}>${pm}</option>`).join('')}</select>`);
    } else if (type === 'retarder') {
      const curR = String(val || 'qwp').toLowerCase();
      paramRows.push(`<label class="insp-lbl">${label}</label><select class="insp-sel" data-pkey="${key}"><option value="qwp" ${curR === 'qwp' ? 'selected' : ''}>QWP (λ/4)</option><option value="hwp" ${curR === 'hwp' ? 'selected' : ''}>HWP (λ/2)</option></select>`);
    } else if (type === 'coating') {
      const curC = String(val || 'fixed').toLowerCase();
      paramRows.push(`<label class="insp-lbl">${label}</label><select class="insp-sel" data-pkey="${key}"><option value="fixed" ${curC !== 'fresnel' ? 'selected' : ''}>Fixed R/T</option><option value="fresnel" ${curC === 'fresnel' ? 'selected' : ''}>Fresnel (Pol)</option></select>`);
    } else if (type === 'lens_shape') {
      const curS = String(val || 'biconvex').toLowerCase();
      paramRows.push(`<label class="insp-lbl">${label}</label><select class="insp-sel" data-pkey="${key}"><option value="biconvex" ${curS !== 'plano_convex' ? 'selected' : ''}>Biconvex</option><option value="plano_convex" ${curS === 'plano_convex' ? 'selected' : ''}>Plano-Convex</option></select>`);
    } else {
      paramRows.push(`<label class="insp-lbl">${label}</label><input class="insp-inp" data-pkey="${key}" type="number" step="${step}" value="${escHtml(val)}" />`);
    }
  };

  if (el.type === 'laser_source') {
    addP('wavelength_nm', 'λ (nm)', 'number', '1');
    addP('bandwidth_nm', 'Bandwidth Δλ (nm)', 'number', '1');
    addP('polarization', 'Polarization', 'pol');
    addP('energy_mj', 'Energy (mJ)', 'number', '0.1');
    addP('pulse_fs', 'Pulse τ (fs)', 'number', '1');
    addP('initial_gdd_fs2', 'Init GDD (fs²)', 'number', '50');
    addP('w0_mm', 'Waist w0 (mm)', 'number', '0.1');
    addP('z0_mm', 'Waist z0 (mm)', 'number', '1');
    addP('m2', 'M² Factor', 'number', '0.05');
    addP('rep_hz', 'Rep Rate (Hz)', 'number', '1');
  } else if (el.type === 'd_mirror') {
    addP('cut_fraction', 'D-Cut Frac', 'number', '0.05');
    addP('reflectivity_pct', 'Reflect (%)', 'number', '0.2');
  } else if (el.type === 'deformable_mirror') {
    addP('reflectivity_pct', 'Reflect (%)', 'number', '0.2');
    addP('defocus_rad', 'DM Defocus (rad)', 'number', '0.05');
    addP('astig_rad', 'DM Astig 0° (rad)', 'number', '0.05');
    addP('astig45_rad', 'DM Astig 45° (rad)', 'number', '0.05');
    addP('coma_rad', 'DM Coma (rad)', 'number', '0.05');
    addP('spherical_rad', 'DM Spherical (rad)', 'number', '0.05');
  } else if (el.type === 'focusing_mirror') {
    addP('reflectivity_pct', 'Reflect (%)', 'number', '0.2');
    addP('defocus_rad', 'Defocus (rad)', 'number', '0.05');
    addP('astig_rad', 'Astig 0° (rad)', 'number', '0.05');
    addP('astig45_rad', 'Astig 45° (rad)', 'number', '0.05');
    addP('coma_rad', 'Coma (rad)', 'number', '0.05');
    addP('spherical_rad', 'Spherical (rad)', 'number', '0.05');
  } else if (el.type === 'pbs') {
    addP('T_p_pct', 'P Trans (%)', 'number', '0.5');
    addP('R_s_pct', 'S Refl (%)', 'number', '0.5');
    addP('extinction_ratio', 'Ext. Ratio', 'number', '100');
    addP('material', 'Substrate', 'material');
  } else if (el.type === 'waveplate') {
    addP('retarder', 'Retarder', 'retarder');
    addP('fast_axis_deg', 'Fast Axis (°)', 'number', '2.5');
    addP('transmission_pct', 'Trans. (%)', 'number', '0.2');
    addP('material', 'Substrate', 'material');
  } else if (el.type === 'grating') {
    addP('groove_density_lpmm', 'Grooves (l/mm)', 'number', '100');
    addP('order', 'Order m', 'number', '1');
    addP('reflectivity_pct', 'Efficiency (%)', 'number', '1');
  } else if (el.type === 'hole_mirror') {
    addP('hole_dia_mm', 'Hole Ø (mm)', 'number', '1');
    addP('reflectivity_pct', 'Reflect (%)', 'number', '0.5');
  } else if (el.type === 'prism') {
    addP('apex_deg', 'Apex A (°)', 'number', '1');
    addP('material', 'Material', 'material');
    addP('deflect_sign', 'Sign (+1/-1)', 'number', '2');
    addP('transmission_pct', 'Trans. (%)', 'number', '0.5');
  } else if (el.type === 'etalon') {
    addP('thickness_um', 'Thick d (µm)', 'number', '5');
    addP('n_eff', 'Index n_eff', 'number', '0.02');
    addP('reflectivity_pct', 'Mirror R (%)', 'number', '1');
    addP('transmission_pct', 'Peak T (%)', 'number', '1');
    addP('material', 'Substrate', 'material');
  } else if (el.type === 'filter') {
    addP('material', 'Substrate', 'material');
    addP('fwhm_nm', 'FWHM (nm)', 'number', '0.1');
    addP('cavities', 'Cavities (1-4)', 'number', '1');
    addP('n_eff', 'Index n_eff', 'number', '0.05');
    addP('transmission_pct', 'Trans. (%)', 'number', '1');
    addP('is_isolator', 'Faraday Isolator', 'bool');
  } else if (el.type === 'oap') {
    addP('efl_mm', 'EFL (mm)', 'number', '5');
    addP('oaa_deg', 'OAA (°)', 'number', '5');
    addP('deflect_sign', 'Sign (+1/-1)', 'number', '2');
    addP('defocus_rad', 'Defocus (rad)', 'number', '0.05');
    addP('astig_rad', 'Astig 0° (rad)', 'number', '0.05');
    addP('astig45_rad', 'Astig 45° (rad)', 'number', '0.05');
    addP('coma_rad', 'Coma (rad)', 'number', '0.05');
    addP('spherical_rad', 'Spherical (rad)', 'number', '0.05');
  } else if (el.type === 'beamsplitter') {
    addP('coating', 'Coating', 'coating');
    addP('material', 'Substrate', 'material');
    addP('R_pct', 'Reflect R (%)', 'number', '1');
    addP('T_pct', 'Transmit T (%)', 'number', '1');
  } else if (el.type === 'lens') {
    addP('material', 'Material', 'material');
    addP('achromatic', 'Achromatic', 'bool');
    addP('lens_shape', 'Lens Shape', 'lens_shape');
    addP('ar_reflectivity_pct', 'AR Ghost (%)', 'number', '0.1');
    addP('na', 'NA', 'number', '0.01');
    addP('is_objective', 'Objective', 'bool');
    addP('transmission_pct', 'Trans. (%)', 'number', '0.5');
    addP('defocus_rad', 'Defocus (rad)', 'number', '0.05');
    addP('astig_rad', 'Astig 0° (rad)', 'number', '0.05');
    addP('astig45_rad', 'Astig 45° (rad)', 'number', '0.05');
    addP('coma_rad', 'Coma (rad)', 'number', '0.05');
    addP('spherical_rad', 'Spherical (rad)', 'number', '0.05');
  } else if (el.type === 'camera' || el.type === 'target') {
    addP('sensor_width_mm', 'Sensor W (mm)', 'number', '0.1');
    addP('pixel_um', 'Pixel (µm)', 'number', '0.1');
    addP('bit_depth', 'Bit Depth', 'number', '1');
    addP('role', 'Role', 'role');
  } else if (el.type === 'chamber') {
    addP('width_mm', 'Chamber W (mm)', 'number', '25');
    addP('height_mm', 'Chamber H (mm)', 'number', '25');
  }

  const angleTitle = el.type === 'laser_source' ? 'Beam Dir (°)' : (REFLECTOR_TYPES.has(el.type) ? 'Normal n̂ (°)' : 'Angle (°)');
  const eflForSnap = el.focal_length_mm ?? (el.type === 'oap' ? p.efl_mm : null);
  const eflSnap = FOCUS_OPTIC_TYPES.has(el.type) ? snapStandardEflLocal(eflForSnap) : null;
  const eflSnapRowHtml = (eflSnap && !eflSnap.is_standard) ? `
    <div class="efl-snap-row">
      <span>Non-std EFL (${eflSnap.delta_pct >= 0 ? '+' : ''}${eflSnap.delta_pct.toFixed(1)}%)</span>
      <button id="btnSnapEfl" type="button" class="efl-snap-btn" title="Snap to standard metric catalog EFL and preserve collimation">Snap → ${eflSnap.nearest_mm} mm</button>
    </div>` : '';

  dom.inspectorBody.innerHTML = `
    <div class="insp-sec">
      <div class="insp-sec-hdr"><span>GEOMETRY // ${escHtml(meta.name)}</span><span>${escHtml(el.type)}</span></div>
      <div class="insp-grid">
        <label class="insp-lbl">Label</label>
        <input class="insp-inp" data-field="label" type="text" value="${escHtml(el.label || '')}" />
        <label class="insp-lbl">X (mm)</label>
        <input class="insp-inp" data-field="x" type="number" step="1" value="${escHtml(el.x)}" />
        <label class="insp-lbl">Y (mm)</label>
        <input class="insp-inp" data-field="y" type="number" step="1" value="${escHtml(el.y)}" />
        <label class="insp-lbl">${escHtml(angleTitle)}</label>
        <input class="insp-inp" data-field="angle_deg" type="number" step="0.5" value="${escHtml(el.angle_deg)}" />
        <label class="insp-lbl">Diameter (mm)</label>
        <input class="insp-inp" data-field="diameter_mm" type="number" step="0.5" min="2" value="${escHtml(el.diameter_mm ?? 50.8)}" />
        <label class="insp-lbl">Clear Ap. (mm)</label>
        <input class="insp-inp" data-field="clear_aperture_mm" type="number" step="${el.type === 'aperture' ? 'any' : '0.5'}" min="${el.type === 'aperture' ? '0.005' : '0.5'}" value="${escHtml(el.clear_aperture_mm ?? 45.0)}" />
        <label class="insp-lbl">Thickness (mm)</label>
        <input class="insp-inp" data-field="thickness_mm" type="number" step="0.5" min="1" value="${escHtml(el.thickness_mm ?? 8.0)}" />
        <label class="insp-lbl">Focal f (mm)</label>
        <input class="insp-inp" data-field="focal_length_mm" type="number" step="5" placeholder="null (flat)" value="${escHtml(el.focal_length_mm ?? '')}" />
        ${eflSnapRowHtml}
        <label class="insp-lbl">LIDT (J/cm²)</label>
        <input class="insp-inp" data-field="lidt_j_cm2" type="number" step="0.05" min="0.001" value="${escHtml(el.lidt_j_cm2 ?? 1.0)}" />
      </div>
    </div>

    ${paramRows.length ? `
    <div class="insp-sec">
      <div class="insp-sec-hdr"><span>OPTICAL PARAMETERS</span><span>PARAMS</span></div>
      <div class="insp-grid">${paramRows.join('')}</div>
    </div>` : ''}

    ${(REFLECTOR_TYPES.has(el.type) || el.type === 'beamsplitter' || el.type === 'pbs' || el.type === 'laser_source') && otherElems.length ? `
    <div class="insp-sec">
      <div class="insp-sec-hdr"><span>AUTO-AIM REFLECTION SOLVER</span><span>θr = θi</span></div>
      <div class="aim-row">
        <select id="aimTargetSel" class="insp-sel">${aimOptions}</select>
        <button id="btnAutoAim" class="tb-btn accent">Auto-Aim</button>
      </div>
    </div>` : ''}

    <div class="insp-sec">
      <div class="insp-sec-hdr"><span>HIT DIAGNOSTICS</span><span id="diagStatusTag">-</span></div>
      <div id="diagBox"></div>
    </div>

    <div class="insp-sec">
      <div class="insp-actions">
        <button id="btnInspDup" class="tb-btn">Duplicate [Ctrl+D]</button>
        <button id="btnInspDel" class="tb-btn danger">Delete [Del]</button>
      </div>
    </div>
  `;

  // Bind geometry fields
  dom.inspectorBody.querySelectorAll('[data-field]').forEach(inp => {
    inp.addEventListener('change', () => {
      pushUndoSnapshot();
      const f = inp.dataset.field;
      if (f === 'label') {
        el.label = inp.value;
      } else if (f === 'focal_length_mm') {
        el.focal_length_mm = inp.value.trim() === '' ? null : Number(inp.value);
      } else if (f === 'angle_deg') {
        el.angle_deg = normAngle(inp.value);
      } else {
        el[f] = Number(inp.value);
      }
      onSceneChanged(true);
    });
  });

  // Bind params fields
  dom.inspectorBody.querySelectorAll('[data-pkey]').forEach(inp => {
    inp.addEventListener('change', () => {
      pushUndoSnapshot();
      const k = inp.dataset.pkey;
      if (inp.type === 'checkbox') p[k] = inp.checked;
      else if (inp.tagName === 'SELECT') p[k] = inp.value;
      else p[k] = Number(inp.value);
      STATE.psfCacheKey = '';
      onSceneChanged(true);
    });
  });

  const btnAim = $('btnAutoAim');
  if (btnAim) {
    btnAim.addEventListener('click', () => autoAimSelectedTo($('aimTargetSel').value));
  }
  const btnSnapEfl = $('btnSnapEfl');
  if (btnSnapEfl) {
    btnSnapEfl.addEventListener('click', () => {
      runCopilotCommand(
        `Snap '${el.id}' to standard catalog focal length`,
        [{ op: 'snap_standard_efl', target: el.id, reposition: true }]
      );
    });
  }
  $('btnInspDup').addEventListener('click', duplicateSelected);
  $('btnInspDel').addEventListener('click', deleteSelected);

  renderInspectorDiagnosticsOnly();
}

function renderInspectorDiagnosticsOnly() {
  const el = getSelectedElement();
  const diagBox = $('diagBox');
  const stTag = $('diagStatusTag');
  if (!el || !diagBox) return;

  const hit = getWorstHitForElement(el.id);
  const mech = (STATE.trace && STATE.trace.mechanical_audit) || {};
  const elColls = (mech.mount_collisions || []).filter(c => c.a_id === el.id || c.b_id === el.id);
  const elClrs = (mech.beam_clearances || []).filter(b => b.element_id === el.id);
  const mechNotes = [
    ...elColls.map(c => {
      const other = c.a_id === el.id ? c.b_label : c.a_label;
      return c.severity === 'COLLISION'
        ? `MOUNT COLLISION with ${other} (overlap ${Math.abs(c.gap_mm).toFixed(1)} mm)`
        : `Tight mount gap to ${other} (${c.gap_mm.toFixed(1)} mm < 8 mm)`;
    }),
    ...elClrs.map(b => (
      b.severity === 'CLIP'
        ? `Passing beam edge CLIP (${b.clearance_mm.toFixed(2)} mm, w=${b.beam_radius_mm.toFixed(2)} mm)`
        : `Tight passing-beam clearance (${b.clearance_mm.toFixed(2)} mm < 5 mm)`
    )),
  ];

  if (!hit) {
    if (stTag) {
      stTag.textContent = elColls.some(c => c.severity === 'COLLISION') ? 'COLLIDE' : (mechNotes.length ? 'TIGHT' : 'NO HIT');
      stTag.style.color = elColls.some(c => c.severity === 'COLLISION') ? 'var(--danger)' : (mechNotes.length ? 'var(--warn)' : 'var(--muted)');
    }
    const mHtml = mechNotes.map(n => `<div>• ${escHtml(n)}</div>`).join('');
    diagBox.innerHTML = `<div style="padding:7px;font-family:var(--mono);font-size:10.5px;color:var(--muted)">No ray intersection</div>${mHtml ? `<div class="diag-notes">${mHtml}</div>` : ''}`;
    return;
  }
  if (stTag) {
    stTag.textContent = hit.status;
    stTag.style.color = hit.status === 'OK' ? 'var(--ok)' : (hit.status === 'WARN' ? 'var(--warn)' : 'var(--danger)');
  }
  const notes = [...(hit.notes || []), ...mechNotes].map(n => `<div>• ${escHtml(n)}</div>`).join('');
  const doseLabel = hit.cw ? 'CW Irradiance' : 'Peak Fluence';
  const doseVal = hit.cw
    ? `${fmtSci(hit.peak_irradiance_w_cm2, 3)} W/cm²`
    : `${fmtSci(hit.peak_fluence_j_cm2, 3)} J/cm²`;
  const limLabel = hit.cw ? 'CW Limit' : 'LIDT Ratio';
  const bCls = (hit.b_integral_rad || 0) >= 3.0 ? 'DANGER' : ((hit.b_integral_rad || 0) >= 1.0 ? 'WARN' : '');
  const sa = hit.sampling_audit || null;
  const saRow = sa ? `
      <span class="diag-k">Nyquist λf/#/p</span><span class="diag-v ${sa.undersampled ? 'WARN' : 'OK'}">${fmtNum(sa.nyquist_ratio, 2)}× (${fmtNum(sa.spot_dia_px, 1)} px)</span>` : '';
  const polRow = hit.pol_label ? `
      <span class="diag-k">Polarization</span><span class="diag-v">${escHtml(hit.pol_label)} (P ${Math.round((hit.pol_p_frac || 0) * 100)}%)</span>` : '';
  const ast = hit.astig_audit || null;
  const astRow = ast ? `
      <span class="diag-k">Coddington Δz</span><span class="diag-v ${ast.severe ? 'WARN' : ''}">${ast.delta_z_astig_mm >= 0 ? '+' : ''}${fmtNum(ast.delta_z_astig_mm, 2)} mm (${fmtNum(ast.astig_over_zr, 1)}×zR)</span>` : '';
  const fa = hit.filter_audit || null;
  const faRow = (fa && fa.ind_wfe_rms_nm !== undefined) ? `
      <span class="diag-k">Filter IndWFE</span><span class="diag-v ${fa.warn_wfe ? 'WARN' : 'OK'}">${fmtNum(fa.ind_wfe_rms_nm, 1)} nm (S≈${fmtNum(fa.est_strehl, 2)})</span>` : '';
  const dmA = hit.dm_audit || null;
  const dmRow = dmA ? `
      <span class="diag-k">DM OPD / Elong</span><span class="diag-v ${dmA.warn_oblique || dmA.warn_underfill ? 'WARN' : 'OK'}">${fmtNum(dmA.opd_efficiency_pct, 1)}% · ${fmtNum(dmA.footprint_elongation, 2)}× (${fmtNum(dmA.ca_fill_pct, 0)}% CA)</span>` : '';
  const dofItem = (mech.alignment_dof || []).find(r => r.element_id === el.id) || null;
  const dofCls = dofItem ? (dofItem.status === 'OK' ? 'OK' : (dofItem.status === 'SHORT_LEVER' ? 'WARN' : 'DANGER')) : '';
  const dofTxt = dofItem
    ? (dofItem.lever_arm_mm !== null && dofItem.lever_arm_mm !== undefined
      ? `${dofItem.status} (${fmtNum(dofItem.lever_arm_mm, 0)} mm)`
      : `${dofItem.status} (${dofItem.steering_count || 0}/2)`)
    : '';
  const dofRow = dofItem ? `
      <span class="diag-k">Align DOF</span><span class="diag-v ${dofCls}">${escHtml(dofTxt)}</span>` : '';
  diagBox.innerHTML = `
    <div class="diag-kv">
      <span class="diag-k">Incidence θi</span><span class="diag-v">${fmtNum(hit.inc_angle_deg, 2)}°</span>
      <span class="diag-k">Beam Dia 2w</span><span class="diag-v">${fmtNum(hit.beam_dia_mm, 2)} mm</span>
      <span class="diag-k">CA Fill</span><span class="diag-v ${hit.ca_fill_pct > 75 ? 'WARN' : ''}">${fmtNum(hit.ca_fill_pct, 1)}%</span>
      <span class="diag-k">${doseLabel}</span><span class="diag-v">${doseVal}</span>
      <span class="diag-k">${limLabel}</span><span class="diag-v ${escHtml(hit.status)}">${fmtNum(hit.lidt_pct, 1)}%</span>
      ${polRow}
      ${saRow}
      ${astRow}
      ${faRow}
      ${dmRow}
      ${dofRow}
      <span class="diag-k">OPL</span><span class="diag-v">${fmtNum(hit.opl_mm, 1)} mm</span>
      <span class="diag-k">Cum. GDD</span><span class="diag-v">${hit.gdd_fs2 !== undefined ? fmtNum(hit.gdd_fs2, 1) + ' fs²' : '-'}</span>
      <span class="diag-k">B-Integral</span><span class="diag-v ${bCls}">${hit.b_integral_rad !== undefined ? fmtNum(hit.b_integral_rad, 3) + ' rad' : '-'}</span>
    </div>
    ${notes ? `<div class="diag-notes">${notes}</div>` : ''}`;
}

function renderBomTable() {
  if (dom.dofChips) {
    const dofList = (STATE.trace && STATE.trace.mechanical_audit && STATE.trace.mechanical_audit.alignment_dof) || [];
    if (!dofList.length) {
      dom.dofChips.innerHTML = '<span style="color:var(--muted)">No critical alignment optics on active beam</span>';
    } else {
      dom.dofChips.innerHTML = dofList.map(r => {
        const st = r.status || 'OK';
        const stCls = (st === 'OK' || st === 'SHORT_LEVER' || st === 'UNDERDETERMINED') ? st : '';
        const detail = (r.lever_arm_mm !== null && r.lever_arm_mm !== undefined)
          ? `${(r.steering_mirrors || []).slice(-2).join('+')} · ${fmtNum(r.lever_arm_mm, 0)} mm`
          : `${r.steering_count || 0}/2 mirrors`;
        return `<span class="dof-chip ${stCls}" role="button" tabindex="0" data-eid="${escHtml(r.element_id)}" title="${escHtml(r.message || '')}"><strong>${escHtml(r.element_id)}</strong> ${escHtml(st)} (${escHtml(detail)})</span>`;
      }).join('');
    }
  }
  if (dom.btnBeamWalk) {
    const els = STATE.scene.elements || [];
    const hasSource = els.some(e => e.type === 'laser_source');
    const nSteer = els.filter(e => e.type === 'flat_mirror' || e.type === 'd_mirror').length;
    const nOptics = els.filter(e => e.type !== 'laser_source' && e.type !== 'chamber').length;
    const canWalk = hasSource && nSteer >= 2 && nOptics >= 4;
    dom.btnBeamWalk.disabled = !canWalk;
    dom.btnBeamWalk.title = canWalk
      ? 'Run analytical 2-mirror kinematic beam-walk alignment solver'
      : 'Requires a laser source, at least 2 steering mirrors (M1 + M2), and 2 target optics';
  }
  const rows = (STATE.trace && STATE.trace.bom) || [];
  if (!rows.length) {
    dom.bomTbody.innerHTML = '<tr><td colspan="14" style="text-align:center;color:var(--muted);padding:14px">No BOM entries</td></tr>';
    return;
  }
  dom.bomTbody.innerHTML = rows.map(b => {
    const sel = b.id === STATE.selectedId ? ' class="selected"' : '';
    const st = b.status || 'OK';
    const doseCell = b.cw
      ? (b.irradiance_w_cm2 !== null && b.irradiance_w_cm2 !== undefined ? `${fmtSci(b.irradiance_w_cm2, 2)} W/cm²` : '-')
      : (b.fluence_j_cm2 !== null && b.fluence_j_cm2 !== undefined ? fmtSci(b.fluence_j_cm2, 2) : '-');
    return `<tr${sel} data-eid="${escHtml(b.id)}">
      <td>${escHtml(b.id)}</td>
      <td style="font-weight:700;color:var(--text-bright)">${escHtml(b.label)}</td>
      <td style="color:var(--muted)">${escHtml(b.type)}</td>
      <td>${fmtNum(b.x_mm, 1)}</td>
      <td>${fmtNum(b.y_mm, 1)}</td>
      <td>${escHtml(b.hole_idx || '-')}</td>
      <td>${fmtNum(b.angle_deg, 1)}°</td>
      <td>${fmtNum(b.diameter_mm, 1)} / ${Number(b.ca_mm) < 0.5 ? fmtNum(b.ca_mm, 3) : fmtNum(b.ca_mm, 1)}</td>
      <td>${b.focal_length_mm ? fmtNum(b.focal_length_mm, 1) : '-'}</td>
      <td>${b.beam_dia_mm !== null && b.beam_dia_mm !== undefined ? fmtNum(b.beam_dia_mm, 2) : '-'}</td>
      <td>${doseCell}</td>
      <td>${b.lidt_pct !== null && b.lidt_pct !== undefined ? fmtNum(b.lidt_pct, 1) + '%' : '-'}</td>
      <td><span class="st-pill ${escHtml(st)}">${escHtml(st)}</span></td>
      <td style="color:var(--muted)">${escHtml(b.part_hint || '-')}</td>
    </tr>`;
  }).join('');
}

// =========================================================================
// REAL-TIME DUAL-AXIS w(z) & Fluence(z) PROFILE CHART
// =========================================================================
function renderProfileChart() {
  const canvas = dom.profileCanvas;
  const parent = canvas.parentElement;
  if (!parent) return;
  const pRect = parent.getBoundingClientRect();
  const W = Math.max(40, Math.floor(pRect.width - 220));
  const H = Math.max(40, Math.floor(pRect.height));
  if (pRect.width < 260 || pRect.height < 40) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = `${W}px`;
  canvas.style.height = `${H}px`;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = '#0e1319';
  ctx.fillRect(0, 0, W, H);

  const pts = (STATE.trace && STATE.trace.profile) || [];
  const summary = (STATE.trace && STATE.trace.summary) || {};

  // Right stats panel
  const isCw = Boolean(summary.cw);
  const fmtDur = t => (t >= 1e6 ? `${(t / 1e6).toFixed(2)} ns` : (t >= 1e4 ? `${(t / 1e3).toFixed(2)} ps` : `${fmtNum(t, 1)} fs`));
  const tauStr = isCw ? 'CW' : `${fmtDur(summary.initial_pulse_fs || 0)}→${fmtDur(summary.output_pulse_fs || 0)}`;
  const bColor = (summary.max_b_integral_rad || 0) >= 3.0
    ? 'var(--danger)'
    : ((summary.max_b_integral_rad || 0) >= 1.0 ? 'var(--warn)' : 'var(--text-bright)');
  const polyM = (STATE.showPoly && STATE.polyResult && STATE.polyResult.metrics) ? STATE.polyResult.metrics : null;
  const polyRow = polyM ? `<div class="pstat-row"><span>Poly Δx / PFT</span><span style="color:#38bdf8">${fmtNum(polyM.spatial_chirp_mm, 2)} mm · ${fmtNum(polyM.pft_fs_per_mm, 0)} fs/mm</span></div>` : '';
  dom.profileStats.innerHTML = `
    <div style="font-size:10px;color:var(--accent);font-weight:700;letter-spacing:0.6px;margin-bottom:2px">MAIN BEAM SUMMARY</div>
    <div class="pstat-row"><span>Total OPL</span><span>${fmtNum(summary.total_opl_mm, 1)} mm</span></div>
    <div class="pstat-row"><span>Min Waist w0</span><span>${summary.min_waist_um ? fmtNum(summary.min_waist_um, 2) + ' µm' : '-'}</span></div>
    <div class="pstat-row"><span>${isCw ? 'Peak CW Irrad.' : 'Peak Intensity'}</span><span>${summary.max_intensity_w_cm2 ? fmtSci(summary.max_intensity_w_cm2, 2) : '-'} W/cm²</span></div>
    <div class="pstat-row"><span>GDD / τ</span><span>${fmtNum(summary.total_gdd_fs2, 0)} fs² · ${tauStr}</span></div>
    <div class="pstat-row"><span>Max B-Integral</span><span style="color:${bColor}">${fmtNum(summary.max_b_integral_rad, 3)} rad</span></div>
    <div class="pstat-row"><span>Pol / Safety</span><span>${escHtml(summary.output_pol_label || 'P')} · ${summary.hotspot_factor || 1}× ${escHtml(summary.lidt_mode || '1-on-1')}</span></div>
    ${polyRow}
    <div class="pstat-row"><span>Warn / Danger</span><span>${summary.warnings_count || 0} / ${summary.dangers_count || 0}${summary.ghost_hazard_count ? ` · ${summary.ghost_hazard_count} Ghost` : ''}</span></div>
    <div style="margin-top:3px;font-size:10px;color:var(--muted)">
      <span style="color:#38a6ff">━</span> Beam Radius w(z) [mm] · <span style="color:#f0a500">╌</span> ${isCw ? 'I(z) [W/cm²]' : 'F(z) [J/cm²]'}
    </div>`;

  if (pts.length < 2) {
    ctx.fillStyle = '#7c8b9e';
    ctx.font = '11px Consolas, monospace';
    ctx.fillText('No main-beam propagation profile available.', 20, H / 2);
    return;
  }

  const padL = 52, padR = 58, padT = 22, padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  if (pw < 30 || ph < 20) return;

  // Keep bottom of y-axis fixed at 0 with 4px inner margin so tiny focal waists never clip below border
  const yTop = padT + 4;
  const yBot = padT + ph - 4;
  const plotH = Math.max(10, yBot - yTop);

  const zMin = pts[0].z_mm;
  const zMax = Math.max(zMin + 1, pts[pts.length - 1].z_mm);
  const wMax = Math.max(1e-3, ...pts.map(p => Number(p.w_mm) || 0)) * 1.12;
  const fVals = pts.map(p => Math.max(0, Number(isCw ? p.irradiance_w_cm2 : p.fluence_j_cm2) || 0));
  const fMax = Math.max(1e-6, ...fVals);
  const posF = fVals.filter(x => x > 0);
  const useLogF = posF.length > 0 && fMax > 50 * Math.max(1e-6, Math.min(...posF));

  const xOf = z => padL + ((z - zMin) / (zMax - zMin)) * pw;
  const yOfW = w => yBot - (Math.max(0, Math.min(wMax, w)) / wMax) * plotH;
  const yOfF = f => {
    if (useLogF) {
      const fFloor = Math.max(1e-6, fMax * 1e-4);
      const t = (Math.log10(Math.max(f, fFloor)) - Math.log10(fFloor)) / (Math.log10(fMax) - Math.log10(fFloor) + 1e-9);
      return yBot - Math.max(0, Math.min(1, t)) * plotH;
    }
    return yBot - (Math.max(0, f) / (fMax * 1.12)) * plotH;
  };

  // Grid & axes
  ctx.strokeStyle = '#1d2531';
  ctx.lineWidth = 1;
  ctx.font = '10px Consolas, monospace';
  for (let i = 0; i <= 4; i++) {
    const gy = yTop + (i / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + pw, gy);
    ctx.stroke();

    const wTick = i === 4 ? 0.0 : wMax * (1 - i / 4);
    ctx.fillStyle = '#38a6ff';
    ctx.textAlign = 'right';
    ctx.fillText(wTick.toFixed(1), padL - 6, gy + 3);

    ctx.fillStyle = '#f0a500';
    ctx.textAlign = 'left';
    const fTick = useLogF ? fMax * Math.pow(10, -i) : (i === 4 ? 0 : (fMax * 1.12) * (1 - i / 4));
    ctx.fillText(fmtSci(fTick, 1), padL + pw + 6, gy + 3);
  }

  // Deduplicated element vertical markers along z with >= 96px horizontal label spacing
  let lastLblX = -999;
  const seenElemLbl = new Set();
  for (const pt of pts) {
    if (!pt.element_label) continue;
    const rawLbl = String(pt.element_label).trim();
    if (!rawLbl || seenElemLbl.has(rawLbl)) continue;
    seenElemLbl.add(rawLbl);
    const ex = xOf(pt.z_mm);
    ctx.strokeStyle = 'rgba(130, 146, 166, 0.35)';
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(ex, padT);
    ctx.lineTo(ex, padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    const shortLbl = rawLbl.length > 13 ? rawLbl.slice(0, 12) + '…' : rawLbl;
    if (ex - lastLblX >= 96 && ex >= padL + 36 && ex <= padL + pw - 36) {
      ctx.fillStyle = '#a9bad0';
      ctx.textAlign = 'center';
      ctx.fillText(shortLbl, ex, padT - 7);
      lastLblX = ex;
    }
  }

  // Axis frame
  ctx.strokeStyle = '#313d4f';
  ctx.strokeRect(padL, padT, pw, ph);

  // X ticks (z mm)
  ctx.fillStyle = '#8292a6';
  ctx.textAlign = 'center';
  for (let i = 0; i <= 6; i++) {
    const zt = zMin + (i / 6) * (zMax - zMin);
    const xt = xOf(zt);
    ctx.fillText(`${Math.round(zt)} mm`, xt, padT + ph + 15);
  }

  // Fluence / CW Irradiance curve (amber dashed)
  ctx.strokeStyle = '#f0a500';
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    const px = xOf(pt.z_mm);
    const py = yOfF(Number(isCw ? pt.irradiance_w_cm2 : pt.fluence_j_cm2) || 0);
    if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Beam radius w(z) curve (cyan solid + subtle fill)
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    const px = xOf(pt.z_mm);
    const py = yOfW(Number(pt.w_mm) || 0);
    if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = '#38a6ff';
  ctx.lineWidth = 2.0;
  ctx.stroke();

  ctx.lineTo(xOf(pts[pts.length - 1].z_mm), yBot);
  ctx.lineTo(xOf(pts[0].z_mm), yBot);
  ctx.closePath();
  ctx.fillStyle = 'rgba(56, 166, 255, 0.10)';
  ctx.fill();
}

// =========================================================================
// TAB 5: ALIGNMENT SENSITIVITY TORNADO & MONTE CARLO TOLERANCE ANALYZER
// =========================================================================
async function runToleranceAudit() {
  if (STATE.tolBusy) return;
  STATE.tolBusy = true;
  if (dom.btnRunTol) {
    dom.btnRunTol.disabled = true;
    dom.btnRunTol.textContent = '...';
  }
  setStatus('RUNNING MONTE CARLO TOLERANCE & SENSITIVITY AUDIT...');
  try {
    const payload = {
      scene: STATE.scene,
      detector_id: dom.tolDetSelect ? dom.tolDetSelect.value : null,
      sigma_angle_deg: Number(dom.tolSigmaAng && dom.tolSigmaAng.value) || 0.02,
      sigma_pos_mm: Number(dom.tolSigmaPos && dom.tolSigmaPos.value) || 0.25,
      n_trials: Number(dom.tolTrials && dom.tolTrials.value) || 100,
      seed: 42,
    };
    const res = await fetch('/api/tolerance', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
    STATE.tolResult = data;
    renderTolerancePanels();
    const mc = data.monte_carlo || {};
    if (dom.dockTolBadge) {
      dom.dockTolBadge.textContent = `${fmtNum(mc.safe_rate_pct, 0)}% SAFE`;
      dom.dockTolBadge.className = `dock-badge ${mc.safe_rate_pct >= 90 ? 'ok' : (mc.safe_rate_pct >= 50 ? 'warn' : 'danger')}`;
    }
    setStatus(`TOLERANCE DONE // Hit ${fmtNum(mc.hit_rate_pct, 1)}% · Safe ${fmtNum(mc.safe_rate_pct, 1)}% · RMS ${fmtNum(mc.wander_rms_mm, 2)} mm`);
  } catch (err) {
    if (dom.tolKpiBox) {
      dom.tolKpiBox.innerHTML = `<div style="color:var(--danger)">${escHtml(err.message)}</div>`;
    }
    setStatus(`TOLERANCE ERROR: ${err.message}`);
  } finally {
    STATE.tolBusy = false;
    if (dom.btnRunTol) {
      dom.btnRunTol.disabled = false;
      dom.btnRunTol.textContent = 'RUN MC';
    }
  }
}

function renderTolerancePanels() {
  const data = STATE.tolResult;
  if (!data) return;
  const mc = data.monte_carlo || {};
  const det = data.detector || {};
  const torn = data.tornado || [];

  if (dom.tolKpiBox) {
    const safeCls = mc.safe_rate_pct >= 90 ? 'var(--ok)' : (mc.safe_rate_pct >= 50 ? 'var(--warn)' : 'var(--danger)');
    dom.tolKpiBox.innerHTML = `
      <div class="pstat-row"><span>MC Hit / Safe</span><span style="color:${safeCls}">${fmtNum(mc.hit_rate_pct, 0)}% / ${fmtNum(mc.safe_rate_pct, 0)}%</span></div>
      <div class="pstat-row"><span>RMS / P95</span><span>${fmtNum(mc.wander_rms_mm, 2)} / ${fmtNum(mc.wander_p95_mm, 2)} mm</span></div>
      <div class="pstat-row"><span>2w Mean ± σ</span><span>${fmtNum(mc.beam_dia_mean_mm, 2)} ± ${fmtNum(mc.beam_dia_std_mm, 2)} mm</span></div>
      <div class="pstat-row"><span>Det CA</span><span>${fmtNum(det.clear_aperture_mm, 1)} mm</span></div>`;
  }
  if (dom.tolTopTag) {
    dom.tolTopTag.textContent = torn.length
      ? `#1 ${torn[0].element_id} (${fmtNum(torn[0].mm_per_mrad, 2)} mm/mrad)`
      : '-';
  }
  if (dom.tolRmsTag) {
    dom.tolRmsTag.textContent = `RMS ${fmtNum(mc.wander_rms_mm, 2)} mm`;
  }

  // 1. Tornado Horizontal Bar Chart
  const tCanvas = dom.tolTornadoCanvas;
  if (tCanvas) {
    const rect = tCanvas.getBoundingClientRect();
    const W = Math.max(80, Math.floor(rect.width));
    const H = Math.max(60, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    tCanvas.width = Math.round(W * dpr);
    tCanvas.height = Math.round(H * dpr);
    const ctx = tCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0e1319';
    ctx.fillRect(0, 0, W, H);

    const rows = torn.slice(0, 6);
    if (!rows.length) {
      ctx.fillStyle = '#7c8b9e';
      ctx.font = '10.5px Consolas, monospace';
      ctx.fillText('No adjustable optics to audit.', 12, H / 2);
    } else {
      const padL = 94, padR = 96, padT = 6, padB = 18;
      const bw = Math.max(40, W - padL - padR);
      const bh = Math.max(20, H - padT - padB);
      const rowH = bh / rows.length;
      const maxVal = Math.max(0.05, ...rows.map(r => Math.max(r.tilt_wander_mm || 0, r.pos_wander_mm || 0))) * 1.08;

      ctx.font = '10px Consolas, monospace';
      rows.forEach((r, i) => {
        const y0 = padT + i * rowH;
        const cy = y0 + rowH * 0.5;
        ctx.fillStyle = '#c8d5e6';
        ctx.textAlign = 'right';
        const nm = r.element_id.length > 12 ? r.element_id.slice(0, 11) + '…' : r.element_id;
        ctx.fillText(nm, padL - 6, cy + 3);

        // Background track
        ctx.fillStyle = '#18202c';
        ctx.fillRect(padL, y0 + 2, bw, Math.max(6, rowH - 5));

        // Tilt wander bar (amber / danger if missed)
        const wTilt = Math.max(2, (Math.min(r.tilt_wander_mm || 0, maxVal) / maxVal) * bw);
        ctx.fillStyle = r.missed_on_tilt ? '#f25c54' : '#f0a500';
        ctx.fillRect(padL, y0 + 3, wTilt, Math.max(3, (rowH - 7) * 0.56));

        // Pos wander bar (cyan)
        const wPos = Math.max(1, (Math.min(r.pos_wander_mm || 0, maxVal) / maxVal) * bw);
        ctx.fillStyle = '#38a6ff';
        ctx.fillRect(padL, y0 + 3 + Math.max(3, (rowH - 7) * 0.58), wPos, Math.max(2, (rowH - 7) * 0.38));

        // Right numeric readout
        ctx.fillStyle = r.missed_on_tilt ? '#ff8b85' : '#9fb0c6';
        ctx.textAlign = 'left';
        const sTag = r.strehl_drop > 0.001 ? ` ΔS-${fmtNum(r.strehl_drop, 2)}` : '';
        const valTxt = r.missed_on_tilt ? 'MISSED' : `${fmtNum(r.tilt_wander_mm, 2)}mm${sTag}`;
        ctx.fillText(valTxt, padL + bw + 5, cy + 3);
      });

      // Legend footer
      ctx.fillStyle = '#8292a6';
      ctx.textAlign = 'left';
      ctx.font = '9.5px Consolas, monospace';
      ctx.fillText('■ Tilt ±0.05° (amber)  ■ Pos ±0.5 mm (cyan)', padL, H - 5);
    }
  }

  // 2. 2D Detector Wander Scatter Plot
  const sCanvas = dom.tolScatterCanvas;
  if (sCanvas) {
    const rect = sCanvas.getBoundingClientRect();
    const W = Math.max(80, Math.floor(rect.width));
    const H = Math.max(60, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    sCanvas.width = Math.round(W * dpr);
    sCanvas.height = Math.round(H * dpr);
    const ctx = sCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0e1319';
    ctx.fillRect(0, 0, W, H);

    const cx = W * 0.5, cy = H * 0.5;
    const radPx = Math.max(18, Math.min(W, H) * 0.41);
    const samples = mc.samples || [];
    const maxDr = Math.max(0.5, mc.wander_max_mm || 0.5, (det.clear_aperture_mm || 24) * 0.25);
    const scaleR = Math.max(maxDr * 1.25, 0.5);

    // Crosshairs
    ctx.strokeStyle = '#243040';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - radPx, cy); ctx.lineTo(cx + radPx, cy);
    ctx.moveTo(cx, cy - radPx); ctx.lineTo(cx, cy + radPx);
    ctx.stroke();

    // Outer scale circle
    ctx.strokeStyle = '#334257';
    ctx.beginPath();
    ctx.arc(cx, cy, radPx, 0, Math.PI * 2);
    ctx.stroke();

    // Clear aperture half-radius circle (if within view)
    const caHalf = (det.clear_aperture_mm || 24) * 0.5;
    if (caHalf <= scaleR * 1.15) {
      ctx.strokeStyle = 'rgba(242, 92, 84, 0.55)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(cx, cy, (caHalf / scaleR) * radPx, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // RMS circle
    if (mc.wander_rms_mm > 0) {
      ctx.strokeStyle = '#38a6ff';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.min(radPx, (mc.wander_rms_mm / scaleR) * radPx), 0, Math.PI * 2);
      ctx.stroke();
    }

    // Individual raw Monte Carlo hit samples
    for (const pt of samples) {
      const px = cx + (pt.du_mm / scaleR) * radPx;
      const py = cy + (pt.dn_mm / scaleR) * radPx;
      ctx.fillStyle = pt.safe ? 'rgba(41, 204, 138, 0.78)' : 'rgba(242, 92, 84, 0.85)';
      ctx.beginPath();
      ctx.arc(px, py, 2.1, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = '#8292a6';
    ctx.font = '9px Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`±${fmtNum(scaleR, 1)} mm`, 5, H - 5);
    ctx.textAlign = 'right';
    ctx.fillText(`n=${samples.length}`, W - 5, H - 5);
  }
}

// =========================================================================
// TAB 6: RAW-DATA MEASURED BEAM PROFILE UPLOAD & ABCD COMPARISON
// =========================================================================
async function runBeamCompare(extraPayload = null, reservedSeq = null) {
  const detId = dom.bcDetSelect ? dom.bcDetSelect.value : null;
  const pxUm = Number(dom.bcPixelUm && dom.bcPixelUm.value) || 5.5;
  const basePayload = extraPayload || STATE.bcLastPayload || { sample_mode: true };
  const payload = {
    ...basePayload,
    scene: STATE.scene,
    detector_id: detId,
    pixel_um: pxUm,
    profile_mode: STATE.bcMode || 'gaussian',
  };
  const reqSeq = reservedSeq !== null ? reservedSeq : ((STATE.bcReqSeq = (STATE.bcReqSeq || 0) + 1));
  if (reqSeq !== STATE.bcReqSeq) return;
  STATE.bcLastPayload = basePayload;
  setStatus(`ANALYZING RAW ${STATE.bcMode === 'annular' ? 'ANNULAR ' : ''}MEASURED BEAM PROFILE...`);
  try {
    const res = await fetch('/api/beam-compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (reqSeq !== STATE.bcReqSeq) return;
    if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
    STATE.bcResult = data;
    renderBeamComparePanels();
    const m = data.metrics || {};
    const ann = m.annular || null;
    if (dom.dockBcBadge) {
      dom.dockBcBadge.textContent = m.r2_x !== undefined ? `R² ${fmtNum(m.r2_x, 3)}` : 'RAW';
      dom.dockBcBadge.className = `dock-badge ${(m.r2_x || 0) >= 0.90 ? 'ok' : 'warn'}`;
    }
    if (ann) {
      setStatus(
        `ANNULAR RAW (${data.bit_depth || 16}-bit, ${fmtNum(data.pixel_um, 1)} µm/px) // Outer=${fmtNum(ann.outer_dia_mm, 2)} mm · Hole=${fmtNum(ann.inner_hole_dia_mm, 2)} mm · ` +
        `Conc.=${fmtNum(ann.concentricity_offset_mm, 3)} mm · R²=${fmtNum(m.r2_x, 4)}`
      );
    } else {
      setStatus(`BEAM COMPARE DONE (RAW ${data.bit_depth || 8}-bit, ${fmtNum(data.pixel_um, 1)} µm/px) // D4σ=${fmtNum(m.d4sigma_x_mm, 2)} mm vs Sim=${fmtNum(m.sim_dia_x_mm, 2)} mm · R²=${fmtNum(m.r2_x, 4)}`);
    }
  } catch (err) {
    if (reqSeq !== STATE.bcReqSeq) return;
    clearBeamCompareError(err.message);
    setStatus(`BEAM COMPARE ERROR: ${err.message}`);
  }
}

function clearBeamCompareError(errMsg) {
  STATE.bcResult = null;
  if (dom.bcImgBox) {
    dom.bcImgBox.innerHTML = `<span style="font-family:var(--mono);font-size:10px;color:var(--danger);padding:6px">${escHtml(errMsg)}</span>`;
  }
  if (dom.bcMetricsBox) {
    dom.bcMetricsBox.innerHTML = `<div style="font-family:var(--mono);font-size:10px;color:var(--danger)">Analysis failed: ${escHtml(errMsg)}</div>`;
  }
  if (dom.dockBcBadge) {
    dom.dockBcBadge.textContent = 'ERR';
    dom.dockBcBadge.className = 'dock-badge danger';
  }
  if (dom.bcSliceCanvas) {
    const rect = dom.bcSliceCanvas.getBoundingClientRect();
    const W = Math.max(80, Math.floor(rect.width));
    const H = Math.max(60, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    dom.bcSliceCanvas.width = Math.round(W * dpr);
    dom.bcSliceCanvas.height = Math.round(H * dpr);
    const ctx = dom.bcSliceCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0e1319';
    ctx.fillRect(0, 0, W, H);
  }
}

function renderBeamComparePanels() {
  const data = STATE.bcResult;
  if (!data) return;
  const m = data.metrics || {};
  const ann = m.annular || null;
  const sl = data.slices || {};

  if (dom.bcSliceTitle) {
    dom.bcSliceTitle.textContent = ann
      ? 'RAW 1D ANNULAR SLICE vs. SIMULATED DOUGHNUT (UNSMOOTHED)'
      : 'RAW 1D SLICE vs. SIMULATED ABCD GAUSSIAN (UNSMOOTHED)';
  }

  if (dom.bcImgBox) {
    if (data.preview_png_base64) {
      dom.bcImgBox.innerHTML = `<img src="data:image/png;base64,${data.preview_png_base64}" alt="Raw 2D Beam Profile" />`;
    } else {
      dom.bcImgBox.innerHTML = '<span style="font-family:var(--mono);font-size:10px;color:var(--muted)">1D CSV Profile (No 2D bitmap)</span>';
    }
  }

  if (dom.bcMetricsBox) {
    const bitStr = data.bit_depth ? `${data.bit_depth}-bit` : 'Raw';
    const srcShort = data.source_kind === 'synthetic_sample_raw'
      ? 'Sample (12-bit)'
      : (data.source_kind === 'synthetic_annular_16bit_raw' ? 'Annular (16-bit)' : data.source_kind);
    if (ann) {
      const concCls = (ann.concentricity_offset_mm || 0) <= 0.1 * (ann.outer_dia_mm || 1) ? 'var(--ok)' : 'var(--warn)';
      dom.bcMetricsBox.innerHTML = `
        <div style="font-size:10px;color:var(--accent);font-weight:700;letter-spacing:0.6px;margin-bottom:2px">ANNULAR · RAW ${escHtml(bitStr)}</div>
        <div class="pstat-row"><span>Source</span><span>${escHtml(srcShort)}</span></div>
        <div class="pstat-row"><span>Outer 1/e² Ø</span><span>${fmtNum(ann.outer_dia_mm, 2)} mm (Sim ${fmtNum(m.sim_dia_x_mm, 2)})</span></div>
        <div class="pstat-row"><span>Inner Hole Ø</span><span>${fmtNum(ann.inner_hole_dia_mm, 2)} mm (Sim ${fmtNum(ann.sim_hole_dia_mm, 2)})</span></div>
        <div class="pstat-row"><span>Obscuration</span><span>${fmtNum(ann.obscuration_ratio * 100, 1)}% Ø · ${fmtNum(ann.area_obscuration_pct, 1)}% Area</span></div>
        <div class="pstat-row"><span>Concentricity</span><span style="color:${concCls}">Δr ${fmtNum(ann.concentricity_offset_mm, 3)} mm</span></div>
        <div class="pstat-row"><span>Peak / Ext.</span><span>${Math.round(m.raw_peak_adu || 0)} ADU · ${fmtNum(ann.center_extinction_pct, 1)}%</span></div>
        <div class="pstat-row"><span>R² / RMSE</span><span>${fmtNum(m.r2_x, 4)} / ${fmtNum(m.rmse_x, 3)}</span></div>`;
    } else {
      const dStr = m.d4sigma_y_mm !== null && m.d4sigma_y_mm !== undefined
        ? `${fmtNum(m.d4sigma_x_mm, 2)} / ${fmtNum(m.d4sigma_y_mm, 2)} mm`
        : `${fmtNum(m.d4sigma_x_mm, 2)} mm`;
      const fitStr = m.fit_2w_x_mm !== null && m.fit_2w_x_mm !== undefined
        ? `${fmtNum(m.fit_2w_x_mm, 2)}${m.fit_2w_y_mm ? ' / ' + fmtNum(m.fit_2w_y_mm, 2) : ''} mm`
        : '-';
      const delCls = Math.abs(m.delta_x_pct || 0) <= 10 ? 'var(--ok)' : 'var(--warn)';
      dom.bcMetricsBox.innerHTML = `
        <div style="font-size:10px;color:var(--accent);font-weight:700;letter-spacing:0.6px;margin-bottom:2px">ISO 11146 · RAW ${escHtml(bitStr)}</div>
        <div class="pstat-row"><span>Source</span><span>${escHtml(srcShort)}</span></div>
        <div class="pstat-row"><span>ISO D4σ X/Y</span><span>${dStr}</span></div>
        <div class="pstat-row"><span>1/e² Fit 2w</span><span>${fitStr}</span></div>
        <div class="pstat-row"><span>ABCD Sim 2w</span><span>${fmtNum(m.sim_dia_x_mm, 2)} mm</span></div>
        <div class="pstat-row"><span>Size ΔX / ΔY</span><span style="color:${delCls}">${m.delta_x_pct >= 0 ? '+' : ''}${fmtNum(m.delta_x_pct, 1)}%${m.delta_y_pct !== null && m.delta_y_pct !== undefined ? ` / ${m.delta_y_pct >= 0 ? '+' : ''}${fmtNum(m.delta_y_pct, 1)}%` : ''}</span></div>
        <div class="pstat-row"><span>Peak ADU</span><span>${Math.round(m.raw_peak_adu || 0)} (${escHtml(bitStr)})</span></div>
        <div class="pstat-row"><span>R² / RMSE</span><span>${fmtNum(m.r2_x, 4)} / ${fmtNum(m.rmse_x, 3)}</span></div>`;
    }
  }

  // Raw 1D Cross-Section vs Simulated ABCD Gaussian Overlay (ZERO smoothing!)
  const canvas = dom.bcSliceCanvas;
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(80, Math.floor(rect.width));
  const H = Math.max(60, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#0e1319';
  ctx.fillRect(0, 0, W, H);

  const hasY = Array.isArray(sl.raw_y) && sl.raw_y.length > 2;
  if (dom.btnBcAxisY) {
    dom.btnBcAxisY.disabled = !hasY;
    dom.btnBcAxisY.style.opacity = hasY ? '' : '0.45';
  }
  if (!hasY && STATE.bcAxis === 'y') {
    STATE.bcAxis = 'x';
    if (dom.btnBcAxisX) dom.btnBcAxisX.classList.add('active');
    if (dom.btnBcAxisY) dom.btnBcAxisY.classList.remove('active');
  }
  const useY = STATE.bcAxis === 'y' && hasY;
  const ax = useY ? sl.y_mm : (sl.x_mm || []);
  const rawArr = useY ? sl.raw_y : (sl.raw_x || []);
  const simArr = useY ? sl.sim_y : (sl.sim_x || []);
  if (!ax.length || ax.length < 2) return;

  const padL = 44, padR = 26, padT = 12, padB = 20;
  const pw = Math.max(30, W - padL - padR);
  const ph = Math.max(20, H - padT - padB);
  const xMin = ax[0], xMax = ax[ax.length - 1];
  const yPeak = Math.max(1e-6, ...rawArr, ...simArr);

  const xOf = v => padL + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * pw;
  const yOf = v => padT + ph - (Math.max(0, v) / yPeak) * ph;

  // Grid & border (100% grid line maps exactly to yPeak)
  ctx.strokeStyle = '#1d2531';
  ctx.lineWidth = 1;
  ctx.font = '9.5px Consolas, monospace';
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * ph;
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + pw, gy); ctx.stroke();
    ctx.fillStyle = '#8292a6';
    ctx.textAlign = 'right';
    ctx.fillText(`${Math.round((1 - i / 4) * 100)}%`, padL - 5, gy + 3);
  }
  ctx.strokeStyle = '#313d4f';
  ctx.strokeRect(padL, padT, pw, ph);

  // X ticks
  ctx.fillStyle = '#8292a6';
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) {
    const xv = xMin + (i / 4) * (xMax - xMin);
    ctx.fillText(`${fmtNum(xv, 1)} mm`, xOf(xv), padT + ph + 14);
  }

  // Simulated ABCD Gaussian (amber dashed)
  ctx.strokeStyle = '#f0a500';
  ctx.lineWidth = 1.6;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ax.forEach((xv, i) => {
    const px = xOf(xv), py = yOf(simArr[i] || 0);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Measured RAW intensity slice (cyan solid — exact raw pixels, ZERO smoothing)
  ctx.strokeStyle = '#38a6ff';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ax.forEach((xv, i) => {
    const px = xOf(xv), py = yOf(rawArr[i] || 0);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // Compact stacked top-left legend (clear of central Gaussian peak)
  ctx.textAlign = 'left';
  ctx.fillStyle = '#38a6ff';
  ctx.fillText(`━ Raw ${useY ? 'Y' : 'X'} Slice`, padL + 6, padT + 12);
  ctx.fillStyle = '#f0a500';
  ctx.fillText('╌ ABCD Sim', padL + 6, padT + 24);
}

// =========================================================================
// MAIN CAD CANVAS & RULERS RENDERER
// =========================================================================
function ensureHatchPatterns(ctx) {
  if (!STATE.hatchDark) {
    const c = document.createElement('canvas');
    c.width = 8; c.height = 8;
    const g = c.getContext('2d');
    g.fillStyle = '#1b2430';
    g.fillRect(0, 0, 8, 8);
    g.strokeStyle = '#586b82';
    g.lineWidth = 1.1;
    g.beginPath();
    g.moveTo(-2, 8); g.lineTo(8, -2);
    g.moveTo(2, 10); g.lineTo(10, 2);
    g.stroke();
    STATE.hatchDark = ctx.createPattern(c, 'repeat');
  }
  if (!STATE.hatchPaper) {
    const c = document.createElement('canvas');
    c.width = 8; c.height = 8;
    const g = c.getContext('2d');
    g.fillStyle = '#e5ebf2';
    g.fillRect(0, 0, 8, 8);
    g.strokeStyle = '#64748b';
    g.lineWidth = 1.1;
    g.beginPath();
    g.moveTo(-2, 8); g.lineTo(8, -2);
    g.moveTo(2, 10); g.lineTo(10, 2);
    g.stroke();
    STATE.hatchPaper = ctx.createPattern(c, 'repeat');
  }
}

function niceRulerStep(zoom) {
  const candidates = [5, 10, 25, 50, 100, 200, 500];
  for (const c of candidates) {
    if (c * zoom >= 54) return c;
  }
  return 500;
}

function renderRulers() {
  const dpr = window.devicePixelRatio || 1;
  const step = niceRulerStep(STATE.zoom);
  const subStep = step >= 50 ? step / 5 : (step === 25 ? 5 : step / 2);

  // Top Ruler
  const tr = dom.rulerTop.getBoundingClientRect();
  if (tr.width > 10) {
    dom.rulerTop.width = Math.round(tr.width * dpr);
    dom.rulerTop.height = Math.round(tr.height * dpr);
    const ctx = dom.rulerTop.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#12161d';
    ctx.fillRect(0, 0, tr.width, tr.height);

    const wStart = Math.floor(screenToWorld(0, 0).x / subStep) * subStep;
    const wEnd = screenToWorld(tr.width, 0).x + subStep;
    ctx.strokeStyle = '#334052';
    ctx.fillStyle = '#8292a6';
    ctx.font = '9.5px Consolas, monospace';
    ctx.textAlign = 'left';

    for (let w = wStart; w <= wEnd; w += subStep) {
      const sx = Math.round(STATE.panX + w * STATE.zoom) + 0.5;
      const isMajor = Math.abs(w % step) < 1e-4;
      ctx.beginPath();
      ctx.moveTo(sx, tr.height);
      ctx.lineTo(sx, isMajor ? 5 : tr.height - 5);
      ctx.stroke();
      if (isMajor) ctx.fillText(String(Math.round(w)), sx + 3, 12);
    }
    // Live mouse hairline
    ctx.strokeStyle = '#38a6ff';
    ctx.beginPath();
    ctx.moveTo(STATE.mouseScreen.x + 0.5, 0);
    ctx.lineTo(STATE.mouseScreen.x + 0.5, tr.height);
    ctx.stroke();
  }

  // Left Ruler
  const lr = dom.rulerLeft.getBoundingClientRect();
  if (lr.height > 10) {
    dom.rulerLeft.width = Math.round(lr.width * dpr);
    dom.rulerLeft.height = Math.round(lr.height * dpr);
    const ctx = dom.rulerLeft.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#12161d';
    ctx.fillRect(0, 0, lr.width, lr.height);

    const wStart = Math.floor(screenToWorld(0, 0).y / subStep) * subStep;
    const wEnd = screenToWorld(0, lr.height).y + subStep;
    ctx.strokeStyle = '#334052';
    ctx.fillStyle = '#8292a6';
    ctx.font = '9px Consolas, monospace';

    for (let w = wStart; w <= wEnd; w += subStep) {
      const sy = Math.round(STATE.panY + w * STATE.zoom) + 0.5;
      const isMajor = Math.abs(w % step) < 1e-4;
      ctx.beginPath();
      ctx.moveTo(lr.width, sy);
      ctx.lineTo(isMajor ? 4 : lr.width - 5, sy);
      ctx.stroke();
      if (isMajor) {
        ctx.save();
        ctx.translate(10, sy + 3);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = 'right';
        ctx.fillText(String(Math.round(w)), 0, 0);
        ctx.restore();
      }
    }
    // Live mouse hairline
    ctx.strokeStyle = '#38a6ff';
    ctx.beginPath();
    ctx.moveTo(0, STATE.mouseScreen.y + 0.5);
    ctx.lineTo(lr.width, STATE.mouseScreen.y + 0.5);
    ctx.stroke();
  }
}

function getRotationHandleWorld(el) {
  const rad = (Number(el.angle_deg) || 0) * Math.PI / 180;
  const dist = Math.max(36, (el.diameter_mm || 50) * 0.65 + 20 / STATE.zoom);
  return {
    x: el.x + Math.cos(rad) * dist,
    y: el.y + Math.sin(rad) * dist,
  };
}

function renderAll() {
  renderRulers();
  const canvas = dom.benchCanvas;
  const rect = dom.canvasWrap.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ensureHatchPatterns(ctx);

  const paper = STATE.paperMode;
  ctx.fillStyle = paper ? '#eef2f7' : '#0b0e13';
  ctx.fillRect(0, 0, rect.width, rect.height);

  const tbl = STATE.scene.table || { width_mm: 1200, height_mm: 600, grid_mm: 25 };
  const tw = tbl.width_mm || 1200;
  const th = tbl.height_mm || 600;
  const grid = tbl.grid_mm || 25;

  ctx.save();
  ctx.translate(STATE.panX, STATE.panY);
  ctx.scale(STATE.zoom, STATE.zoom);

  // 1. Optical Table Surface & 25mm M6 Tapped Hole Grid
  ctx.fillStyle = paper ? '#ffffff' : '#11151b';
  ctx.fillRect(0, 0, tw, th);
  ctx.strokeStyle = paper ? '#94a3b8' : '#323d4d';
  ctx.lineWidth = 1.5 / STATE.zoom;
  ctx.strokeRect(0, 0, tw, th);

  // 100mm major faint gridlines
  ctx.strokeStyle = paper ? 'rgba(148,163,184,0.22)' : 'rgba(56,70,90,0.28)';
  ctx.lineWidth = 1 / STATE.zoom;
  ctx.beginPath();
  for (let gx = 100; gx < tw; gx += 100) {
    ctx.moveTo(gx, 0); ctx.lineTo(gx, th);
  }
  for (let gy = 100; gy < th; gy += 100) {
    ctx.moveTo(0, gy); ctx.lineTo(tw, gy);
  }
  ctx.stroke();

  // 25mm M6 tapped holes
  if (grid * STATE.zoom >= 7) {
    ctx.fillStyle = paper ? 'rgba(100,116,139,0.28)' : 'rgba(110,130,158,0.24)';
    const rHole = Math.max(0.8 / STATE.zoom, Math.min(1.5, 1.35 / STATE.zoom));
    for (let gx = grid; gx < tw; gx += grid) {
      for (let gy = grid; gy < th; gy += grid) {
        ctx.beginPath();
        ctx.arc(gx, gy, rHole, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // 2. Vacuum Chambers (drawn behind beams & optics)
  for (const el of (STATE.scene.elements || [])) {
    if (el.type === 'chamber') drawElement(ctx, el, paper);
  }

  // 3. Traced Gaussian Beam Segments & Reference Beams
  if (STATE.trace && STATE.trace.segments) {
    // Draw reference beams first, then split, then main on top
    const order = { ref: 0, split: 1, main: 2 };
    const segs = [...STATE.trace.segments].sort((a, b) => (order[a.branch] ?? 1) - (order[b.branch] ?? 1));
    for (const seg of segs) {
      drawBeamSegment(ctx, seg, paper);
    }
  }

  // 3b. Optional Polychromatic Multi-Wavelength Dispersion Fan Overlay
  if (STATE.showPoly && STATE.polyResult && Array.isArray(STATE.polyResult.fan_segments)) {
    ctx.save();
    ctx.globalAlpha = paper ? 0.85 : 0.90;
    ctx.lineWidth = 1.4 / STATE.zoom;
    for (const fs of STATE.polyResult.fan_segments) {
      ctx.strokeStyle = fs.color || '#38bdf8';
      ctx.beginPath();
      ctx.moveTo(fs.x1, fs.y1);
      ctx.lineTo(fs.x2, fs.y2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 4. Optical Elements
  for (const el of (STATE.scene.elements || [])) {
    if (el.type !== 'chamber') drawElement(ctx, el, paper);
  }

  // 5. Real-time Safety Badges & Mechanical Clearance Overlay on Canvas
  if (STATE.trace && STATE.trace.hits) {
    drawSafetyBadges(ctx, STATE.trace.hits, paper);
  }
  if (STATE.showClearance && STATE.trace && STATE.trace.mechanical_audit) {
    drawMechanicalClearanceOverlay(ctx, STATE.trace.mechanical_audit, paper);
  }

  // 6. Selected Element Normal n_hat + Rotation Handle
  const sel = getSelectedElement();
  if (sel && sel.type !== 'chamber') {
    drawSelectionOverlay(ctx, sel, paper);
  }

  // 7. Collision-avoided Element Labels (drawn cleanly opposite rotation handle & inside bounds)
  drawElementLabels(ctx, STATE.scene.elements || [], paper, tw, th);

  // 8. Measure Tool Overlay
  if (STATE.tool === 'measure' && STATE.measurePts.length > 0) {
    drawMeasureOverlay(ctx, paper);
  }

  ctx.restore();
}

function drawBeamSegment(ctx, seg, paper) {
  const dx = seg.x2 - seg.x1;
  const dy = seg.y2 - seg.y1;
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) return;
  const ux = dx / len;
  const uy = dy / len;
  const px = -uy;
  const py = ux;

  const isRef = seg.branch === 'ref';
  const isSplit = seg.branch === 'split';
  const baseCol = isRef ? (paper ? '#0d9488' : '#00e699') : wavelengthColor(seg.wavelength_nm, paper);

  const visScale = isRef ? 1 : (Number(STATE.beamVisScale) || 1);
  const minHalf = 0.7 / STATE.zoom;
  const w1 = Math.max(minHalf, (Number(seg.w1_mm) || 0) * visScale);
  const w2 = Math.max(minHalf, (Number(seg.w2_mm) || 0) * visScale);

  // Check if a focal waist exists inside this segment -> render smooth hyperbolic hourglass envelope!
  const hasWaist = seg.waist_x !== null && seg.waist_x !== undefined &&
                   seg.waist_y !== null && seg.waist_y !== undefined &&
                   seg.waist_w_mm !== null && seg.waist_w_mm !== undefined;

  let tWaist = -1;
  if (hasWaist) {
    tWaist = ((seg.waist_x - seg.x1) * ux + (seg.waist_y - seg.y1) * uy) / len;
  }

  ctx.save();
  ctx.beginPath();
  if (hasWaist && tWaist > 0.02 && tWaist < 0.98) {
    const ww = Math.max(minHalf * 0.7, (Number(seg.waist_w_mm) || 0) * visScale);
    const steps = 18;
    const upper = [];
    const lower = [];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const cx = seg.x1 + dx * t;
      const cy = seg.y1 + dy * t;
      let w;
      if (t <= tWaist) {
        const u = (tWaist - t) / tWaist;
        w = Math.hypot(ww, Math.sqrt(Math.max(0, w1 * w1 - ww * ww)) * u);
      } else {
        const u = (t - tWaist) / (1 - tWaist);
        w = Math.hypot(ww, Math.sqrt(Math.max(0, w2 * w2 - ww * ww)) * u);
      }
      w = Math.max(minHalf, w);
      upper.push([cx + px * w, cy + py * w]);
      lower.push([cx - px * w, cy - py * w]);
    }
    ctx.moveTo(upper[0][0], upper[0][1]);
    for (let i = 1; i < upper.length; i++) ctx.lineTo(upper[i][0], upper[i][1]);
    for (let i = lower.length - 1; i >= 0; i--) ctx.lineTo(lower[i][0], lower[i][1]);
    ctx.closePath();
  } else {
    ctx.moveTo(seg.x1 + px * w1, seg.y1 + py * w1);
    ctx.lineTo(seg.x2 + px * w2, seg.y2 + py * w2);
    ctx.lineTo(seg.x2 - px * w2, seg.y2 - py * w2);
    ctx.lineTo(seg.x1 - px * w1, seg.y1 - py * w1);
    ctx.closePath();
  }

  // High-contrast Gaussian 1/e² envelope fill so true 1:1 physical beam widths stand out clearly
  ctx.globalAlpha = isRef ? (paper ? 0.16 : 0.20) : (isSplit ? (paper ? 0.28 : 0.34) : (paper ? 0.36 : 0.46));
  ctx.fillStyle = baseCol;
  ctx.fill();

  // Crisp 1/e² outer boundary strokes
  ctx.globalAlpha = isRef ? 0.55 : (isSplit ? 0.65 : 0.86);
  ctx.strokeStyle = baseCol;
  ctx.lineWidth = (isRef ? 0.75 : 1.0) / STATE.zoom;
  ctx.stroke();

  // Subtle thin optical centerline guide (never overpowers the real Gaussian envelope)
  const avgPxDia = (w1 + w2) * STATE.zoom;
  ctx.globalAlpha = isRef ? 0.75 : (isSplit ? 0.55 : (avgPxDia > 4.5 ? 0.52 : 0.80));
  ctx.strokeStyle = baseCol;
  ctx.lineWidth = (isRef ? 0.8 : 0.8) / STATE.zoom;
  if (!isRef && avgPxDia > 6.0) {
    ctx.setLineDash([5 / STATE.zoom, 4 / STATE.zoom]);
  }
  ctx.beginPath();
  ctx.moveTo(seg.x1, seg.y1);
  ctx.lineTo(seg.x2, seg.y2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Midpoint directional arrow (for main / split beams longer than 28px on screen)
  if (!isRef && len * STATE.zoom > 28) {
    const mx = (seg.x1 + seg.x2) * 0.5;
    const my = (seg.y1 + seg.y2) * 0.5;
    const ah = 6.5 / STATE.zoom;
    const aw = 3.5 / STATE.zoom;
    ctx.fillStyle = baseCol;
    ctx.beginPath();
    ctx.moveTo(mx + ux * ah, my + uy * ah);
    ctx.lineTo(mx - ux * ah * 0.6 + px * aw, my - uy * ah * 0.6 + py * aw);
    ctx.lineTo(mx - ux * ah * 0.6 - px * aw, my - uy * ah * 0.6 - py * aw);
    ctx.closePath();
    ctx.fill();
  }

  // Waist pinch crosshair marker
  if (hasWaist && !isRef && tWaist > 0.03 && tWaist < 0.97) {
    const r = 3.5 / STATE.zoom;
    ctx.strokeStyle = paper ? '#0f172a' : '#ffffff';
    ctx.lineWidth = 1 / STATE.zoom;
    ctx.beginPath();
    ctx.moveTo(seg.waist_x - r, seg.waist_y); ctx.lineTo(seg.waist_x + r, seg.waist_y);
    ctx.moveTo(seg.waist_x, seg.waist_y - r); ctx.lineTo(seg.waist_x, seg.waist_y + r);
    ctx.stroke();
  }

  // Focal spot dot at end of converging reference beam
  if (isRef) {
    ctx.globalAlpha = 0.95;
    ctx.fillStyle = baseCol;
    ctx.beginPath();
    ctx.arc(seg.x2, seg.y2, 2.2 / STATE.zoom, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawElement(ctx, el, paper) {
  const isSel = el.id === STATE.selectedId;
  const rad = (Number(el.angle_deg) || 0) * Math.PI / 180;
  const dia = Number(el.diameter_mm) || 50.8;
  const halfD = dia * 0.5;
  const thick = Number(el.thickness_mm) || 8.0;
  const p = el.params || {};

  ctx.save();
  ctx.translate(el.x, el.y);

  if (el.type === 'chamber') {
    const cw = Number(p.width_mm) || 400;
    const ch = Number(p.height_mm) || 300;
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#475569' : '#4a5c75');
    ctx.lineWidth = (isSel ? 1.8 : 1.2) / STATE.zoom;
    ctx.setLineDash([7 / STATE.zoom, 5 / STATE.zoom]);
    ctx.strokeRect(-cw * 0.5, -ch * 0.5, cw, ch);
    ctx.setLineDash([]);
    ctx.fillStyle = paper ? 'rgba(148,163,184,0.06)' : 'rgba(56,166,255,0.03)';
    ctx.fillRect(-cw * 0.5, -ch * 0.5, cw, ch);
    ctx.fillStyle = isSel ? '#38a6ff' : (paper ? '#334155' : '#8292a6');
    ctx.font = `bold ${10.5 / STATE.zoom}px Consolas, monospace`;
    ctx.fillText(el.label || 'VACUUM CHAMBER', -cw * 0.5 + 6 / STATE.zoom, -ch * 0.5 - 5 / STATE.zoom);
    ctx.restore();
    return;
  }

  ctx.rotate(rad);
  // In local coords: +x is angle_deg (outward front normal n_hat for reflectors, beam dir for laser_source).
  // Surface lies along local y in [-halfD, +halfD].

  if (REFLECTOR_TYPES.has(el.type)) {
    const drawDia = el.type === 'd_mirror'
      ? Math.max(1.0, dia * Math.min(0.85, Math.max(0.25, Number(p.cut_fraction) || 0.5)))
      : dia;
    const drawHalf = drawDia * 0.5;
    const holeHalf = el.type === 'hole_mirror'
      ? Math.min(drawHalf * 0.85, (Number(p.hole_dia_mm) || 10.0) * 0.5)
      : 0;

    // Opaque hatched substrate STRICTLY on rear side (-thick <= x <= 0)
    ctx.fillStyle = paper ? STATE.hatchPaper : STATE.hatchDark;
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#334155' : '#6a7f99');
    ctx.lineWidth = (isSel ? 1.8 : 1.1) / STATE.zoom;
    if (holeHalf > 0.5) {
      // Split upper & lower annular mirror blocks leaving clear central hole
      ctx.fillRect(-thick, -drawHalf, thick, drawHalf - holeHalf);
      ctx.strokeRect(-thick, -drawHalf, thick, drawHalf - holeHalf);
      ctx.fillRect(-thick, holeHalf, thick, drawHalf - holeHalf);
      ctx.strokeRect(-thick, holeHalf, thick, drawHalf - holeHalf);
    } else {
      ctx.fillRect(-thick, -drawHalf, thick, drawDia);
      ctx.strokeRect(-thick, -drawHalf, thick, drawDia);
    }

    // Front High-Reflectivity / Grating coating strictly at x = 0 (facing +x)
    const coatCol = el.type === 'deformable_mirror'
      ? (paper ? '#7c3aed' : '#b78bfa')
      : (el.type === 'grating' ? (paper ? '#b45309' : '#f59e0b') : (el.type === 'd_mirror' ? (paper ? '#0891b2' : '#22d3ee') : (paper ? '#0284c7' : '#58d5ff')));

    ctx.strokeStyle = coatCol;
    ctx.lineWidth = 2.8 / STATE.zoom;
    ctx.beginPath();
    if (el.type === 'focusing_mirror' || el.type === 'oap') {
      const sag = Math.min(thick * 0.45, 3.2);
      ctx.moveTo(0, -drawHalf);
      ctx.quadraticCurveTo(-sag, 0, 0, drawHalf);
    } else if (holeHalf > 0.5) {
      ctx.moveTo(0, -drawHalf);
      ctx.lineTo(0, -holeHalf);
      ctx.moveTo(0, holeHalf);
      ctx.lineTo(0, drawHalf);
    } else {
      ctx.moveTo(0, -drawHalf);
      ctx.lineTo(0, drawHalf);
    }
    ctx.stroke();

    // D-cut sharp open-edge bevel tick indicator
    if (el.type === 'd_mirror') {
      const cutSign = (Number(p.cut_side) || 1) >= 0 ? 1 : -1;
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2.0 / STATE.zoom;
      ctx.beginPath();
      ctx.moveTo(-thick, cutSign * drawHalf);
      ctx.lineTo(1.5, cutSign * drawHalf);
      ctx.stroke();
    }

    // Diffraction grating sawtooth groove ticks along front face
    if (el.type === 'grating') {
      ctx.strokeStyle = coatCol;
      ctx.lineWidth = 1.2 / STATE.zoom;
      const nTicks = 9;
      for (let i = 0; i <= nTicks; i++) {
        const ty = -halfD + (i / nTicks) * dia;
        ctx.beginPath();
        ctx.moveTo(0, ty);
        ctx.lineTo(3.2, ty - 2.2);
        ctx.stroke();
      }
    }

    // DM actuator pins on rear side
    if (el.type === 'deformable_mirror') {
      ctx.strokeStyle = paper ? '#6d28d9' : '#9b72f2';
      ctx.lineWidth = 1.2 / STATE.zoom;
      for (let i = -2; i <= 2; i++) {
        const ty = i * (dia * 0.16);
        ctx.beginPath();
        ctx.moveTo(-thick, ty);
        ctx.lineTo(-thick - 4, ty);
        ctx.stroke();
      }
    }
  } else if (el.type === 'laser_source') {
    const bw = Math.max(36, thick);
    const bh = Math.max(26, dia * 0.75);
    ctx.fillStyle = paper ? '#1e293b' : '#1c2533';
    ctx.strokeStyle = isSel ? '#38a6ff' : '#64748b';
    ctx.lineWidth = (isSel ? 2.0 : 1.2) / STATE.zoom;
    ctx.fillRect(-bw, -bh * 0.5, bw, bh);
    ctx.strokeRect(-bw, -bh * 0.5, bw, bh);
    // Output nozzle at x=0
    ctx.fillStyle = wavelengthColor(p.wavelength_nm, paper);
    ctx.fillRect(-2, -6, 4, 12);
  } else if (el.type === 'beamsplitter') {
    ctx.fillStyle = paper ? 'rgba(56,166,255,0.16)' : 'rgba(56,166,255,0.20)';
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#0284c7' : '#58d5ff');
    ctx.lineWidth = (isSel ? 1.8 : 1.1) / STATE.zoom;
    ctx.fillRect(-thick * 0.5, -halfD, thick, dia);
    ctx.strokeRect(-thick * 0.5, -halfD, thick, dia);
    // Partial reflective coating line at +x/2
    ctx.strokeStyle = '#f0a500';
    ctx.setLineDash([3 / STATE.zoom, 2 / STATE.zoom]);
    ctx.beginPath();
    ctx.moveTo(thick * 0.5, -halfD);
    ctx.lineTo(thick * 0.5, halfD);
    ctx.stroke();
    ctx.setLineDash([]);
  } else if (el.type === 'pbs') {
    const side = Math.max(dia, thick);
    const hs = side * 0.5;
    // Rotate +45 deg so local y-axis forms the exact diagonal polarizing film inside an axis-aligned cube
    ctx.save();
    ctx.rotate(Math.PI * 0.25);
    ctx.fillStyle = paper ? 'rgba(139,92,246,0.14)' : 'rgba(167,139,250,0.18)';
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#6d28d9' : '#a78bfa');
    ctx.lineWidth = (isSel ? 1.8 : 1.2) / STATE.zoom;
    ctx.fillRect(-hs, -hs, side, side);
    ctx.strokeRect(-hs, -hs, side, side);
    ctx.restore();
    const diagHalf = hs * Math.SQRT2;
    ctx.strokeStyle = paper ? '#7c3aed' : '#c4b5fd';
    ctx.lineWidth = 2.0 / STATE.zoom;
    ctx.setLineDash([4 / STATE.zoom, 2.5 / STATE.zoom]);
    ctx.beginPath();
    ctx.moveTo(0, -diagHalf);
    ctx.lineTo(0, diagHalf);
    ctx.stroke();
    ctx.setLineDash([]);
  } else if (el.type === 'waveplate') {
    const ww = Math.max(4, thick);
    ctx.fillStyle = paper ? 'rgba(13,148,136,0.20)' : 'rgba(45,212,191,0.24)';
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#0d9488' : '#2dd4bf');
    ctx.lineWidth = (isSel ? 1.8 : 1.3) / STATE.zoom;
    ctx.fillRect(-ww * 0.5, -halfD, ww, dia);
    ctx.strokeRect(-ww * 0.5, -halfD, ww, dia);
    // Retarder axis indicator tick
    ctx.strokeStyle = paper ? '#0f766e' : '#99f6e4';
    ctx.lineWidth = 1.5 / STATE.zoom;
    ctx.beginPath();
    ctx.moveTo(-ww * 0.8, -halfD * 0.55);
    ctx.lineTo(ww * 0.8, halfD * 0.55);
    ctx.stroke();
  } else if (el.type === 'lens') {
    const f = Number(el.focal_length_mm);
    ctx.fillStyle = paper ? 'rgba(14,165,233,0.16)' : 'rgba(56,189,248,0.20)';
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#0284c7' : '#7dd3fc');
    ctx.lineWidth = (isSel ? 1.8 : 1.2) / STATE.zoom;
    if (p.is_objective) {
      // Microscope objective stepped barrel
      ctx.beginPath();
      ctx.moveTo(-thick * 1.6, -halfD * 0.72);
      ctx.lineTo(0, -halfD * 0.72);
      ctx.lineTo(thick * 0.9, -halfD * 0.42);
      ctx.lineTo(thick * 0.9, halfD * 0.42);
      ctx.lineTo(0, halfD * 0.72);
      ctx.lineTo(-thick * 1.6, halfD * 0.72);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (!Number.isNaN(f) && f < 0) {
      // Biconcave lens
      ctx.beginPath();
      ctx.moveTo(-thick * 0.6, -halfD);
      ctx.lineTo(thick * 0.6, -halfD);
      ctx.quadraticCurveTo(0, 0, thick * 0.6, halfD);
      ctx.lineTo(-thick * 0.6, halfD);
      ctx.quadraticCurveTo(0, 0, -thick * 0.6, -halfD);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else {
      // Biconvex lens
      ctx.beginPath();
      ctx.moveTo(0, -halfD);
      ctx.quadraticCurveTo(thick * 0.9, 0, 0, halfD);
      ctx.quadraticCurveTo(-thick * 0.9, 0, 0, -halfD);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  } else if (el.type === 'prism') {
    const hp = Math.max(16, dia * 0.85);
    ctx.fillStyle = paper ? 'rgba(14,165,233,0.18)' : 'rgba(56,189,248,0.22)';
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#0284c7' : '#7dd3fc');
    ctx.lineWidth = (isSel ? 1.8 : 1.2) / STATE.zoom;
    ctx.beginPath();
    ctx.moveTo(-hp * 0.5, -halfD);
    ctx.lineTo(hp * 0.5, 0);
    ctx.lineTo(-hp * 0.5, halfD);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (el.type === 'etalon') {
    const ew = Math.max(5, thick);
    ctx.fillStyle = paper ? 'rgba(13,148,136,0.14)' : 'rgba(45,212,191,0.16)';
    ctx.fillRect(-ew * 0.5, -halfD, ew, dia);
    ctx.strokeStyle = isSel ? '#38a6ff' : (paper ? '#0d9488' : '#2dd4bf');
    ctx.lineWidth = 2.0 / STATE.zoom;
    ctx.beginPath();
    ctx.moveTo(-ew * 0.5, -halfD); ctx.lineTo(-ew * 0.5, halfD);
    ctx.moveTo(ew * 0.5, -halfD); ctx.lineTo(ew * 0.5, halfD);
    ctx.stroke();
  } else if (el.type === 'filter') {
    ctx.fillStyle = paper ? 'rgba(168,85,247,0.18)' : 'rgba(168,85,247,0.24)';
    ctx.strokeStyle = isSel ? '#38a6ff' : '#a855f7';
    ctx.lineWidth = (isSel ? 1.8 : 1.1) / STATE.zoom;
    ctx.fillRect(-thick * 0.5, -halfD, thick, dia);
    ctx.strokeRect(-thick * 0.5, -halfD, thick, dia);
  } else if (el.type === 'aperture') {
    const caHalf = Math.min(halfD, (Number(el.clear_aperture_mm) || dia * 0.5) * 0.5);
    ctx.fillStyle = paper ? '#334155' : '#475569';
    ctx.strokeStyle = isSel ? '#38a6ff' : '#94a3b8';
    ctx.lineWidth = 1 / STATE.zoom;
    ctx.fillRect(-thick * 0.5, -halfD, thick, halfD - caHalf);
    ctx.strokeRect(-thick * 0.5, -halfD, thick, halfD - caHalf);
    ctx.fillRect(-thick * 0.5, caHalf, thick, halfD - caHalf);
    ctx.strokeRect(-thick * 0.5, caHalf, thick, halfD - caHalf);
  } else if (el.type === 'camera' || el.type === 'target') {
    const bodyW = Math.max(14, thick);
    const col = el.type === 'camera' ? (paper ? '#047857' : '#29cc8a') : (paper ? '#b91c1c' : '#eb4d55');
    ctx.fillStyle = paper ? '#f1f5f9' : '#18202c';
    ctx.strokeStyle = isSel ? '#38a6ff' : col;
    ctx.lineWidth = (isSel ? 2.0 : 1.3) / STATE.zoom;
    ctx.fillRect(-bodyW, -halfD, bodyW, dia);
    ctx.strokeRect(-bodyW, -halfD, bodyW, dia);
    // Active sensor front face at x=0
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.6 / STATE.zoom;
    ctx.beginPath();
    ctx.moveTo(0, -halfD * 0.85);
    ctx.lineTo(0, halfD * 0.85);
    ctx.stroke();
  }

  ctx.restore();
}

function drawElementLabels(ctx, elements, paper, tableW, tableH) {
  const placed = [];
  const fontPx = 10.2 / STATE.zoom;
  const padX = 4 / STATE.zoom;
  const padY = 2.5 / STATE.zoom;
  const boxH = 13.5 / STATE.zoom;

  // Reserve selected element's rotation handle region so no label collides with it
  const selEl = getSelectedElement();
  if (selEl && selEl.type !== 'chamber') {
    const rh = getRotationHandleWorld(selEl);
    placed.push({
      x1: rh.x - 16 / STATE.zoom,
      y1: rh.y - 14 / STATE.zoom,
      x2: rh.x + 68 / STATE.zoom,
      y2: rh.y + 14 / STATE.zoom,
    });
  }

  const overlaps = (a, b) => !(a.x2 < b.x1 || a.x1 > b.x2 || a.y2 < b.y1 || a.y1 > b.y2);

  ctx.save();
  ctx.font = `bold ${fontPx}px Consolas, "Malgun Gothic", monospace`;

  for (const el of elements) {
    if (el.type === 'chamber') continue;
    const isSel = el.id === STATE.selectedId;
    const text = el.label || el.id;
    const halfD = (Number(el.diameter_mm) || 50.8) * 0.5;
    const tw = ctx.measureText(text).width + padX * 2;
    const rad = (Number(el.angle_deg) || 0) * Math.PI / 180;
    const ny = Math.sin(rad);
    const nx = Math.cos(rad);

    // Prefer side opposite outward normal (especially for selected element to avoid rotation handle!)
    const preferTop = (isSel && ny > 0.2) || (el.y > tableH - 70);
    const gapY = halfD + 11 / STATE.zoom;
    const gapX = halfD + 10 / STATE.zoom;

    // Candidate box centers: [below, above, right, left, below-far, above-far]
    const cands = preferTop
      ? [
          { cx: el.x, cy: el.y - gapY },
          { cx: el.x, cy: el.y + gapY },
          { cx: el.x - Math.sign(nx || 1) * (gapX + tw * 0.45), cy: el.y },
          { cx: el.x + gapX + tw * 0.45, cy: el.y },
          { cx: el.x, cy: el.y - gapY - boxH * 1.25 },
          { cx: el.x, cy: el.y + gapY + boxH * 1.25 },
        ]
      : [
          { cx: el.x, cy: el.y + gapY },
          { cx: el.x, cy: el.y - gapY },
          { cx: el.x + gapX + tw * 0.45, cy: el.y },
          { cx: el.x - gapX - tw * 0.45, cy: el.y },
          { cx: el.x, cy: el.y + gapY + boxH * 1.25 },
          { cx: el.x, cy: el.y - gapY - boxH * 1.25 },
        ];

    // Clamp horizontally so left-edge elements (e.g. SRC) never clip into the left ruler!
    const clampBox = (cx, cy) => {
      let x1 = cx - tw * 0.5;
      if (x1 < 4) x1 = 4;
      if (x1 + tw > tableW - 4) x1 = Math.max(4, tableW - 4 - tw);
      const y1 = cy - boxH * 0.5;
      return { x1, y1, x2: x1 + tw, y2: y1 + boxH };
    };

    let chosen = clampBox(cands[0].cx, cands[0].cy);
    for (const c of cands) {
      const box = clampBox(c.cx, c.cy);
      if (!placed.some(p => overlaps(box, p))) {
        chosen = box;
        break;
      }
    }
    placed.push(chosen);

    // Subtle crisp pill backdrop for 100% legibility over beams/grid
    ctx.fillStyle = paper ? 'rgba(255,255,255,0.84)' : 'rgba(17,21,27,0.82)';
    ctx.fillRect(chosen.x1, chosen.y1, tw, boxH);
    if (isSel) {
      ctx.strokeStyle = 'rgba(56,166,255,0.65)';
      ctx.lineWidth = 0.9 / STATE.zoom;
      ctx.strokeRect(chosen.x1, chosen.y1, tw, boxH);
    }

    ctx.fillStyle = isSel ? '#38a6ff' : (paper ? '#0f172a' : '#dce4ee');
    ctx.textAlign = 'center';
    ctx.fillText(text, (chosen.x1 + chosen.x2) * 0.5, chosen.y2 - padY - 1.2 / STATE.zoom);
  }
  ctx.restore();
}

function drawSelectionOverlay(ctx, el, paper) {
  const rad = (Number(el.angle_deg) || 0) * Math.PI / 180;
  const h = getRotationHandleWorld(el);

  ctx.save();
  // Dashed outward normal n_hat line
  ctx.strokeStyle = '#38a6ff';
  ctx.lineWidth = 1.2 / STATE.zoom;
  ctx.setLineDash([4 / STATE.zoom, 3 / STATE.zoom]);
  ctx.beginPath();
  ctx.moveTo(el.x, el.y);
  ctx.lineTo(h.x, h.y);
  ctx.stroke();
  ctx.setLineDash([]);

  // Center pivot square
  const ps = 3.5 / STATE.zoom;
  ctx.fillStyle = '#38a6ff';
  ctx.fillRect(el.x - ps, el.y - ps, ps * 2, ps * 2);

  // Rotation handle knob at tip of normal
  const hr = 5.5 / STATE.zoom;
  ctx.fillStyle = paper ? '#ffffff' : '#11151b';
  ctx.strokeStyle = '#38a6ff';
  ctx.lineWidth = 1.8 / STATE.zoom;
  ctx.beginPath();
  ctx.arc(h.x, h.y, hr, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Label n̂ and angle near handle
  ctx.fillStyle = '#38a6ff';
  ctx.font = `bold ${10 / STATE.zoom}px Consolas, monospace`;
  ctx.textAlign = 'left';
  const tag = REFLECTOR_TYPES.has(el.type) ? `n̂ ${fmtNum(el.angle_deg, 1)}°` : `${fmtNum(el.angle_deg, 1)}°`;
  ctx.fillText(tag, h.x + 8 / STATE.zoom, h.y + 3 / STATE.zoom);
  ctx.restore();
}

function drawSafetyBadges(ctx, hits, paper) {
  const seen = new Set();
  for (const h of hits) {
    if (!h.status || h.status === 'OK') continue;
    if (seen.has(h.element_id)) continue;
    seen.add(h.element_id);

    const isDanger = h.status === 'DANGER' || h.status === 'BLOCKED';
    let txt = h.status;
    if (h.status !== 'BLOCKED') {
      if (h.lidt_pct >= 80) txt = `LIDT ${Math.round(h.lidt_pct)}%`;
      else if (h.ca_fill_pct >= 85) txt = `CLIP ${Math.round(h.ca_fill_pct)}%`;
    }

    ctx.save();
    ctx.font = `bold ${9.5 / STATE.zoom}px Consolas, monospace`;
    const tw = ctx.measureText(txt).width + 8 / STATE.zoom;
    const th = 14 / STATE.zoom;
    const bx = h.x + 8 / STATE.zoom;
    const by = h.y - 24 / STATE.zoom;

    ctx.fillStyle = isDanger ? (paper ? '#fee2e2' : '#3a1418') : (paper ? '#fef3c7' : '#36270a');
    ctx.strokeStyle = isDanger ? '#eb4d55' : '#f0a500';
    ctx.lineWidth = 1.2 / STATE.zoom;
    ctx.fillRect(bx, by, tw, th);
    ctx.strokeRect(bx, by, tw, th);

    ctx.fillStyle = isDanger ? (paper ? '#b91c1c' : '#ff8a90') : (paper ? '#92400e' : '#ffd166');
    ctx.textAlign = 'left';
    ctx.fillText(txt, bx + 4 / STATE.zoom, by + 10.5 / STATE.zoom);
    ctx.restore();
  }
}

function drawMechanicalClearanceOverlay(ctx, mech, paper) {
  const drawCallout = (x1, y1, x2, y2, txt, isDanger) => {
    ctx.save();
    const col = isDanger ? '#eb4d55' : '#f0a500';
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.4 / STATE.zoom;
    ctx.setLineDash([4 / STATE.zoom, 3 / STATE.zoom]);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);

    const r = 3.0 / STATE.zoom;
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(x1, y1, r, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(x2, y2, r, 0, Math.PI * 2); ctx.fill();

    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5 - 10 / STATE.zoom;
    ctx.font = `bold ${9.5 / STATE.zoom}px Consolas, monospace`;
    const tw = ctx.measureText(txt).width + 8 / STATE.zoom;
    const th = 14 / STATE.zoom;
    ctx.fillStyle = isDanger ? (paper ? '#fee2e2' : '#3a1418') : (paper ? '#fef3c7' : '#36270a');
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.1 / STATE.zoom;
    ctx.fillRect(mx - tw * 0.5, my - th * 0.5, tw, th);
    ctx.strokeRect(mx - tw * 0.5, my - th * 0.5, tw, th);
    ctx.fillStyle = isDanger ? (paper ? '#b91c1c' : '#ff8a90') : (paper ? '#92400e' : '#ffd166');
    ctx.textAlign = 'center';
    ctx.fillText(txt, mx, my + 3.5 / STATE.zoom);
    ctx.restore();
  };

  for (const c of (mech.mount_collisions || [])) {
    const isDanger = c.severity === 'COLLISION';
    const txt = isDanger
      ? `COLLIDE ${c.gap_mm.toFixed(1)}mm`
      : `GAP ${c.gap_mm.toFixed(1)}mm`;
    drawCallout(c.ax, c.ay, c.bx, c.by, txt, isDanger);
  }
  for (const b of (mech.beam_clearances || [])) {
    const isDanger = b.severity === 'CLIP';
    const txt = isDanger
      ? `EDGE CLIP ${b.clearance_mm.toFixed(1)}mm`
      : `CLR ${b.clearance_mm.toFixed(1)}mm`;
    drawCallout(b.x_beam, b.y_beam, b.x_elem, b.y_elem, txt, isDanger);
  }

  for (const g of (mech.ghost_hazards || [])) {
    const isDanger = g.severity === 'DANGER';
    ctx.save();
    ctx.strokeStyle = isDanger ? '#f43f5e' : '#e879f9';
    ctx.lineWidth = 1.3 / STATE.zoom;
    ctx.setLineDash([4 / STATE.zoom, 3 / STATE.zoom]);
    ctx.beginPath();
    ctx.moveTo(g.x1, g.y1);
    ctx.lineTo(g.x2, g.y2);
    ctx.stroke();
    ctx.setLineDash([]);
    const r = 4.5 / STATE.zoom;
    ctx.beginPath();
    ctx.arc(g.focus_x, g.focus_y, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    const gTxt = g.kind === 'RETRO_TO_SOURCE'
      ? `GHOST RETRO (${g.ar_reflectivity_pct}%)`
      : `GHOST ${g.target_lidt_pct.toFixed(0)}% LIDT`;
    drawCallout(g.x1, g.y1, g.focus_x, g.focus_y, gTxt, isDanger);
  }
}

function drawMeasureOverlay(ctx, paper) {
  const p1 = STATE.measurePts[0];
  const p2 = STATE.measurePts.length >= 2 ? STATE.measurePts[1] : STATE.mouseWorld;
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const dist = Math.hypot(dx, dy);
  const ang = normAngle(Math.atan2(dy, dx) * 180 / Math.PI);

  ctx.save();
  ctx.strokeStyle = '#38a6ff';
  ctx.lineWidth = 1.4 / STATE.zoom;
  ctx.setLineDash([5 / STATE.zoom, 3 / STATE.zoom]);
  ctx.beginPath();
  ctx.moveTo(p1.x, p1.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.stroke();
  ctx.setLineDash([]);

  for (const pt of [p1, p2]) {
    ctx.fillStyle = '#38a6ff';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 3.5 / STATE.zoom, 0, Math.PI * 2);
    ctx.fill();
  }

  const label = `L=${dist.toFixed(1)}mm  ΔX=${dx.toFixed(1)}  ΔY=${dy.toFixed(1)}  θ=${ang.toFixed(1)}°`;
  dom.measureHud.textContent = label;
  dom.measureHud.classList.add('show');

  const mx = (p1.x + p2.x) * 0.5;
  const my = (p1.y + p2.y) * 0.5 - 8 / STATE.zoom;
  ctx.font = `bold ${10.5 / STATE.zoom}px Consolas, monospace`;
  ctx.textAlign = 'center';
  ctx.fillStyle = paper ? '#0369a1' : '#9dd4ff';
  ctx.fillText(`${dist.toFixed(1)} mm (${ang.toFixed(1)}°)`, mx, my);
  ctx.restore();
}

// =========================================================================
// HIT TESTING & POINTER INTERACTIONS
// =========================================================================
function hitTestElement(wx, wy) {
  const elems = STATE.scene.elements || [];
  // Prefer non-chamber elements first
  for (let i = elems.length - 1; i >= 0; i--) {
    const el = elems[i];
    if (el.type === 'chamber') continue;
    const r = Math.max(18 / STATE.zoom, (Number(el.diameter_mm) || 50) * 0.55);
    if (Math.hypot(wx - el.x, wy - el.y) <= r) return el;
  }
  // Check chamber borders (not interior, so elements inside remain selectable!)
  for (let i = elems.length - 1; i >= 0; i--) {
    const el = elems[i];
    if (el.type !== 'chamber') continue;
    const p = el.params || {};
    const hw = (Number(p.width_mm) || 400) * 0.5;
    const hh = (Number(p.height_mm) || 300) * 0.5;
    const tol = 10 / STATE.zoom;
    const dx = Math.abs(wx - el.x);
    const dy = Math.abs(wy - el.y);
    const onX = Math.abs(dx - hw) <= tol && dy <= hh + tol;
    const onY = Math.abs(dy - hh) <= tol && dx <= hw + tol;
    if (onX || onY) return el;
  }
  return null;
}

function setTool(tool) {
  STATE.tool = tool;
  dom.toolSelect.classList.toggle('active', tool === 'select');
  dom.toolMeasure.classList.toggle('active', tool === 'measure');
  if (tool !== 'measure') {
    STATE.measurePts = [];
    dom.measureHud.classList.remove('show');
  }
  renderAll();
}

function bindCanvasEvents() {
  const canvas = dom.benchCanvas;

  canvas.addEventListener('pointerdown', e => {
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const w = screenToWorld(sx, sy);
    STATE.mouseScreen = { x: sx, y: sy };
    STATE.mouseWorld = w;

    // Pan with middle mouse or Space + Left
    if (e.button === 1 || (e.button === 0 && STATE.spaceDown)) {
      STATE.dragMode = 'pan';
      STATE.dragStartScreen = { x: sx, y: sy };
      STATE.dragStartPan = { x: STATE.panX, y: STATE.panY };
      canvas.setPointerCapture(e.pointerId);
      e.preventDefault();
      return;
    }

    if (e.button !== 0) return;

    // Measure Tool
    if (STATE.tool === 'measure') {
      // Snap to nearby element center if close
      const near = hitTestElement(w.x, w.y);
      const pt = (near && near.type !== 'chamber')
        ? { x: near.x, y: near.y }
        : { x: snapCoord(w.x), y: snapCoord(w.y) };
      if (STATE.measurePts.length >= 2) STATE.measurePts = [pt];
      else STATE.measurePts.push(pt);
      renderAll();
      return;
    }

    // Check rotation handle on currently selected element
    const sel = getSelectedElement();
    if (sel && sel.type !== 'chamber') {
      const h = getRotationHandleWorld(sel);
      if (Math.hypot(w.x - h.x, w.y - h.y) <= 12 / STATE.zoom) {
        pushUndoSnapshot();
        STATE.dragMode = 'rotate';
        STATE.dragChanged = false;
        canvas.setPointerCapture(e.pointerId);
        return;
      }
    }

    // Hit test optical element
    const hitEl = hitTestElement(w.x, w.y);
    if (hitEl) {
      STATE.selectedId = hitEl.id;
      STATE.dragMode = 'move';
      STATE.dragStartScreen = { x: sx, y: sy };
      STATE.dragElemOrig = { x: hitEl.x, y: hitEl.y };
      STATE.dragChanged = false;
      canvas.setPointerCapture(e.pointerId);
      renderSceneTree();
      renderInspector();
      updatePsfSelector();
      renderAll();
    } else {
      STATE.selectedId = null;
      renderSceneTree();
      renderInspector();
      renderAll();
    }
  });

  canvas.addEventListener('pointermove', e => {
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const w = screenToWorld(sx, sy);
    STATE.mouseScreen = { x: sx, y: sy };
    STATE.mouseWorld = w;

    const grid = (STATE.scene.table && STATE.scene.table.grid_mm) || 25;
    dom.hudCoord.textContent = `X: ${w.x.toFixed(1)} mm  Y: ${w.y.toFixed(1)} mm`;
    dom.hudHole.textContent = `M6 (${Math.round(w.x / grid)}, ${Math.round(w.y / grid)})`;
    dom.hudZoom.textContent = `${Math.round(STATE.zoom * 100)}%`;

    if (STATE.dragMode === 'pan') {
      STATE.panX = STATE.dragStartPan.x + (sx - STATE.dragStartScreen.x);
      STATE.panY = STATE.dragStartPan.y + (sy - STATE.dragStartScreen.y);
      renderAll();
      return;
    }

    if (STATE.dragMode === 'move') {
      const el = getSelectedElement();
      if (el && STATE.dragElemOrig) {
        const dxW = (sx - STATE.dragStartScreen.x) / STATE.zoom;
        const dyW = (sy - STATE.dragStartScreen.y) / STATE.zoom;
        const nx = snapCoord(STATE.dragElemOrig.x + dxW);
        const ny = snapCoord(STATE.dragElemOrig.y + dyW);
        if (nx !== el.x || ny !== el.y) {
          if (!STATE.dragChanged) {
            pushUndoSnapshot();
            STATE.dragChanged = true;
          }
          el.x = nx;
          el.y = ny;
          STATE.sceneRev++;
          renderInspector();
          scheduleTrace(false);
          renderAll();
        }
      }
      return;
    }

    if (STATE.dragMode === 'rotate') {
      const el = getSelectedElement();
      if (el) {
        let deg = Math.atan2(w.y - el.y, w.x - el.x) * 180 / Math.PI;
        if (e.shiftKey) deg = Math.round(deg / 5) * 5;
        else deg = Math.round(deg * 2) / 2;
        el.angle_deg = normAngle(deg);
        STATE.sceneRev++;
        STATE.dragChanged = true;
        renderInspector();
        scheduleTrace(false);
        renderAll();
      }
      return;
    }

    renderRulers();
    if (STATE.tool === 'measure' && STATE.measurePts.length === 1) {
      renderAll();
    }
  });

  canvas.addEventListener('pointerup', e => {
    if (STATE.dragMode) {
      if (STATE.dragChanged) scheduleTrace(true);
      STATE.dragMode = null;
      STATE.dragElemOrig = null;
      STATE.dragChanged = false;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    }
  });

  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const before = screenToWorld(sx, sy);
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    STATE.zoom = Math.max(0.12, Math.min(8.0, STATE.zoom * factor));
    STATE.panX = sx - before.x * STATE.zoom;
    STATE.panY = sy - before.y * STATE.zoom;
    dom.hudZoom.textContent = `${Math.round(STATE.zoom * 100)}%`;
    renderAll();
  }, { passive: false });
}

function bindKeyboardShortcuts() {
  document.addEventListener('keydown', e => {
    const tag = (e.target && e.target.tagName || '').toLowerCase();
    const editing = tag === 'input' || tag === 'textarea' || tag === 'select';

    if (e.code === 'Space' && !editing) {
      if (e.target && (e.target.closest('button') || e.target.closest('.dof-chip') || e.target.getAttribute('role') === 'button')) {
        return;
      }
      STATE.spaceDown = true;
      dom.benchCanvas.style.cursor = 'grab';
      e.preventDefault();
      return;
    }

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      const tab = document.querySelector('.dock-tab[data-dock="copilot"]');
      if (tab) tab.click();
      if (dom.copilotPrompt) dom.copilotPrompt.focus();
      return;
    }

    if ((e.ctrlKey || e.metaKey) && !editing) {
      if (e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) doRedo(); else doUndo();
        return;
      }
      if (e.key.toLowerCase() === 'y') {
        e.preventDefault();
        doRedo();
        return;
      }
      if (e.key.toLowerCase() === 'd') {
        e.preventDefault();
        duplicateSelected();
        return;
      }
    }

    if (editing) return;

    if (e.key.toLowerCase() === 'f') { fitToView(); return; }
    if (e.key.toLowerCase() === 'm') { setTool(STATE.tool === 'measure' ? 'select' : 'measure'); return; }
    if (e.key.toLowerCase() === 'v') { setTool('select'); return; }
    if (e.key === 'Escape') {
      STATE.measurePts = [];
      dom.measureHud.classList.remove('show');
      setTool('select');
      return;
    }
    if (e.key === 'Delete' || e.key === 'Backspace') {
      deleteSelected();
      return;
    }

    // Arrow key micro-nudge (1 mm, Shift = 25 mm)
    const el = getSelectedElement();
    if (el && ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.key)) {
      e.preventDefault();
      pushUndoSnapshot();
      const step = e.shiftKey ? 25 : 1;
      if (e.key === 'ArrowLeft') el.x -= step;
      if (e.key === 'ArrowRight') el.x += step;
      if (e.key === 'ArrowUp') el.y -= step;
      if (e.key === 'ArrowDown') el.y += step;
      onSceneChanged(false);
    }
  });

  document.addEventListener('keyup', e => {
    if (e.code === 'Space') {
      STATE.spaceDown = false;
      dom.benchCanvas.style.cursor = 'crosshair';
    }
  });
}

// =========================================================================
// BOOTSTRAP
// =========================================================================
function init() {
  [
    'cadShell', 'connLed', 'presetSelect', 'btnOpenJson', 'btnSaveJson', 'fileJsonInput',
    'toolSelect', 'toolMeasure', 'btnBeamTrue', 'btnBeamVis3x', 'btnClearance', 'btnPoly', 'btnFit', 'btnTheme', 'btnUndo', 'btnRedo',
    'btnExpSvg', 'btnExpPng', 'btnExpDxf', 'btnExpBom',
    'elemCountTag', 'sceneTree', 'rulerTop', 'rulerLeft', 'canvasWrap', 'benchCanvas',
    'hudCoord', 'hudHole', 'hudZoom', 'hudOpl', 'beamVisBadge', 'measureHud',
    'inspSelTag', 'inspectorBody', 'dockAlertBadge', 'dockFocusBadge', 'dockCopilotBadge', 'dockSummaryText', 'btnToggleDock',
    'profileCanvas', 'profileStats', 'dofAuditBar', 'dofChips', 'btnBeamWalk', 'bomTbody', 'psfImgBox', 'psfElemSelect', 'btnCloseDmLoop', 'btnRefreshPsf', 'psfMetricsGrid', 'psfFootnote',
    'copilotMode', 'copilotPrompt', 'btnRunCopilot', 'copilotLlmCfg', 'llmBaseUrl', 'llmModel', 'llmApiKey', 'copilotLog',
    'dockTolBadge', 'btnRunTol', 'tolDetSelect', 'tolSigmaAng', 'tolSigmaPos', 'tolTrials', 'tolKpiBox', 'tolTopTag', 'tolRmsTag', 'tolTornadoCanvas', 'tolScatterCanvas',
    'dockBcBadge', 'btnBcUpload', 'btnBcSample', 'fileBcInput', 'bcDetSelect', 'bcPixelUm', 'bcImgBox', 'bcSliceTitle', 'btnBcGauss', 'btnBcAnnular', 'btnBcAxisX', 'btnBcAxisY', 'bcSliceCanvas', 'bcMetricsBox',
    'statusMsg', 'sbWaist', 'sbIntensity', 'sbA0', 'sbAlerts'
  ].forEach(id => { dom[id] = $(id); });

  // Toolbar bindings
  dom.presetSelect.addEventListener('change', () => loadPresetById(dom.presetSelect.value, true));

  dom.toolSelect.addEventListener('click', () => setTool('select'));
  dom.toolMeasure.addEventListener('click', () => setTool('measure'));

  document.querySelectorAll('.snap-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.snap-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      STATE.snapMm = Number(btn.dataset.snap) || 0;
      setStatus(`GRID SNAP: ${STATE.snapMm ? STATE.snapMm + ' mm' : 'FREE'}`);
    });
  });

  document.querySelectorAll('.beam-scale-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const sc = Number(btn.dataset.bscale) || 1;
      STATE.beamVisScale = sc;
      dom.btnBeamTrue.classList.toggle('active', sc === 1);
      dom.btnBeamVis3x.classList.toggle('active', false);
      dom.btnBeamVis3x.classList.toggle('warn-active', sc > 1);
      dom.beamVisBadge.classList.toggle('show', sc > 1);
      setStatus(sc > 1 ? 'BEAM DISPLAY: 3x VISUAL EXAGGERATION (NOT 1:1)' : 'BEAM DISPLAY: 1:1 TRUE PHYSICAL 1/e² SCALE');
      renderAll();
    });
  });

  dom.btnClearance.addEventListener('click', () => {
    STATE.showClearance = !STATE.showClearance;
    dom.btnClearance.classList.toggle('active', STATE.showClearance);
    setStatus(`CLEARANCE OVERLAY: ${STATE.showClearance ? 'ON' : 'OFF'}`);
    renderAll();
  });

  if (dom.btnPoly) {
    dom.btnPoly.addEventListener('click', () => {
      STATE.showPoly = !STATE.showPoly;
      dom.btnPoly.classList.toggle('active', STATE.showPoly);
      if (STATE.showPoly) {
        setStatus('POLYCHROMATIC FAN: ON (COMPUTING SPECTRAL RAYS...)');
        runPolychromaticFan(null);
      } else {
        setStatus('POLYCHROMATIC FAN: OFF');
        renderAll();
        renderProfileChart();
      }
    });
  }

  dom.btnFit.addEventListener('click', fitToView);
  dom.btnTheme.addEventListener('click', () => {
    STATE.paperMode = !STATE.paperMode;
    dom.canvasWrap.classList.toggle('paper-mode', STATE.paperMode);
    dom.btnTheme.classList.toggle('active', STATE.paperMode);
    dom.btnTheme.textContent = STATE.paperMode ? 'DARK' : 'PAPER';
    renderAll();
  });

  dom.btnUndo.addEventListener('click', doUndo);
  dom.btnRedo.addEventListener('click', doRedo);

  // JSON Save / Open
  dom.btnSaveJson.addEventListener('click', () => {
    const raw = JSON.stringify(STATE.scene, null, 2);
    const blob = new Blob([raw], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(STATE.scene.name || 'optibench').replace(/[^A-Za-z0-9._-]+/g, '_')}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus('SAVED SCENE JSON');
  });

  dom.btnOpenJson.addEventListener('click', () => dom.fileJsonInput.click());
  dom.fileJsonInput.addEventListener('change', async () => {
    const f = dom.fileJsonInput.files && dom.fileJsonInput.files[0];
    if (!f) return;
    try {
      const parsed = JSON.parse(await f.text());
      if (!parsed || !Array.isArray(parsed.elements)) throw new Error('Invalid scene JSON (missing elements[])');
      pushUndoSnapshot();
      STATE.scene = parsed;
      STATE.selectedId = null;
      fitToView();
      onSceneChanged(true);
      setStatus(`LOADED FILE: ${f.name}`);
    } catch (err) {
      setStatus(`OPEN FAILED: ${err.message}`);
    }
    dom.fileJsonInput.value = '';
  });

  // One-click exports
  dom.btnExpSvg.addEventListener('click', () =>
    triggerExport('/api/export/svg', { scene: STATE.scene, theme: 'paper', include_profile: true }, 'optibench_paper.svg')
  );
  dom.btnExpPng.addEventListener('click', () =>
    triggerExport('/api/export/png', { scene: STATE.scene, theme: STATE.paperMode ? 'paper' : 'dark', dpi: 300 }, 'optibench_300dpi.png')
  );
  dom.btnExpDxf.addEventListener('click', () =>
    triggerExport('/api/export/dxf', { scene: STATE.scene }, 'optibench.dxf')
  );
  dom.btnExpBom.addEventListener('click', () =>
    triggerExport('/api/export/bom', { scene: STATE.scene }, 'optibench_BOM.csv')
  );

  // Palette click-to-add
  document.querySelectorAll('[data-add]').forEach(btn => {
    btn.addEventListener('click', () => addElement(btn.dataset.add));
  });

  // Scene tree & BOM row selection delegation
  dom.sceneTree.addEventListener('click', e => {
    const row = e.target.closest('.tree-row');
    if (!row) return;
    STATE.selectedId = row.dataset.eid;
    renderSceneTree();
    renderInspector();
    updatePsfSelector();
    renderBomTable();
    renderAll();
  });

  dom.bomTbody.addEventListener('click', e => {
    const tr = e.target.closest('tr[data-eid]');
    if (!tr) return;
    STATE.selectedId = tr.dataset.eid;
    renderSceneTree();
    renderInspector();
    updatePsfSelector();
    renderBomTable();
    renderAll();
  });

  if (dom.dofChips) {
    const selectDofChip = chip => {
      if (!chip) return;
      STATE.selectedId = chip.dataset.eid;
      renderSceneTree();
      renderInspector();
      updatePsfSelector();
      renderBomTable();
      renderAll();
    };
    dom.dofChips.addEventListener('click', e => {
      selectDofChip(e.target.closest('.dof-chip[data-eid]'));
    });
    dom.dofChips.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        const chip = e.target.closest('.dof-chip[data-eid]');
        if (chip) {
          e.preventDefault();
          selectDofChip(chip);
        }
      }
    });
  }

  if (dom.btnBeamWalk) {
    dom.btnBeamWalk.addEventListener('click', () => runOptimizeLayout('beam_walk'));
  }

  // Bottom dock tabs & collapse
  document.querySelectorAll('.dock-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.dock-tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.dock-pane').forEach(p => p.classList.remove('active'));
      tab.classList.add('active');
      STATE.dockTab = tab.dataset.dock;
      $(`pane-${STATE.dockTab}`).classList.add('active');
      if (STATE.dockCollapsed) {
        STATE.dockCollapsed = false;
        dom.cadShell.classList.remove('dock-collapsed');
        dom.btnToggleDock.textContent = '▼';
      }
      if (STATE.dockTab === 'profile') setTimeout(renderProfileChart, 10);
      if (STATE.dockTab === 'psf') refreshFocalPsf(false);
      if (STATE.dockTab === 'tolerance') {
        if (!STATE.tolResult) runToleranceAudit();
        else setTimeout(renderTolerancePanels, 10);
      }
      if (STATE.dockTab === 'beamcmp') {
        if (!STATE.bcResult) runBeamCompare({ sample_mode: true });
        else setTimeout(renderBeamComparePanels, 10);
      }
    });
  });

  if (dom.btnRunTol) dom.btnRunTol.addEventListener('click', runToleranceAudit);
  if (dom.tolDetSelect) dom.tolDetSelect.addEventListener('change', runToleranceAudit);
  if (dom.btnBcSample) dom.btnBcSample.addEventListener('click', () => runBeamCompare({ sample_mode: true }));
  if (dom.bcDetSelect) dom.bcDetSelect.addEventListener('change', () => runBeamCompare(null));
  if (dom.bcPixelUm) dom.bcPixelUm.addEventListener('change', () => {
    if (STATE.bcLastPayload && !STATE.bcLastPayload.sample_mode) runBeamCompare(null);
  });
  if (dom.btnBcUpload && dom.fileBcInput) {
    dom.btnBcUpload.addEventListener('click', () => dom.fileBcInput.click());
    dom.fileBcInput.addEventListener('change', async () => {
      const f = dom.fileBcInput.files && dom.fileBcInput.files[0];
      if (!f) return;
      // Reserve sequence token BEFORE async file reading so earlier selections/requests cannot overwrite
      const uploadSeq = (STATE.bcReqSeq = (STATE.bcReqSeq || 0) + 1);
      try {
        if (f.size > 4 * 1024 * 1024) throw new Error('File exceeds 4 MiB limit');
        if (f.name.toLowerCase().endsWith('.csv') || f.type === 'text/csv') {
          const txt = await f.text();
          if (uploadSeq !== STATE.bcReqSeq) return;
          await runBeamCompare({ csv_text: txt, sample_mode: false }, uploadSeq);
        } else {
          const dataUrl = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result || ''));
            reader.onerror = () => reject(new Error('Failed to read image file'));
            reader.readAsDataURL(f);
          });
          if (uploadSeq !== STATE.bcReqSeq) return;
          await runBeamCompare({ image_base64: dataUrl, sample_mode: false }, uploadSeq);
        }
      } catch (err) {
        if (uploadSeq !== STATE.bcReqSeq) return;
        clearBeamCompareError(err.message);
        setStatus(`UPLOAD FAILED: ${err.message}`);
      }
      dom.fileBcInput.value = '';
    });
  }
  if (dom.btnBcGauss && dom.btnBcAnnular) {
    dom.btnBcGauss.addEventListener('click', () => {
      STATE.bcMode = 'gaussian';
      dom.btnBcGauss.classList.add('active');
      dom.btnBcAnnular.classList.remove('active');
      runBeamCompare(null);
    });
    dom.btnBcAnnular.addEventListener('click', () => {
      STATE.bcMode = 'annular';
      dom.btnBcAnnular.classList.add('active');
      dom.btnBcGauss.classList.remove('active');
      runBeamCompare(null);
    });
  }
  if (dom.btnBcAxisX && dom.btnBcAxisY) {
    dom.btnBcAxisX.addEventListener('click', () => {
      STATE.bcAxis = 'x';
      dom.btnBcAxisX.classList.add('active');
      dom.btnBcAxisY.classList.remove('active');
      renderBeamComparePanels();
    });
    dom.btnBcAxisY.addEventListener('click', () => {
      if (dom.btnBcAxisY.disabled) return;
      STATE.bcAxis = 'y';
      dom.btnBcAxisY.classList.add('active');
      dom.btnBcAxisX.classList.remove('active');
      renderBeamComparePanels();
    });
  }

  dom.btnToggleDock.addEventListener('click', () => {
    STATE.dockCollapsed = !STATE.dockCollapsed;
    dom.cadShell.classList.toggle('dock-collapsed', STATE.dockCollapsed);
    dom.btnToggleDock.textContent = STATE.dockCollapsed ? '▲' : '▼';
    setTimeout(() => { renderAll(); renderProfileChart(); }, 20);
  });

  if (dom.btnCloseDmLoop) {
    dom.btnCloseDmLoop.addEventListener('click', () => {
      runOptimizeLayout('dm_strehl', { detector_id: dom.psfElemSelect ? dom.psfElemSelect.value : null });
    });
  }
  dom.btnRefreshPsf.addEventListener('click', () => refreshFocalPsf(true));
  dom.psfElemSelect.addEventListener('change', () => refreshFocalPsf(true));

  // Copilot bindings (API key kept strictly in browser sessionStorage, never on disk)
  try {
    const savedUrl = sessionStorage.getItem('optibench_llm_url');
    const savedModel = sessionStorage.getItem('optibench_llm_model');
    const savedKey = sessionStorage.getItem('optibench_llm_key');
    if (savedUrl) dom.llmBaseUrl.value = savedUrl;
    if (savedModel) dom.llmModel.value = savedModel;
    if (savedKey) dom.llmApiKey.value = savedKey;
  } catch (_) {}

  const persistLlmCfg = () => {
    try {
      sessionStorage.setItem('optibench_llm_url', dom.llmBaseUrl.value || '');
      sessionStorage.setItem('optibench_llm_model', dom.llmModel.value || '');
      sessionStorage.setItem('optibench_llm_key', dom.llmApiKey.value || '');
    } catch (_) {}
  };
  dom.llmBaseUrl.addEventListener('change', persistLlmCfg);
  dom.llmModel.addEventListener('change', persistLlmCfg);
  dom.llmApiKey.addEventListener('change', persistLlmCfg);

  const updateCopilotBadge = () => {
    const m = dom.copilotMode.value;
    dom.copilotLlmCfg.style.display = m === 'openai' ? 'flex' : 'none';
    if (m === 'codex_cli') {
      dom.dockCopilotBadge.textContent = 'CODEX READY';
      dom.dockCopilotBadge.className = 'dock-badge ok';
    } else if (m === 'openai') {
      dom.dockCopilotBadge.textContent = 'LLM BYOK';
      dom.dockCopilotBadge.className = 'dock-badge warn';
    } else {
      dom.dockCopilotBadge.textContent = 'BUILT-IN';
      dom.dockCopilotBadge.className = 'dock-badge ok';
    }
  };
  dom.copilotMode.addEventListener('change', updateCopilotBadge);

  // Auto-detect local Codex CLI via /api/health so logged-in users get full free-form NL immediately
  fetch('/api/health').then(r => r.json()).then(h => {
    if (h && h.codex_cli_available) {
      dom.copilotMode.value = 'codex_cli';
      updateCopilotBadge();
      appendCopilotLog('[CODEX CLI DETECTED] Ready for free-form natural language optical design (Korean/English, zero API key needed).', 'ok');
    } else {
      updateCopilotBadge();
    }
  }).catch(() => updateCopilotBadge());

  dom.btnRunCopilot.addEventListener('click', () => runCopilotCommand(null));
  dom.copilotPrompt.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      runCopilotCommand(null);
    }
  });
  document.querySelectorAll('.cp-chip').forEach(chip => {
    chip.addEventListener('click', () => runCopilotCommand(chip.dataset.cmd || ''));
  });

  bindCanvasEvents();
  bindKeyboardShortcuts();

  window.addEventListener('resize', () => {
    renderAll();
    renderProfileChart();
    if (STATE.dockTab === 'tolerance') renderTolerancePanels();
    if (STATE.dockTab === 'beamcmp') renderBeamComparePanels();
  });

  renderInspector();
  loadPresetsFromServer();
  startLiveSyncPoller();
}

document.addEventListener('DOMContentLoaded', init);
