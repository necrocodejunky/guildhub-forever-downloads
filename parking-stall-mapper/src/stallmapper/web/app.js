// stallmapper lot viewer: Three.js scene from lot_scene.json with stall picking, stall-type
// tagging and a parker inspector. Scene coordinates are metres: +x east, +y north.
// Three.js is y-up, so a scene point (x, y) is placed at (x, height, -y).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const TYPE_ORDER = ['standard', 'visitor', 'ev', 'event', 'reserved'];
const DEFAULT_TYPES = {
  standard: { label: 'Standard', color: '#9aa5b1' },
  visitor: { label: 'Visitor', color: '#3b82f6' },
  ev: { label: 'EV', color: '#22c55e' },
  event: { label: 'Event', color: '#a855f7' },
  reserved: { label: 'Reserved', color: '#f59e0b' },
};
const PARKER_FIELDS = ['name', 'plate', 'unit_or_pass', 'category', 'since', 'until'];
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- state
const state = {
  scene: null,          // parsed lot_scene.json (mutated in place by edits)
  baseUrl: './',
  storageKey: null,
  selected: null,       // stall_id
  hovered: null,
  hiddenTypes: new Set(),
  colorBy: 'type',
  highlightReview: false,
};

// ---------------------------------------------------------------- three.js setup
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene3 = new THREE.Scene();
scene3.background = new THREE.Color(0x0f1419);
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 5000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.48;
scene3.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(-60, 120, 40);
scene3.add(sun);

const groundGroup = new THREE.Group();
const stallGroup = new THREE.Group();
const carGroup = new THREE.Group();
const markerGroup = new THREE.Group();
scene3.add(groundGroup, stallGroup, carGroup, markerGroup);

const stallMeshes = new Map(); // stall_id -> { fill, outline, car, marker, stall }
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let pointerDown = null;

const toV3 = (x, y, h = 0) => new THREE.Vector3(x, h, -y);

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

// ---------------------------------------------------------------- loading
async function loadFromUrl(url) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  const json = await res.json();
  state.baseUrl = new URL('.', new URL(url, location.href)).href;
  setScene(json);
}

function setScene(json) {
  if (!Array.isArray(json.stalls)) throw new Error('Not a lot_scene.json (no stalls[])');
  state.scene = json;
  state.scene.stall_types = { ...DEFAULT_TYPES, ...(json.stall_types || {}) };
  state.storageKey = `stallmapper:${json.address || ''}:${json.generated_at || ''}:${json.stalls.length}`;
  applySavedEdits();
  buildWorld();
  renderLegend();
  renderSummary();
  $('lot-title').textContent = json.address || 'Parking lot';
  const g = json.geocode || {};
  $('lot-sub').textContent = [g.display_name, json.crs, `${json.stalls.length} stalls`].filter(Boolean).join(' · ');
  const im = json.imagery || {};
  $('attribution').textContent = im.source
    ? `Imagery: ${im.source}${im.attribution ? ' – ' + im.attribution : ''}` +
      (im.gsd_effective_m ? ` · ${(im.gsd_effective_m * 100).toFixed(1)} cm/px` : '') +
      (im.gsd_ok === false ? ' ⚠ coarser than 15 cm/px' : '')
    : '';
  $('status').textContent = 'Click a stall to inspect · drag to orbit · right-drag to pan · scroll to zoom';
  selectStall(null);
}

// Edits are stored per scene in localStorage so a page reload keeps the live state.
function editsSnapshot() {
  const out = {};
  for (const s of state.scene.stalls) {
    out[s.stall_id] = { stall_type: s.stall_type, parker: s.parker, is_occupied: s.is_occupied };
  }
  return out;
}
function saveEdits() {
  try { localStorage.setItem(state.storageKey, JSON.stringify(editsSnapshot())); } catch { /* private mode */ }
}
function applySavedEdits() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(state.storageKey) || 'null'); } catch { saved = null; }
  state.original = JSON.parse(JSON.stringify(editsSnapshot()));
  if (!saved) return;
  for (const s of state.scene.stalls) {
    const e = saved[s.stall_id];
    if (e) Object.assign(s, e);
  }
}

// ---------------------------------------------------------------- world building
function disposeGroup(g) {
  for (const o of [...g.children]) {
    o.traverse((c) => {
      c.geometry?.dispose();
      if (c.material) (Array.isArray(c.material) ? c.material : [c.material]).forEach((m) => { m.map?.dispose(); m.dispose(); });
    });
    g.remove(o);
  }
}

function buildWorld() {
  [groundGroup, stallGroup, carGroup, markerGroup].forEach(disposeGroup);
  stallMeshes.clear();
  const sc = state.scene;

  // Extent of everything, for the ground plane and camera framing.
  const box = new THREE.Box2();
  for (const s of sc.stalls) for (const [x, y] of s.polygon_local) box.expandByPoint(new THREE.Vector2(x, y));
  for (const l of sc.lots || []) for (const ring of l.polygons_local || []) for (const [x, y] of ring) box.expandByPoint(new THREE.Vector2(x, y));
  if (box.isEmpty()) box.set(new THREE.Vector2(-30, -30), new THREE.Vector2(30, 30));

  // Ground: orthophoto if exported, otherwise neutral asphalt plane.
  const gb = sc.ground?.bounds_local || [box.min.x - 20, box.min.y - 20, box.max.x + 20, box.max.y + 20];
  const gw = gb[2] - gb[0], gh = gb[3] - gb[1];
  const groundMat = new THREE.MeshStandardMaterial({ color: 0x3a4350, roughness: 1 });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(gw, gh), groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.position.copy(toV3((gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2, 0));
  groundGroup.add(ground);
  if (sc.ground?.image) {
    new THREE.TextureLoader().load(new URL(sc.ground.image, state.baseUrl).href, (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
      groundMat.map = tex; groundMat.color.set(0xffffff); groundMat.needsUpdate = true;
    }, undefined, () => console.warn('ground image not found'));
  }

  // Lot outlines.
  for (const l of sc.lots || []) {
    for (const ring of l.polygons_local || []) {
      const pts = ring.map(([x, y]) => toV3(x, y, 0.03));
      const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: l.needs_review ? 0xef4444 : 0x60a5fa }));
      groundGroup.add(line);
    }
  }

  const carGeo = new THREE.BoxGeometry(4.4, 1.35, 1.8);
  const cabinGeo = new THREE.BoxGeometry(2.2, 0.55, 1.6);
  for (const s of sc.stalls) {
    const shape = new THREE.Shape(s.polygon_local.map(([x, y]) => new THREE.Vector2(x, y)));
    const geo = new THREE.ShapeGeometry(shape);
    geo.rotateX(-Math.PI / 2); // (x, y) -> (x, 0, -y)
    const fill = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      color: 0xffffff, transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide,
    }));
    fill.position.y = 0.05;
    fill.userData.stallId = s.stall_id;
    fill.renderOrder = 1;
    stallGroup.add(fill);

    const outline = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(s.polygon_local.map(([x, y]) => toV3(x, y, 0.07))),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 }));
    stallGroup.add(outline);

    // Vehicle proxy aligned with the stall's depth axis (polygon edge 0 -> 3).
    const p = s.polygon_local;
    const dx = p[3][0] - p[0][0], dy = p[3][1] - p[0][1];
    const car = new THREE.Group();
    const body = new THREE.Mesh(carGeo, new THREE.MeshStandardMaterial({ color: 0x4b5563, roughness: 0.5, metalness: 0.3 }));
    body.position.y = 0.75;
    const cabin = new THREE.Mesh(cabinGeo, new THREE.MeshStandardMaterial({ color: 0x1f2937, roughness: 0.3 }));
    cabin.position.set(-0.2, 1.7, 0);
    car.add(body, cabin);
    car.position.copy(toV3(s.center_x, s.center_y, 0));
    car.rotation.y = Math.atan2(dy, dx);
    car.userData.stallId = s.stall_id;
    carGroup.add(car);

    // Floating marker for stalls that need QA review.
    const marker = new THREE.Mesh(new THREE.OctahedronGeometry(0.35),
      new THREE.MeshBasicMaterial({ color: 0xef4444 }));
    marker.position.copy(toV3(s.center_x, s.center_y, 2.6));
    markerGroup.add(marker);

    stallMeshes.set(s.stall_id, { fill, outline, car, marker, stall: s });
  }
  refreshAll();
  frameCamera(box);
}

function frameCamera(box) {
  const c = new THREE.Vector2(); box.getCenter(c);
  const size = new THREE.Vector2(); box.getSize(size);
  const r = Math.max(size.x, size.y, 20);
  controls.target.copy(toV3(c.x, c.y, 0));
  camera.position.copy(toV3(c.x, c.y - r * 0.75, r * 0.85));
  camera.near = 0.1; camera.far = r * 20; camera.updateProjectionMatrix();
  controls.update();
}

// ---------------------------------------------------------------- styling
function confColor(c) {
  // red (<0.85) -> amber -> green (>=0.95)
  if (c < 0.85) return new THREE.Color('#ef4444');
  if (c < 0.95) return new THREE.Color('#f59e0b');
  return new THREE.Color('#22c55e');
}
function stallColor(s) {
  if (state.colorBy === 'occupancy') return new THREE.Color(s.is_occupied ? '#ef4444' : '#22c55e');
  if (state.colorBy === 'confidence') return confColor(s.confidence);
  return new THREE.Color((state.scene.stall_types[s.stall_type] || DEFAULT_TYPES.standard).color);
}

function refreshStall(id) {
  const m = stallMeshes.get(id);
  if (!m) return;
  const s = m.stall;
  const visible = !state.hiddenTypes.has(s.stall_type);
  const col = stallColor(s);
  const isSel = state.selected === id, isHov = state.hovered === id;
  m.fill.visible = m.outline.visible = visible;
  m.fill.material.color.copy(col);
  m.fill.material.opacity = isSel ? 0.85 : isHov ? 0.75 : (s.is_occupied ? 0.4 : 0.55);
  m.outline.material.color.set(isSel ? 0xffffff : s.needs_review && state.highlightReview ? 0xef4444 : col.clone().lerp(new THREE.Color(0xffffff), 0.5));
  m.fill.position.y = isSel ? 0.09 : 0.05;
  m.car.visible = visible && s.is_occupied && $('opt-cars').checked;
  m.car.children[0].material.color.set(s.parker ? 0x2563eb : 0x6b7280);
  m.marker.visible = visible && state.highlightReview && s.needs_review;
}
function refreshAll() { for (const id of stallMeshes.keys()) refreshStall(id); }

// ---------------------------------------------------------------- picking
function pick(ev) {
  const r = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - r.left) / r.width) * 2 - 1;
  pointer.y = -((ev.clientY - r.top) / r.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const targets = [...stallMeshes.values()].filter((m) => m.fill.visible).map((m) => m.fill);
  const cars = [...stallMeshes.values()].filter((m) => m.car.visible).flatMap((m) => m.car.children);
  const hit = raycaster.intersectObjects([...targets, ...cars], false)[0];
  if (!hit) return null;
  let o = hit.object;
  while (o && !o.userData.stallId) o = o.parent;
  return o ? o.userData.stallId : null;
}

canvas.addEventListener('pointermove', (ev) => {
  if (!state.scene) return;
  const id = pick(ev);
  if (id !== state.hovered) {
    const prev = state.hovered;
    state.hovered = id;
    if (prev) refreshStall(prev);
    if (id) refreshStall(id);
    canvas.style.cursor = id ? 'pointer' : '';
  }
  const tip = $('tooltip');
  if (id) {
    const s = stallMeshes.get(id).stall;
    tip.textContent = `${s.stall_id} · ${state.scene.stall_types[s.stall_type]?.label || s.stall_type} · ` +
      (s.parker ? s.parker.name : s.is_occupied ? 'occupied' : 'available');
    tip.style.left = `${ev.clientX}px`; tip.style.top = `${ev.clientY}px`;
    tip.classList.remove('hidden');
  } else tip.classList.add('hidden');
});
canvas.addEventListener('pointerdown', (ev) => { pointerDown = [ev.clientX, ev.clientY]; });
canvas.addEventListener('pointerup', (ev) => {
  if (!state.scene || !pointerDown) return;
  const moved = Math.hypot(ev.clientX - pointerDown[0], ev.clientY - pointerDown[1]);
  pointerDown = null;
  if (moved > 5) return; // it was an orbit drag, not a click
  selectStall(pick(ev));
});
window.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') selectStall(null); });

// ---------------------------------------------------------------- panel
function selectStall(id) {
  const prev = state.selected;
  state.selected = id;
  if (prev) refreshStall(prev);
  if (id) refreshStall(id);
  renderPanel();
}

function fmtTime(v) {
  if (!v) return '—';
  const d = new Date(v);
  return isNaN(d) ? String(v) : d.toLocaleString();
}
function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function renderPanel() {
  const panel = $('panel');
  const m = state.selected && stallMeshes.get(state.selected);
  if (!m) { panel.classList.add('hidden'); return; }
  const s = m.stall;
  const t = state.scene.stall_types[s.stall_type] || DEFAULT_TYPES.standard;
  panel.classList.remove('hidden');
  $('p-id').textContent = s.stall_id;
  $('p-sub').textContent = `${s.width.toFixed(2)} m × ${s.depth.toFixed(2)} m · ${s.layout_angle_deg === 0 ? 'parallel' : s.layout_angle_deg + '°'} · row ${s.row}`;
  const badge = $('p-type');
  badge.textContent = t.label; badge.style.background = t.color;
  $('p-occ').innerHTML = s.is_occupied ? '<span style="color:#ef4444">Occupied</span>' : '<span class="available">Available</span>';
  $('p-conf').textContent = s.confidence.toFixed(2);
  const bar = $('p-conf-bar');
  bar.style.width = `${Math.round(s.confidence * 100)}%`;
  bar.style.background = `#${confColor(s.confidence).getHexString()}`;
  $('p-status').textContent = `${s.status}${s.verified ? ' · verified' : ''}${s.needs_review ? ' · needs review' : ''}`;
  $('p-flags').textContent = s.flags?.length ? s.flags.join(', ') : '—';

  const pk = s.parker;
  $('p-parker').innerHTML = pk
    ? `<div class="parker-card"><div class="name">${esc(pk.name)}</div><div class="parker-grid">
         <span>Plate</span><span>${esc(pk.plate) || '—'}</span>
         <span>Unit/pass</span><span>${esc(pk.unit_or_pass) || '—'}</span>
         <span>Category</span><span>${esc(pk.category) || '—'}</span>
         <span>Since</span><span>${esc(fmtTime(pk.since))}</span>
         <span>Until</span><span>${esc(fmtTime(pk.until))}</span></div></div>`
    : `<div class="parker-card"><span class="available">Available</span>${s.is_occupied ? ' <span class="muted small">(a vehicle was detected; no parker on record)</span>' : ''}</div>`;

  const tb = $('p-types');
  tb.innerHTML = '';
  for (const key of TYPE_ORDER) {
    const tt = state.scene.stall_types[key];
    const b = document.createElement('button');
    b.textContent = tt.label;
    b.style.color = tt.color;
    b.dataset.type = key;
    if (key === s.stall_type) b.classList.add('active');
    b.addEventListener('click', () => updateStall(s.stall_id, { stall_type: key }));
    tb.appendChild(b);
  }
  const f = $('p-form');
  f.reset();
  if (pk) {
    for (const k of PARKER_FIELDS) {
      if (f.elements[k] && pk[k]) f.elements[k].value = String(pk[k]).slice(0, 16);
    }
  } else {
    const byType = { visitor: 'visitor', event: 'event', ev: 'ev' };
    f.elements.category.value = byType[s.stall_type] || 'resident';
  }
}

function updateStall(id, patch) {
  const m = stallMeshes.get(id);
  if (!m) return;
  Object.assign(m.stall, patch);
  $('tooltip').classList.add('hidden');
  saveEdits();
  refreshStall(id);
  renderPanel();
  renderLegend();
  renderSummary();
}

$('p-form').addEventListener('submit', (ev) => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  const parker = {};
  for (const k of PARKER_FIELDS) parker[k] = (fd.get(k) || '').toString().trim() || null;
  if (!parker.since) parker.since = new Date().toISOString().slice(0, 19);
  updateStall(state.selected, { parker, is_occupied: true });
});
$('p-clear').addEventListener('click', () => updateStall(state.selected, { parker: null, is_occupied: false }));
$('p-toggle-occ').addEventListener('click', () => {
  const s = stallMeshes.get(state.selected)?.stall;
  if (s) updateStall(s.stall_id, { is_occupied: !s.is_occupied });
});
$('p-close').addEventListener('click', () => selectStall(null));

// ---------------------------------------------------------------- legend / summary / toolbar
function renderLegend() {
  const el = $('legend-types');
  el.innerHTML = '';
  const counts = {};
  for (const s of state.scene.stalls) counts[s.stall_type] = (counts[s.stall_type] || 0) + 1;
  for (const key of TYPE_ORDER) {
    const t = state.scene.stall_types[key];
    const item = document.createElement('div');
    item.className = 'legend-item' + (state.hiddenTypes.has(key) ? ' off' : '');
    item.title = 'Click to show/hide';
    item.innerHTML = `<span class="swatch" style="background:${t.color}"></span>${esc(t.label)}<span class="count">${counts[key] || 0}</span>`;
    item.addEventListener('click', () => {
      state.hiddenTypes.has(key) ? state.hiddenTypes.delete(key) : state.hiddenTypes.add(key);
      renderLegend(); refreshAll();
    });
    el.appendChild(item);
  }
}
function renderSummary() {
  const st = state.scene.stalls;
  const occ = st.filter((s) => s.is_occupied).length;
  const rev = st.filter((s) => s.needs_review).length;
  const mean = st.reduce((a, s) => a + s.confidence, 0) / Math.max(st.length, 1);
  $('summary').innerHTML = [
    `${st.length} stalls`, `${occ} occupied`, `${st.length - occ} available`,
    `${rev} need review`, `mean conf ${mean.toFixed(2)}`,
  ].map((t) => `<span class="chip">${t}</span>`).join('');
}

$('opt-review').addEventListener('change', (e) => { state.highlightReview = e.target.checked; refreshAll(); });
$('opt-cars').addEventListener('change', refreshAll);
$('opt-ground').addEventListener('change', (e) => { groundGroup.children[0] && (groundGroup.children[0].visible = e.target.checked); });
$('opt-color').addEventListener('change', (e) => { state.colorBy = e.target.value; refreshAll(); });
$('btn-export').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(state.scene, null, 1)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'lot_scene.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
$('btn-reset').addEventListener('click', () => {
  if (!confirm('Discard all local stall-type and parker edits?')) return;
  try { localStorage.removeItem(state.storageKey); } catch { /* ignore */ }
  for (const s of state.scene.stalls) Object.assign(s, state.original[s.stall_id]);
  refreshAll(); renderLegend(); renderSummary(); renderPanel();
});
$('file-input').addEventListener('change', async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  try { setScene(JSON.parse(await f.text())); } catch (err) { $('status').textContent = `Could not open: ${err.message}`; }
});

// ---------------------------------------------------------------- go
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  const t = performance.now() / 1000;
  for (const m of markerGroup.children) { m.rotation.y = t * 1.5; }
  renderer.render(scene3, camera);
}
resize();
animate();

const sceneUrl = new URLSearchParams(location.search).get('scene') || 'lot_scene.json';
loadFromUrl(sceneUrl).catch((err) => {
  $('status').textContent = `Could not load ${sceneUrl} (${err.message}). ` +
    'Serve this folder over http (python build_lot.py --serve-only ...) or use "Open JSON".';
});

// Small API for host web apps / live occupancy feeds.
window.lotViewer = {
  get scene() { return state.scene; },
  select: selectStall,
  update: updateStall,
  setOccupied: (id, occ) => updateStall(id, { is_occupied: !!occ }),
};
