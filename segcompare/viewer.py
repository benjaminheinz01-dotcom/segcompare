"""Interactive 3D view of the deviation maps: one self-contained HTML file.

Everything (three.js, the meshes, the metrics) is embedded, so the file opens
with a double click, works offline and can be passed on as a single file.

Usage:  python -m segcompare.viewer ergebnisse/B_mit_S1
        (folder with abweichungskarten/ and, optionally, ergebnisse.csv)
"""
import base64
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .compare import DEVIATION_RANGE_MM, _slug

VENDOR = Path(__file__).parent / "vendor"
MAX_FACES = 40_000        # per mesh; keeps the file small and the browser fast
DISPLAY_SMOOTHING = 25    # extra Taubin iterations for the 3D view (not for the metrics)
CSV_KEYS = ["Dice", "Oberflächen-Dice", "HD95 (mm)", "ASSD (mm)", "Volumendifferenz (%)"]


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _read_deviation(path: Path):
    """Vertices, faces and the per-vertex signed distance (mm) of one PLY."""
    mesh = trimesh.load(str(path), process=False)
    raw = mesh.metadata.get("_ply_raw", {}).get("vertex", {}).get("data")
    if raw is None or "abweichung_mm" not in raw.dtype.names:
        raise ValueError(f"{path.name}: keine Abweichungswerte (abweichung_mm) in der Datei")
    return mesh, np.asarray(raw["abweichung_mm"], dtype=np.float32)


def encode_mesh(path: Path, max_faces: int = MAX_FACES) -> Dict[str, object]:
    """Decimate one deviation map and pack it compactly for the browser.

    Positions are quantised to 16 bit inside the bounding box (< 0.01 mm
    error for a pelvis), distances to 1/100 mm. After decimation each new
    vertex takes the distance of the nearest original vertex.
    """
    mesh, dist = _read_deviation(path)
    # Statistics on the full-resolution surface, area weighted.
    vertex_area = np.zeros(len(mesh.vertices))
    np.add.at(vertex_area, mesh.faces.ravel(), np.repeat(mesh.area_faces / 3, 3))
    w = vertex_area / vertex_area.sum()
    stats = {
        "mean": float((dist * w).sum()),
        "within1": float(w[np.abs(dist) <= 1.0].sum()),
        "larger": float(w[dist > 1.0].sum()),
        "smaller": float(w[dist < -1.0].sum()),
    }

    # Display only: extra smoothing hides the voxel "staircase" of thick CT
    # slices. Vertex order is unchanged, so every distance stays with its vertex.
    trimesh.smoothing.filter_taubin(mesh, iterations=DISPLAY_SMOOTHING)
    dist = _smooth_values(mesh, dist, DISPLAY_SMOOTHING)
    small = mesh
    if len(mesh.faces) > max_faces:
        small = mesh.simplify_quadric_decimation(face_count=max_faces)
        _, nearest = cKDTree(mesh.vertices).query(small.vertices)
        dist = dist[nearest]

    lo = small.vertices.min(axis=0)
    span = np.maximum(small.vertices.max(axis=0) - lo, 1e-6)
    pos = np.round((small.vertices - lo) / span * 65535).astype(np.uint16)
    faces = small.faces.astype(np.uint16 if len(small.vertices) < 65536 else np.uint32)
    return {
        "pos": _b64(pos), "lo": lo.tolist(), "span": span.tolist(),
        "faces": _b64(faces), "faces32": faces.dtype == np.uint32,
        "dist": _b64(np.clip(np.round(dist * 100), -32767, 32767).astype(np.int16)),
        "stats": stats,
    }


def _smooth_values(mesh: trimesh.Trimesh, values: np.ndarray, iterations: int) -> np.ndarray:
    """Average each vertex value with its neighbours (display only).

    Both surfaces come from voxels, so the raw distances jump by up to half a
    voxel between neighbouring vertices; that shows up as colour stripes.
    """
    adj = (mesh.edges_sparse + mesh.edges_sparse.T).astype(bool).astype(np.float32)
    degree = np.asarray(adj.sum(axis=1)).ravel() + 1
    v = values.astype(np.float64)
    for _ in range(iterations):
        v = (adj @ v + v) / degree
    return v.astype(np.float32)


def read_metrics(csv_path: Path) -> Dict[str, Dict[str, str]]:
    """'002_kreuzbein' -> {'Dice': '0,948', ...} from ergebnisse.csv (if present)."""
    if not csv_path.exists():
        return {}
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        return {f"{r['Fall']}_{_slug(r['Struktur'])}": {k: r.get(k, "") for k in CSV_KEYS + ["Struktur"]}
                for r in csv.DictReader(f, delimiter=";")}


def write_viewer(maps_dir: Path, target: Path, title: str = "Abweichungskarten",
                 metrics_csv: Optional[Path] = None, progress=print) -> Path:
    plys = sorted(maps_dir.glob("*_abweichung.ply"))
    if not plys:
        raise FileNotFoundError(f"Keine Abweichungskarten (*_abweichung.ply) in {maps_dir}")
    metrics = read_metrics(metrics_csv) if metrics_csv else {}
    items: List[Dict[str, object]] = []
    for i, ply in enumerate(plys, 1):
        progress(f"3D-Ansicht: [{i}/{len(plys)}] {ply.name}")
        key = ply.name[: -len("_abweichung.ply")]
        case, slug = key.split("_", 1)
        m = metrics.get(key, {})
        items.append({"case": case, "structure": m.get("Struktur") or slug.replace("-", " ").title(),
                      "metrics": {k: m[k] for k in CSV_KEYS if m.get(k)}, **encode_mesh(ply)})

    three = base64.b64encode((VENDOR / "three.module.js").read_bytes()).decode("ascii")
    orbit = base64.b64encode((VENDOR / "OrbitControls.js").read_bytes()).decode("ascii")
    html = (TEMPLATE
            .replace("__TITLE__", title)
            .replace("__THREE__", three)
            .replace("__ORBIT__", orbit)
            .replace("__RANGE__", str(DEVIATION_RANGE_MM))
            .replace("__DATA__", json.dumps(items, ensure_ascii=False)))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


TEMPLATE = r"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#f6f7f9; --panel:#fff; --text:#1d2330; --muted:#5d6678; --line:#dfe3ea; --accent:#3168bd; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color:var(--text); background:var(--bg);
         display:grid; grid-template-columns:300px 1fr; height:100vh; overflow:hidden; }
  aside { background:var(--panel); border-right:1px solid var(--line); padding:16px; overflow:auto; }
  h1 { font-size:16px; margin:0 0 4px; }
  .sub { color:var(--muted); font-size:12px; margin-bottom:14px; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  select { width:100%; padding:6px 8px; border:1px solid var(--line); border-radius:6px; font:inherit; background:#fff; }
  .views { display:grid; grid-template-columns:repeat(3,1fr); gap:4px; margin-top:4px; }
  button { padding:5px 0; border:1px solid var(--line); background:#fff; border-radius:6px; font:inherit; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--accent); color:var(--accent); }
  table { width:100%; border-collapse:collapse; margin-top:6px; font-size:13px; }
  td { padding:3px 0; border-bottom:1px solid var(--line); }
  td:last-child { text-align:right; font-variant-numeric:tabular-nums; }
  .bar { height:10px; border-radius:5px; overflow:hidden; display:flex; margin:6px 0 2px; }
  .legend { height:12px; border-radius:6px; background:linear-gradient(90deg,#3168bd,#f5f5f5,#d73027); margin-top:6px; }
  .ticks { display:flex; justify-content:space-between; font-size:11px; color:var(--muted); }
  .hint { font-size:12px; color:var(--muted); margin-top:14px; }
  main { position:relative; }
  canvas { display:block; width:100%; height:100%; }
  #probe { position:absolute; pointer-events:none; background:rgba(29,35,48,.88); color:#fff; padding:3px 7px; border-radius:5px;
           font-size:12px; display:none; white-space:nowrap; transform:translate(12px,-50%); }
  @media (max-width: 900px) {
    body { grid-template-columns:1fr; grid-template-rows:60vh auto; height:auto; overflow:auto; }
    main { order:-1; height:60vh; } aside { border-right:0; border-top:1px solid var(--line); }
  }
  #error { position:absolute; inset:0; display:none; place-items:center; padding:40px; text-align:center; color:#a33; }
</style>
<script type="importmap">
{ "imports": { "three": "data:text/javascript;base64,__THREE__",
               "orbit": "data:text/javascript;base64,__ORBIT__" } }
</script>
</head><body>
<aside>
  <h1>__TITLE__</h1>
  <div class="sub">Oberfläche der KI-Segmentierung, eingefärbt nach ihrem Abstand zur händischen.</div>
  <label for="case">Fall</label><select id="case"></select>
  <label for="structure">Struktur</label><select id="structure"></select>

  <label>Ansicht</label>
  <div class="views">
    <button data-view="front">vorne</button><button data-view="back">hinten</button><button data-view="top">oben</button>
    <button data-view="right">rechts</button><button data-view="left">links</button><button data-view="bottom">unten</button>
  </div>

  <label for="range">Farbskala: ± <span id="rangeVal"></span> mm</label>
  <input id="range" type="range" min="0.5" max="5" step="0.5" style="width:100%">
  <div class="legend"></div>
  <div class="ticks"><span id="tLo"></span><span>0 · deckungsgleich</span><span id="tHi"></span></div>
  <div class="ticks"><span>KI zu klein</span><span>KI zu groß</span></div>

  <label>Oberfläche (volle Auflösung)</label>
  <div class="bar" id="bar"></div>
  <table id="surface"></table>

  <label>Messwerte aus ergebnisse.csv</label>
  <table id="metrics"></table>

  <div class="hint">Ziehen = drehen · Rechtsklick-ziehen = verschieben · Scrollen = zoomen.<br>
  Maus über die Oberfläche halten zeigt den Abstand an dieser Stelle.</div>
</aside>
<main><canvas id="c"></canvas><div id="probe"></div><div id="error">Die 3D-Ansicht konnte nicht starten (WebGL oder Import Maps fehlen). Bitte in einem aktuellen Chrome, Safari oder Firefox öffnen.</div></main>

<script>window.addEventListener("error", () => { document.getElementById("error").style.display = "grid"; });</script>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "orbit";

const DATA = __DATA__;
const fmt = (v, d = 1) => v.toLocaleString("de-DE", { minimumFractionDigits: d, maximumFractionDigits: d });
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;

const canvas = document.getElementById("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
const scene = new THREE.Scene();
scene.background = new THREE.Color("#eef0f4");
const camera = new THREE.PerspectiveCamera(35, 1, 1, 5000);
camera.up.set(0, 0, 1);                                   // CT: z axis = head direction
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x666b75, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
camera.add(sun); sun.position.set(0.4, 0.6, 1); scene.add(camera);

const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.65, metalness: 0, side: THREE.DoubleSide });
let mesh = null, current = null, radius = 100;
let range = __RANGE__;

const BLUE = [49/255, 104/255, 189/255], WHITE = [245/255, 245/255, 245/255], RED = [215/255, 48/255, 39/255];
function colorise() {
  if (!mesh) return;
  const d = mesh.userData.dist, col = mesh.geometry.attributes.color;
  for (let i = 0; i < d.length; i++) {
    const t = Math.max(-1, Math.min(1, d[i] / 100 / range)), to = t > 0 ? RED : BLUE, a = Math.abs(t);
    col.setXYZ(i, WHITE[0] + (to[0] - WHITE[0]) * a, WHITE[1] + (to[1] - WHITE[1]) * a, WHITE[2] + (to[2] - WHITE[2]) * a);
  }
  col.needsUpdate = true;
  document.getElementById("rangeVal").textContent = fmt(range);
  document.getElementById("tLo").textContent = "−" + fmt(range);
  document.getElementById("tHi").textContent = "+" + fmt(range);
}

function build(item) {
  const q = new Uint16Array(bytes(item.pos)), pos = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) pos[i] = item.lo[i % 3] + q[i] / 65535 * item.span[i % 3];
  const idx = item.faces32 ? new Uint32Array(bytes(item.faces)) : new Uint16Array(bytes(item.faces));
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(pos.length), 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  g.computeBoundingSphere();
  const m = new THREE.Mesh(g, material);
  m.userData.dist = new Int16Array(bytes(item.dist));
  return m;
}

function show(item) {
  if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
  current = item;
  mesh = build(item);
  scene.add(mesh);
  colorise();
  const s = mesh.geometry.boundingSphere;
  radius = s.radius;
  controls.target.copy(s.center);
  setView(document.body.dataset.view || "front");
  info(item);
}

const DIRS = { front: [0, -1, 0], back: [0, 1, 0], left: [1, 0, 0], right: [-1, 0, 0], top: [0, 0, 1], bottom: [0, 0, -1] };
function setView(name) {
  document.body.dataset.view = name;
  const d = new THREE.Vector3(...DIRS[name]);
  if (name === "top" || name === "bottom") camera.up.set(0, -1, 0);   // belly side at the top of the screen
  else camera.up.set(0, 0, 1);
  // Distance at which the bounding sphere fits the narrower side of the window.
  const vfov = THREE.MathUtils.degToRad(camera.fov), hfov = 2 * Math.atan(Math.tan(vfov / 2) * camera.aspect);
  camera.position.copy(controls.target).addScaledVector(d, 1.1 * radius / Math.sin(Math.min(vfov, hfov) / 2));
  camera.near = radius / 50; camera.far = radius * 20; camera.updateProjectionMatrix();
  controls.update();
}

function info(item) {
  const s = item.stats;
  document.getElementById("bar").innerHTML =
    `<div style="width:${s.smaller*100}%;background:#3168bd"></div><div style="width:${s.within1*100}%;background:#c9ced8"></div><div style="width:${s.larger*100}%;background:#d73027"></div>`;
  document.getElementById("surface").innerHTML = [
    ["innerhalb ± 1 mm", fmt(s.within1 * 100) + " %"],
    ["KI > 1 mm zu groß (rot)", fmt(s.larger * 100) + " %"],
    ["KI > 1 mm zu klein (blau)", fmt(s.smaller * 100) + " %"],
    ["mittlere Abweichung", (s.mean > 0 ? "+" : "") + fmt(s.mean, 2) + " mm"],
  ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  const m = Object.entries(item.metrics);
  document.getElementById("metrics").innerHTML = m.length
    ? m.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")
    : `<tr><td>keine ergebnisse.csv gefunden</td><td></td></tr>`;
}

// --- selection -------------------------------------------------------------
const caseSel = document.getElementById("case"), structSel = document.getElementById("structure");
const cases = [...new Set(DATA.map(d => d.case))];
const structures = [...new Set(DATA.map(d => d.structure))];
caseSel.innerHTML = cases.map(c => `<option>${c}</option>`).join("");
structSel.innerHTML = structures.map(s => `<option>${s}</option>`).join("");
function pick() {
  const item = DATA.find(d => d.case === caseSel.value && d.structure === structSel.value);
  if (item) show(item);
}
caseSel.onchange = structSel.onchange = pick;
document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => setView(b.dataset.view));
const rangeInput = document.getElementById("range");
rangeInput.value = range;
rangeInput.oninput = () => { range = parseFloat(rangeInput.value); colorise(); };

// --- distance under the pointer ---------------------------------------------
const ray = new THREE.Raycaster(), ptr = new THREE.Vector2(), probe = document.getElementById("probe");
canvas.addEventListener("pointermove", e => {
  if (!mesh || e.buttons) { probe.style.display = "none"; return; }
  const r = canvas.getBoundingClientRect();
  ptr.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
  ray.setFromCamera(ptr, camera);
  const hit = ray.intersectObject(mesh)[0];
  if (!hit) { probe.style.display = "none"; return; }
  const d = mesh.userData.dist, f = hit.face, b = hit.barycoord
    || THREE.Triangle.getBarycoord(hit.point, ...[f.a, f.b, f.c].map(i => new THREE.Vector3().fromBufferAttribute(mesh.geometry.attributes.position, i)), new THREE.Vector3());
  const mm = (d[f.a] * b.x + d[f.b] * b.y + d[f.c] * b.z) / 100;
  probe.textContent = `${mm > 0 ? "+" : ""}${fmt(mm, 2)} mm · ${mm > 0.05 ? "KI zu groß" : mm < -0.05 ? "KI zu klein" : "deckungsgleich"}`;
  probe.style.left = (e.clientX - r.left) + "px";
  probe.style.top = (e.clientY - r.top) + "px";
  probe.style.display = "block";
});
canvas.addEventListener("pointerleave", () => probe.style.display = "none");

function resize() {
  const w = canvas.parentElement.clientWidth, h = canvas.parentElement.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  if (mesh) setView(document.body.dataset.view || "front");
}
window.addEventListener("resize", resize);
resize();
pick();
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script>
</body></html>
"""


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Aufruf: python -m segcompare.viewer <Ergebnisordner>", file=sys.stderr)
        return 2
    out = Path(args[0])
    maps = out / "abweichungskarten" if (out / "abweichungskarten").is_dir() else out
    try:
        target = write_viewer(maps, out / "ansicht_3d.html", f"Abweichungskarten – {out.name}", out / "ergebnisse.csv")
    except (FileNotFoundError, ValueError) as e:
        print(f"{e}\n(Abweichungskarten entstehen beim Vergleich mit --maps.)", file=sys.stderr)
        return 2
    print(f"3D-Ansicht: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
