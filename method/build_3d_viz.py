"""Build self-contained interactive 3D Power Grid Wavefield Visualizer HTML
from REAL ANDES trajectories (IEEE 14 Fault, IEEE 39 Fault, IBR30 Fault, IBR30 Collapse).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
E21 = Path(__file__).resolve().parent
sys.path.insert(0, str(E21))
import numpy as np
import e21_ibr30_benchmark as m


def prepare_all_four_cases() -> dict:
    # Load IEEE-14 & IEEE-39 sync cases and compute exact BB+3D-STGW for IEEE-14 standalone!
    sync = json.loads((E21 / 'results' / 'wave3d_viz_sync.json').read_text(encoding='utf-8'))
    c14 = sync['cases'][0]
    d14_root = E21.parent / 'legacy/core' / 'E20' / 'D_deep_dev'
    with np.load(d14_root / 'static_14.npz', allow_pickle=False) as z:
        st14 = {k: z[k] for k in z.files}
    with np.load(d14_root / 'events_14.npz', allow_pickle=False) as z:
        d14 = {k: z[k] for k in z.files}
    dips14 = [float(np.max(-(d14['V'][i, m.PRE:m.PRE + m.NT] - d14['V'][i, :m.PRE].mean(0)))) for i in range(len(d14['op']))]
    ev14 = int(np.argmax(dips14))
    op14 = int(d14['op'][ev14])
    src14 = int(d14['source_bus'][ev14])
    b14 = [int(b) for b in st14['bus_ids']]
    si14 = np.array([b14.index(int(b)) for b in st14['pmu']], dtype=int)
    ui14 = np.setdiff1d(np.arange(14), si14)
    rng14 = np.random.default_rng([20261202, 204041, 2, 14, ev14])
    z14 = rng14.standard_normal((4, m.PRE + m.NT, 28))[0]
    z14 = z14[m.PRE:] - z14[:m.PRE].mean(0, keepdims=True)
    v14 = d14['V'][ev14, :m.PRE + m.NT]
    a14 = np.unwrap(d14['theta'][ev14, :m.PRE + m.NT], axis=0)
    tr14 = v14[m.PRE:] - v14[:m.PRE].mean(0)
    ta14 = a14[m.PRE:] - a14[:m.PRE].mean(0)
    yv14 = tr14[:, si14] + z14[:, si14] * 0.01
    ya14 = ta14[:, si14] + z14[:, 14 + si14] * 0.003
    ext14 = E21.parent / 'legacy/core' / 'E20' / 'T4_backbone' / 'D_deep_ext'
    with np.load(ext14 / f'D_deep_hybrid_14_0_{op14}.npz', allow_pickle=False) as z:
        h14 = {k: z[k] for k in z.files}
    X14 = m.build_sync_bb_basis(h14, st14, op14, b14.index(src14))
    bb14_full, edf14 = m.linear_bb_predict(X14, si14, yv14, ya14)
    sp14 = m.StandalonePortSpace(st14, op14, src14)
    stgw14 = m.Wave3DPortSTGW(
        sp14, st14, si14, lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
        eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=edf14,
    ).predict(bb14_full[None], yv14[None], ya14[None], gate=True)[0][0]
    c14['bb'] = np.round(bb14_full[:, :14], 5).tolist()
    c14['rmse_bb'] = float(np.sqrt(np.mean((bb14_full[:, ui14] - tr14[:, ui14]) ** 2)))
    c14['new'] = np.round(stgw14, 5).tolist()
    c14['rmse_new'] = float(np.sqrt(np.mean((stgw14[:, ui14] - tr14[:, ui14]) ** 2)))

    c39 = sync['cases'][1]

    # Build both IBR30 op=0 (stable fault) and op=1 (voltage collapse) with collapse-safe 3D-STGW!
    with np.load(m.R4_STATIC_39, allow_pickle=False) as z:
        st39 = {k: z[k] for k in z.files}
    with np.load(m.IBR_DEV_FILE, allow_pickle=False) as z:
        d_ibr = {k: z[k] for k in z.files}
    hybs = {op: {k: z[k] for k in z.files} for op in (0, 1)
            for z in [np.load(m.T4_DIR / f'hybrid_39_0_{op}.npz', allow_pickle=False)]}
    bus_ids = [int(b) for b in st39['bus_ids']]
    gen_buses = [int(b) for b in st39['gen_bus']]
    si39 = np.array([bus_ids.index(int(b)) for b in st39['pmu']], dtype=int)
    ui39 = np.setdiff1d(np.arange(39), si39)
    graph39 = m.graph_operator(st39, si39)
    xy39 = m.build_spectral_2d(st39)
    edges39 = [[bus_ids.index(int(ef)), bus_ids.index(int(et))]
               for ef, et in zip(st39['edge_from'], st39['edge_to'])]

    def make_ibr_case(ev_idx: int, key: str, title_prefix: str):
        op = int(d_ibr['op'][ev_idx])
        src = int(d_ibr['source_bus'][ev_idx])
        sidx = bus_ids.index(src)
        rng = np.random.default_rng([20261203, 39, ev_idx])
        z_n = rng.standard_normal((m.PRE + m.NT, 2 * len(si39)))
        z_n = z_n[m.PRE:] - z_n[:m.PRE].mean(0, keepdims=True)
        v = d_ibr['V'][ev_idx, :m.PRE + m.NT]
        a = np.unwrap(d_ibr['theta'][ev_idx, :m.PRE + m.NT], axis=0)
        tr = v[m.PRE:] - v[:m.PRE].mean(0)
        ta = a[m.PRE:] - a[:m.PRE].mean(0)
        yv = tr[:, si39] + z_n[:, :len(si39)] * 0.01
        ya = ta[:, si39] + z_n[:, len(si39):] * 0.003
        Xbb = m.build_sync_bb_basis(hybs[op], st39, op, sidx)
        bb_full, edf = m.linear_bb_predict(Xbb, si39, yv, ya)
        bb = bb_full[:, :39]
        lse = yv @ graph39.T
        sp = m.StandalonePortSpace(st39, op, src)
        stgw = m.Wave3DPortSTGW(
            sp, st39, si39, lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=edf,
        ).predict(bb_full[None], yv[None], ya[None], gate=True)[0][0]
        dip = float(np.max(-tr))
        r5 = lambda arr: np.round(arr, 5).tolist()
        return dict(
            key=key,
            label=f'{title_prefix} (Source Bus {src}, 峰值跌落 {dip:.3f} pu)',
            n=39, nt=m.NT, bus_ids=bus_ids,
            gen_indices=[bus_ids.index(b) for b in gen_buses],
            ibr_indices=[bus_ids.index(b) for b in (32, 34, 37)],
            pmu_indices=[int(x) for x in si39],
            source_index=sidx, source_bus=src,
            xy=np.round(xy39, 4).tolist(), edges=edges39,
            peak_dip=dip,
            rmse_bb=float(np.sqrt(np.mean((bb[:, ui39] - tr[:, ui39]) ** 2))),
            rmse_lse=float(np.sqrt(np.mean((lse[:, ui39] - tr[:, ui39]) ** 2))),
            rmse_new=float(np.sqrt(np.mean((stgw[:, ui39] - tr[:, ui39]) ** 2))),
            truth=r5(tr), bb=r5(bb), lse=r5(lse), new=r5(stgw),
        )

    # Pick deepest op=0 event and a dramatic op=1 collapse event
    op0_dips = [float(np.max(-(d_ibr['V'][i, m.PRE:m.PRE+m.NT] - d_ibr['V'][i, :m.PRE].mean(0)))) for i in range(12)]
    ev_ibr0 = int(np.argmax(op0_dips))
    c_ibr0 = make_ibr_case(ev_ibr0, 'ibr39_fault', 'IEEE 39-IBR30 闭环新能源故障')
    c_ibr1 = make_ibr_case(12, 'ibr39_collapse', 'IEEE 39-IBR30 极端电压崩溃')

    return dict(cases=[c14, c39, c_ibr0, c_ibr1])


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>三维电网波浪重构可视化</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0f172a;
    --panel2: #111c33;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --good: #34d399;
    --warn: #f59e0b;
    --bad: #f43f5e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(circle at top, #0f1c34 0%, var(--bg) 60%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    min-height: 100vh;
    padding: 16px 20px 24px;
  }
  .header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 12px;
  }
  .header h1 { font-size: 1.25rem; font-weight: 700; letter-spacing: 0.3px; color: #f8fafc; }
  .header p { font-size: 0.82rem; color: var(--muted); margin-top: 3px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; }
  .tab {
    background: var(--panel); border: 1px solid var(--border); color: var(--muted);
    padding: 7px 13px; border-radius: 8px; cursor: pointer; font-size: 0.82rem; font-weight: 600;
    transition: all 0.15s;
  }
  .tab:hover { border-color: var(--accent); color: #f8fafc; }
  .tab.active { background: rgba(56,189,248,0.16); border-color: var(--accent); color: #38bdf8; }

  .metrics-bar {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .card {
    background: rgba(15, 23, 42, 0.85); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 14px;
  }
  .card .lbl { font-size: 0.74rem; color: var(--muted); }
  .card .val { font-size: 1.15rem; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .card .sub { font-size: 0.73rem; margin-top: 2px; }
  .good { color: var(--good); }
  .bad { color: var(--bad); }
  .warn { color: var(--warn); }
  .cyan { color: var(--accent); }

  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-bottom: 14px;
  }
  .btn {
    background: #1e293b; border: 1px solid #334155; color: #f8fafc;
    padding: 6px 14px; border-radius: 7px; cursor: pointer; font-size: 0.82rem; font-weight: 600;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn.primary { background: rgba(56,189,248,0.2); border-color: var(--accent); color: #38bdf8; }
  .slider-wrap { display: flex; align-items: center; gap: 10px; flex: 1; min-width: 240px; }
  input[type=range] { flex: 1; accent-color: #38bdf8; cursor: pointer; }
  .mode-group { display: flex; gap: 6px; }
  .pill {
    padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--muted); cursor: pointer; font-size: 0.78rem;
  }
  .pill.active { border-color: var(--good); color: var(--good); background: rgba(52,211,153,0.12); }

  .grid-3d {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 14px;
  }
  @media (max-width: 1100px) { .grid-3d { grid-template-columns: 1fr; } }
  .vp {
    background: #090f1e; border: 1px solid var(--border); border-radius: 12px;
    overflow: hidden; position: relative;
  }
  .vp-head {
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 12px; background: rgba(15,23,42,0.92); border-bottom: 1px solid var(--border);
    font-size: 0.82rem; font-weight: 600;
  }
  .vp-head .badge {
    font-size: 0.74rem; padding: 2px 8px; border-radius: 99px; font-variant-numeric: tabular-nums;
  }
  canvas.wave3d { width: 100%; height: 340px; display: block; cursor: grab; }
  canvas.wave3d:active { cursor: grabbing; }

  .bottom-row {
    display: grid; grid-template-columns: 2.2fr 1fr; gap: 12px;
  }
  @media (max-width: 960px) { .bottom-row { grid-template-columns: 1fr; } }
  .chart-box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px;
  }
  .chart-box h3 { font-size: 0.88rem; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
  canvas.ts { width: 100%; height: 195px; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.76rem; color: var(--muted); margin-top: 8px; }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  select {
    background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    border-radius: 6px; padding: 3px 8px; font-size: 0.8rem;
  }
  .hint { font-size: 0.75rem; color: var(--muted); line-height: 1.55; }
  .hint li { margin-left: 16px; margin-bottom: 5px; }
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>三维电网时空波浪重构对比（E21: 3D-STGW vs 旧线性水温 BB vs 真实 ANDES 波面）</h1>
    <p>电气拉普拉斯谱底面 (u₂, u₃) × 电压波高 ΔV(t) × 时间演化 · 拖拽任意 3D 画面可同步旋转视角</p>
  </div>
  <div class="tabs" id="caseTabs"></div>
</div>

<div class="metrics-bar" id="metricsBar"></div>

<div class="controls">
  <button class="btn primary" id="playBtn">▶ 播放波浪</button>
  <button class="btn" id="resetCamBtn">↺ 重置 3D 视角</button>
  <div class="slider-wrap">
    <span style="font-size:0.8rem;color:#94a3b8;white-space:nowrap;">时间帧 t = <b id="timeLbl" style="color:#f8fafc">0.00 s</b></span>
    <input type="range" id="frameSlider" min="0" max="127" value="10" />
  </div>
  <div class="mode-group">
    <button class="pill active" data-mode="wave">波面高度 ΔV(t)</button>
    <button class="pill" data-mode="error">绝对误差波面 |ΔV̂ − ΔV|</button>
  </div>
</div>

<div class="grid-3d">
  <div class="vp">
    <div class="vp-head">
      <span id="title0">① 真实 ANDES 电网波面 (Truth)</span>
      <span class="badge" style="background:rgba(56,189,248,0.16);color:#38bdf8;" id="badge0">基准真值</span>
    </div>
    <canvas class="wave3d" id="cv0"></canvas>
  </div>
  <div class="vp">
    <div class="vp-head">
      <span id="title1">② 旧模型：线性单源水温 BB</span>
      <span class="badge" style="background:rgba(244,63,94,0.18);color:#fb7185;" id="badge1"></span>
    </div>
    <canvas class="wave3d" id="cv1"></canvas>
  </div>
  <div class="vp">
    <div class="vp-head">
      <span id="title2">③ 新模型：三维时空图波 3D-STGW</span>
      <span class="badge" style="background:rgba(52,211,153,0.18);color:#34d399;" id="badge2"></span>
    </div>
    <canvas class="wave3d" id="cv2"></canvas>
  </div>
</div>

<div class="bottom-row">
  <div class="chart-box">
    <h3>
      <span>逐母线时域波形对照（点击下拉选择任意未量测隐藏母线或故障源母线）</span>
      <select id="busSelect"></select>
    </h3>
    <canvas class="ts" id="tsCanvas"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#38bdf8"></i>真实 ANDES (Truth)</span>
      <span><i class="dot" style="background:#f43f5e"></i>旧线性水温 (BB)</span>
      <span><i class="dot" style="background:#f59e0b"></i>静态图插值 (LSE)</span>
      <span><i class="dot" style="background:#34d399"></i>新三维时空图波 (3D-STGW)</span>
    </div>
  </div>
  <div class="chart-box">
    <h3>3D 波浪图例与物理观察要点</h3>
    <ul class="hint">
      <li><b style="color:#fbbf24">● 黄色高钉</b>：稀疏 PMU 观测站（固定“地震仪”，钉住关键波峰/波谷高度）。</li>
      <li><b style="color:#f43f5e">◆ 红色漏斗</b>：故障源母线（形成尖锐空间电压波谷）。</li>
      <li><b style="color:#a78bfa">▲ 紫色标记</b>：IBR 逆变器端口（GFL 32/34, GFM 37，仅 IBR30 算例）。</li>
      <li><b>对比②和③</b>：旧 BB 被锁死在 32 维单源线性锥里，故障波谷严重变形（在 IBR 崩溃算例更直接发散飞出屏幕）；新 3D-STGW 经由稀疏 PMU 锚点 + 电气图谐波曲面 + 保跳变波动算子，精准复现整片三维跌落波浪！</li>
    </ul>
  </div>
</div>

<script>
const VIZ_DATA = __VIZ_DATA_JSON__;

let curCaseIdx = 0;
let curFrame = 8;
let playing = false;
let viewMode = 'wave'; // 'wave' or 'error'
let camYaw = 0.65, camPitch = 0.58, camZoom = 1.05;
let dragging = false, lastX = 0, lastY = 0;
let selectedBus = 0;

// Precomputed interpolated 2D grid (22x22) RBF weights per case for smooth 3D wave mesh!
const GRID_N = 20;
const meshCache = {};

function buildMeshWeights(c) {
  if (meshCache[c.key]) return meshCache[c.key];
  const pts = c.xy; // [n][2] in [-0.9, 0.9]
  const n = pts.length;
  const sigma2 = n <= 20 ? 0.22 : 0.11;
  const gridXY = [];
  const weights = [];
  for (let iy = 0; iy < GRID_N; iy++) {
    const gy = -1.0 + 2.0 * iy / (GRID_N - 1);
    for (let ix = 0; ix < GRID_N; ix++) {
      const gx = -1.0 + 2.0 * ix / (GRID_N - 1);
      gridXY.push([gx, gy]);
      const w = new Float32Array(n);
      let s = 0;
      for (let k = 0; k < n; k++) {
        const dx = gx - pts[k][0], dy = gy - pts[k][1];
        const val = Math.exp(-(dx * dx + dy * dy) / sigma2);
        w[k] = val;
        s += val;
      }
      const inv = s > 1e-12 ? 1.0 / s : 0;
      for (let k = 0; k < n; k++) w[k] *= inv;
      weights.push(w);
    }
  }
  meshCache[c.key] = { gridXY, weights };
  return meshCache[c.key];
}

function colorForValue(val, scale, isError) {
  if (isError) {
    const t = Math.min(1, Math.abs(val) / (scale * 0.45));
    const r = Math.round(15 + 240 * Math.pow(t, 0.7));
    const g = Math.round(35 + 185 * (1 - t) * t * 2.2);
    const b = Math.round(65 + 90 * (1 - t));
    return `rgb(${r},${g},${b})`;
  }
  // Wave elevation: deep negative dip -> crimson/magenta/indigo; 0 -> slate-blue; positive -> cyan/emerald
  const t = Math.max(-1, Math.min(1, val / scale));
  if (t < 0) {
    const u = -t; // 0..1
    const r = Math.round(30 + 220 * Math.pow(u, 0.85));
    const g = Math.round(85 * (1 - u) + 35 * u);
    const b = Math.round(170 * (1 - u * 0.55) + 75 * u);
    return `rgb(${r},${g},${b})`;
  } else {
    const r = Math.round(30 + 25 * t);
    const g = Math.round(95 + 135 * t);
    const b = Math.round(175 + 65 * t);
    return `rgb(${r},${g},${b})`;
  }
}

function project3D(x, y, z, w, h) {
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const rx = x * cy - y * sy;
  const ry = x * sy + y * cy;
  const py = ry * cp - z * sp;
  const pz = ry * sp + z * cp;
  const persp = 3.2 / (3.8 + pz);
  const sc = Math.min(w, h) * 0.37 * camZoom * persp;
  return [w * 0.5 + rx * sc, h * 0.56 - py * sc, pz];
}

function draw3DWave(canvas, c, vals, refVals, isError) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const scale = Math.max(c.peak_dip, 0.15);
  const zGain = isError ? (1.8 / scale) : (0.95 / scale);
  const clampZ = v => Math.max(-1.35, Math.min(1.35, v * zGain));

  const busZ = new Float32Array(c.n);
  for (let i = 0; i < c.n; i++) {
    busZ[i] = isError ? Math.abs(vals[i] - refVals[i]) : vals[i];
  }

  // Draw reference z=0 base grid plane
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.lineWidth = 1;
  for (let g = -1; g <= 1.001; g += 0.5) {
    let p1 = project3D(-1, g, 0, W, H), p2 = project3D(1, g, 0, W, H);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
    p1 = project3D(g, -1, 0, W, H); p2 = project3D(g, 1, 0, W, H);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
  }

  // Interpolate smooth 3D wave surface mesh
  const { gridXY, weights } = buildMeshWeights(c);
  const gProj = new Array(GRID_N * GRID_N);
  const gVal = new Float32Array(GRID_N * GRID_N);
  for (let idx = 0; idx < GRID_N * GRID_N; idx++) {
    const w = weights[idx];
    let v = 0;
    for (let k = 0; k < c.n; k++) v += w[k] * busZ[k];
    gVal[idx] = v;
    gProj[idx] = project3D(gridXY[idx][0], gridXY[idx][1], clampZ(v), W, H);
  }

  // Painter's algorithm: sort quads back-to-front by depth pz
  const quads = [];
  for (let iy = 0; iy < GRID_N - 1; iy++) {
    for (let ix = 0; ix < GRID_N - 1; ix++) {
      const i0 = iy * GRID_N + ix;
      const i1 = i0 + 1;
      const i2 = i0 + GRID_N + 1;
      const i3 = i0 + GRID_N;
      const depth = 0.25 * (gProj[i0][2] + gProj[i1][2] + gProj[i2][2] + gProj[i3][2]);
      const avgV = 0.25 * (gVal[i0] + gVal[i1] + gVal[i2] + gVal[i3]);
      quads.push([depth, i0, i1, i2, i3, avgV]);
    }
  }
  quads.sort((a, b) => b[0] - a[0]);

  for (const q of quads) {
    const p0 = gProj[q[1]], p1 = gProj[q[2]], p2 = gProj[q[3]], p3 = gProj[q[4]];
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.lineTo(p3[0], p3[1]);
    ctx.closePath();
    ctx.fillStyle = colorForValue(q[5], scale, isError);
    ctx.globalAlpha = 0.72;
    ctx.fill();
    ctx.strokeStyle = 'rgba(226,232,240,0.14)';
    ctx.lineWidth = 0.6;
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;

  // Draw electrical transmission lines draped onto the 3D wave surface!
  const busP = [];
  for (let i = 0; i < c.n; i++) {
    busP.push(project3D(c.xy[i][0], c.xy[i][1], clampZ(busZ[i]), W, H));
  }
  ctx.strokeStyle = 'rgba(226,232,240,0.42)';
  ctx.lineWidth = 1.15;
  for (const [u, v] of c.edges) {
    ctx.beginPath();
    ctx.moveTo(busP[u][0], busP[u][1]);
    ctx.lineTo(busP[v][0], busP[v][1]);
    ctx.stroke();
  }

  const pmuSet = new Set(c.pmu_indices);
  const ibrSet = new Set(c.ibr_indices || []);

  // Draw bus nodes + PMU anchor pins + fault source funnel
  for (let i = 0; i < c.n; i++) {
    const p = busP[i];
    const p0 = project3D(c.xy[i][0], c.xy[i][1], 0, W, H);
    if (pmuSet.has(i)) {
      ctx.strokeStyle = 'rgba(251,191,36,0.75)';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath(); ctx.arc(p[0], p[1], 4.2, 0, Math.PI * 2); ctx.fill();
    } else if (i === c.source_index) {
      ctx.strokeStyle = 'rgba(244,63,94,0.85)';
      ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
      ctx.fillStyle = '#f43f5e';
      ctx.beginPath();
      ctx.moveTo(p[0], p[1] - 6); ctx.lineTo(p[0] + 6, p[1]);
      ctx.lineTo(p[0], p[1] + 6); ctx.lineTo(p[0] - 6, p[1]);
      ctx.closePath(); ctx.fill();
    } else if (ibrSet.has(i)) {
      ctx.fillStyle = '#a78bfa';
      ctx.beginPath();
      ctx.moveTo(p[0], p[1] - 5); ctx.lineTo(p[0] + 4.5, p[1] + 4); ctx.lineTo(p[0] - 4.5, p[1] + 4);
      ctx.closePath(); ctx.fill();
    } else {
      ctx.fillStyle = i === selectedBus ? '#ffffff' : 'rgba(226,232,240,0.72)';
      ctx.beginPath(); ctx.arc(p[0], p[1], i === selectedBus ? 4.5 : 2.3, 0, Math.PI * 2); ctx.fill();
    }
  }

  // Highlight selected bus ring
  const sp = busP[selectedBus];
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(sp[0], sp[1], 7.5, 0, Math.PI * 2); ctx.stroke();

  ctx.restore();
}

function drawTimeSeries(c) {
  const cv = document.getElementById('tsCanvas');
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  cv.width = Math.round(rect.width * dpr);
  cv.height = Math.round(rect.height * dpr);
  const ctx = cv.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  const padL = 46, padR = 14, padT = 12, padB = 24;
  ctx.clearRect(0, 0, W, H);

  const b = selectedBus;
  const sT = c.truth.map(r => r[b]);
  const sB = c.bb.map(r => r[b]);
  const sL = c.lse.map(r => r[b]);
  const sN = c.new.map(r => r[b]);

  // Clamp extreme diverging BB values to keep chart readable on collapse case
  const refMin = Math.min(...sT, ...sN, ...sL);
  const refMax = Math.max(...sT, ...sN, ...sL, 0.02);
  const yMin = Math.min(refMin * 1.15, refMin - 0.02);
  const yMax = Math.max(refMax * 1.15, refMax + 0.02);

  const xOf = i => padL + (W - padL - padR) * (i / (c.nt - 1));
  const yOf = v => padT + (H - padT - padB) * (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / Math.max(yMax - yMin, 1e-6));

  // Grid lines
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px monospace';
  for (let k = 0; k <= 4; k++) {
    const val = yMin + (yMax - yMin) * k / 4;
    const yy = yOf(val);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.fillText(val.toFixed(2), 4, yy + 4);
  }
  // Current frame vertical cursor
  const cx = xOf(curFrame);
  ctx.strokeStyle = 'rgba(56,189,248,0.5)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB); ctx.stroke();
  ctx.setLineDash([]);

  function plot(arr, color, lw, dash=[]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = xOf(i), y = yOf(arr[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
  plot(sL, '#f59e0b', 1.3, [3, 3]);
  plot(sB, '#f43f5e', 1.7);
  plot(sT, '#38bdf8', 2.4);
  plot(sN, '#34d399', 2.1);

  ctx.restore();
}

function renderAll() {
  const c = VIZ_DATA.cases[curCaseIdx];
  document.getElementById('timeLbl').textContent = (curFrame * 0.02).toFixed(2) + ' s (帧 ' + curFrame + '/127)';
  const tr = c.truth[curFrame];
  const bb = c.bb[curFrame];
  const nw = c.new[curFrame];

  // Instantaneous frame hidden-bus RMSE
  const pmuSet = new Set(c.pmu_indices);
  let eBB = 0, eNW = 0, cnt = 0;
  for (let i = 0; i < c.n; i++) {
    if (!pmuSet.has(i)) {
      eBB += (bb[i] - tr[i]) ** 2;
      eNW += (nw[i] - tr[i]) ** 2;
      cnt++;
    }
  }
  const fBB = Math.sqrt(eBB / cnt), fNW = Math.sqrt(eNW / cnt);
  document.getElementById('badge1').textContent = '当前帧隐藏 RMSE: ' + fBB.toFixed(4) + ' pu';
  document.getElementById('badge2').textContent = '当前帧隐藏 RMSE: ' + fNW.toFixed(4) + ' pu';

  const isErr = (viewMode === 'error');
  document.getElementById('title0').textContent = isErr ? '① 真实 ANDES 电网波面 (参考波高)' : '① 真实 ANDES 电网波面 (Truth)';
  document.getElementById('title1').textContent = isErr ? '② 旧 BB 误差波峰 |ΔV̂_BB − ΔV|' : '② 旧模型：线性单源水温 BB';
  document.getElementById('title2').textContent = isErr ? '③ 新 3D-STGW 误差波面 |ΔV̂_3D − ΔV|' : '③ 新模型：三维时空图波 3D-STGW';

  draw3DWave(document.getElementById('cv0'), c, tr, tr, false);
  draw3DWave(document.getElementById('cv1'), c, bb, tr, isErr);
  draw3DWave(document.getElementById('cv2'), c, nw, tr, isErr);
  drawTimeSeries(c);
}

function selectCase(idx) {
  curCaseIdx = idx;
  const c = VIZ_DATA.cases[idx];
  document.querySelectorAll('.tab').forEach((el, i) => el.classList.toggle('active', i === idx));

  const pctBB = (100 * (c.rmse_new / c.rmse_bb - 1)).toFixed(1);
  const pctLSE = (100 * (c.rmse_new / c.rmse_lse - 1)).toFixed(1);
  document.getElementById('metricsBar').innerHTML = `
    <div class="card"><div class="lbl">当前事件峰值跌落 / 稀疏 PMU</div>
      <div class="val cyan">${c.peak_dip.toFixed(3)} pu</div>
      <div class="sub" style="color:#94a3b8">${c.pmu_indices.length} / ${c.n} 个核心 PMU · 故障源 Bus ${c.source_bus}</div></div>
    <div class="card"><div class="lbl">旧模型：线性水温 BB (整窗隐藏 RMSE)</div>
      <div class="val bad">${c.rmse_bb.toFixed(5)} pu</div>
      <div class="sub" style="color:#94a3b8">受限于 32 维单源线性地板</div></div>
    <div class="card"><div class="lbl">静态图插值基线 LSE-Graph</div>
      <div class="val warn">${c.rmse_lse.toFixed(5)} pu</div>
      <div class="sub" style="color:#94a3b8">无时间波动连续性</div></div>
    <div class="card"><div class="lbl">新模型：三维时空图波 3D-STGW</div>
      <div class="val good">${c.rmse_new.toFixed(5)} pu</div>
      <div class="sub good">较 BB ${pctBB}% · 较 LSE ${pctLSE}%</div></div>
  `;

  // Populate bus selector (default to fault source or largest-error hidden bus)
  const sel = document.getElementById('busSelect');
  sel.innerHTML = '';
  const pmuSet = new Set(c.pmu_indices);
  const ibrSet = new Set(c.ibr_indices || []);
  let defaultBus = c.source_index;
  if (pmuSet.has(defaultBus)) {
    for (let i = 0; i < c.n; i++) { if (!pmuSet.has(i)) { defaultBus = i; break; } }
  }
  selectedBus = defaultBus;
  for (let i = 0; i < c.n; i++) {
    const opt = document.createElement('option');
    opt.value = i;
    const tags = [];
    if (i === c.source_index) tags.push('故障源');
    if (pmuSet.has(i)) tags.push('PMU'); else tags.push('隐藏母线');
    if (ibrSet.has(i)) tags.push('IBR');
    opt.textContent = `Bus ${c.bus_ids[i]} (${tags.join(' · ')})`;
    if (i === selectedBus) opt.selected = true;
    sel.appendChild(opt);
  }
  // Jump to frame of deepest fault dip so user immediately sees the dramatic 3D wave trough!
  let bestT = 8, bestDip = -1;
  for (let t = 0; t < c.nt; t++) {
    let md = 0;
    for (let i = 0; i < c.n; i++) md = Math.max(md, -c.truth[t][i]);
    if (md > bestDip) { bestDip = md; bestT = t; }
  }
  curFrame = bestT;
  document.getElementById('frameSlider').value = curFrame;
  renderAll();
}

// Init tabs
const tabWrap = document.getElementById('caseTabs');
VIZ_DATA.cases.forEach((c, idx) => {
  const b = document.createElement('button');
  b.className = 'tab';
  b.textContent = c.label.split(' (')[0];
  b.onclick = () => selectCase(idx);
  tabWrap.appendChild(b);
});

// Controls
document.getElementById('frameSlider').oninput = e => {
  curFrame = parseInt(e.target.value, 10);
  renderAll();
};
document.getElementById('busSelect').onchange = e => {
  selectedBus = parseInt(e.target.value, 10);
  renderAll();
};
document.getElementById('playBtn').onclick = () => {
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? '⏸ 暂停' : '▶ 播放波浪';
};
document.getElementById('resetCamBtn').onclick = () => {
  camYaw = 0.65; camPitch = 0.58; camZoom = 1.05; renderAll();
};
document.querySelectorAll('.pill').forEach(btn => {
  btn.onclick = () => {
    viewMode = btn.dataset.mode;
    document.querySelectorAll('.pill').forEach(x => x.classList.toggle('active', x === btn));
    renderAll();
  };
});

// Synchronized 3D camera rotation across all 3 canvases!
['cv0', 'cv1', 'cv2'].forEach(id => {
  const el = document.getElementById(id);
  el.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
  el.addEventListener('wheel', e => {
    e.preventDefault();
    camZoom = Math.max(0.65, Math.min(1.9, camZoom * (e.deltaY > 0 ? 0.93 : 1.07)));
    renderAll();
  }, { passive: false });
});
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  camYaw += (e.clientX - lastX) * 0.008;
  camPitch = Math.max(0.15, Math.min(1.42, camPitch + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  renderAll();
});
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('resize', renderAll);

// Animation loop
let lastStep = 0;
function tick(ts) {
  if (playing && ts - lastStep > 65) {
    curFrame = (curFrame + 1) % VIZ_DATA.cases[curCaseIdx].nt;
    document.getElementById('frameSlider').value = curFrame;
    renderAll();
    lastStep = ts;
  }
  requestAnimationFrame(tick);
}

selectCase(0);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def main():
    data = prepare_all_four_cases()
    (E21 / 'results' / 'wave3d_viz_all.json').write_text(
        json.dumps(data, ensure_ascii=False), encoding='utf-8'
    )
    html = HTML_TEMPLATE.replace('__VIZ_DATA_JSON__', json.dumps(data, ensure_ascii=False))
    out_path = E21 / '3d_grid_wave_visualizer.html'
    out_path.write_text(html, encoding='utf-8')
    print(f'Wrote {out_path} ({len(html) / 1024:.1f} KB) with {len(data["cases"])} real ANDES cases.')
    for c in data['cases']:
        print(f"  - {c['key']}: BB={c['rmse_bb']:.5f}, LSE={c['rmse_lse']:.5f}, 3D-STGW={c['rmse_new']:.5f}")


if __name__ == '__main__':
    main()
