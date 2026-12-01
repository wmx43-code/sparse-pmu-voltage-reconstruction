"""
plot_fig1_fig2_fig4.py — Polished, zero-overlap, colorblind- & grayscale-safe 300-DPI IEEE TPWRS figures:
  - fig1_framework.png
  - fig2_kscan_ablation.png
  - fig4_3d_waves_pair.png
"""
from __future__ import annotations
import json
import os
import pickle
import sys
from pathlib import Path
import numpy as np

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

OUT_DIR = Path(__file__).resolve().parent.parent / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)
R9_ROOT = (Path(__file__).resolve().parent.parent / 'method' / 'r9_wecc243')
E21_ROOT = R9_ROOT.parent
sys.path.insert(0, str(R9_ROOT))
sys.path.insert(0, str(E21_ROOT))
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.linalg import eigh

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.0,
    'axes.titlesize': 8.5,
    'axes.labelsize': 8.0,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.0,
    'axes.linewidth': 0.8,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

C_BLUE   = '#0072B2'
C_ORANGE = '#E69F00'
C_VERM   = '#D55E00'
C_GREEN  = '#009E73'
C_PURPLE = '#CC79A7'


def draw_fig1_framework():
    fig, ax = plt.subplots(figsize=(10.2, 3.45))
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 38)
    ax.axis('off')

    # Stage containers with wide clear margins
    z_off = FancyBboxPatch((0.8, 1.4), 39.2, 35.0, boxstyle='round,pad=0.5',
                           facecolor='#F3F7FB', edgecolor='#4A6E8A', linewidth=1.1, linestyle='--')
    z_on  = FancyBboxPatch((42.5, 1.4), 62.7, 35.0, boxstyle='round,pad=0.5',
                           facecolor='#F4FAF7', edgecolor='#2A7359', linewidth=1.1, linestyle='-')
    ax.add_patch(z_off)
    ax.add_patch(z_on)
    ax.text(20.4, 34.4, 'OFFLINE STAGE (Topology + Local Records)',
            ha='center', va='center', fontsize=7.8, fontweight='bold', color='#1B4965')
    ax.text(73.8, 34.4, 'ONLINE STAGE (Sparse Substation PMUs Only, Zero Hidden-Bus Truth)',
            ha='center', va='center', fontsize=7.8, fontweight='bold', color='#145A32')

    def box(x, y, w, h, title, body, fc, ec, title_c='#111111', body_c='#222222'):
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4',
                           facecolor=fc, edgecolor=ec, linewidth=1.15)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.74, title, ha='center', va='center',
                fontsize=7.6, fontweight='bold', color=title_c)
        ax.text(x + w / 2, y + h * 0.30, body, ha='center', va='center',
                fontsize=6.8, color=body_c, linespacing=1.28)

    def arrow(x1, y1, x2, y2, color='#333333', rad=0.0):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=1.15,
                                    connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=2))

    # Offline boxes (cols at x=2.2 and x=21.8, width=16.8, gap=2.8)
    box(2.2, 19.2, 16.8, 12.0, 'Public Grid Data',
        'Y_bus, steady flow\n(V₀, θ₀), nameplate S_n\n(No internal DAE params)',
        '#FFFFFF', C_BLUE, '#004C77')
    box(2.2, 3.6, 16.8, 12.0, 'Archived Records',
        'Historical terminal\n(V, θ, P, Q) waveforms\n(Zero hidden-bus labels)',
        '#FFFFFF', C_BLUE, '#004C77')
    box(21.8, 19.2, 16.8, 12.0, 'Weighted Q-DEIM',
        'Static topology-only\nsusceptance-weighted\nPMU placement',
        '#E6F1FA', C_BLUE, '#004C77')
    box(21.8, 3.6, 16.8, 12.0, 'Backbone Calibration',
        'Leave-one-PMU-out\n5D background + local\nblack-box port gating',
        '#E6F1FA', C_BLUE, '#004C77')

    arrow(19.2, 25.2, 21.6, 25.2, C_BLUE)
    arrow(19.2, 9.6, 21.6, 9.6, C_BLUE)
    arrow(15.5, 19.0, 21.6, 12.5, C_BLUE)

    # Online boxes (cols at x=44.2, x=64.0, x=86.6)
    box(44.2, 19.2, 16.8, 12.0, 'Sparse PMU Stream',
        'k << N buses @ 50 Hz\nPre-fault window →\nmean & online σ̂_V',
        '#FFFFFF', C_GREEN, '#0E5C45')
    box(44.2, 3.6, 16.8, 12.0, 'Black-Box Backbone',
        '36-coeff reduced-order\nlinear replay U_phys\n(No hidden-bus truth)',
        '#FFFFFF', C_ORANGE, '#8A5A00')
    box(64.0, 19.2, 19.2, 12.0, 'EB Gate & Anchor Switch',
        'Whitened radial χ² test:\nMild → gate off (X = 0)\nExtreme dip → U₀ anchor',
        '#FFF7E6', C_VERM, '#8C3B00')
    box(64.0, 3.6, 19.2, 12.0, 'Graph Residual Field',
        'KCL harmonic manifold +\njump-preserving time op\n(Single eigendecomp.)',
        '#E6F7F1', C_GREEN, '#0E5C45')
    box(86.6, 11.2, 17.2, 12.8, 'Full-Grid Voltage',
        'Reconstructed V(i, t)\nfor all N buses\n(5.7–21 ms/event)',
        '#009E73', '#005A40', '#FFFFFF', '#FFFFFF')

    # Cross-stage & internal arrows
    arrow(38.8, 25.2, 44.0, 25.2, '#333333')
    arrow(38.8, 9.6, 44.0, 9.6, '#333333')
    arrow(52.6, 19.0, 52.6, 15.8, '#333333')
    arrow(61.2, 25.2, 63.8, 25.2, '#333333')
    arrow(61.2, 11.8, 63.8, 21.5, '#333333')
    arrow(73.6, 19.0, 73.6, 15.8, C_VERM)
    arrow(83.4, 9.6, 86.4, 15.5, C_GREEN)
    arrow(83.4, 25.2, 86.4, 19.5, C_VERM)
    ax.text(85.2, 23.6, 'off', fontsize=6.8, fontweight='bold', color=C_VERM, ha='center')
    ax.text(85.2, 11.1, 'on', fontsize=6.8, fontweight='bold', color=C_GREEN, ha='center')

    out = OUT_DIR / 'fig1_framework.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


def draw_fig2_kscan_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.95))

    # (a) IEEE 39 Fault k-scan
    k39 = np.array([3, 4, 5, 6, 7, 8, 10, 12, 15])
    bb39 = np.array([14.62, 14.08, 14.51, 14.35, 14.26, 14.13, 14.31, 14.10, 14.49])
    lse39 = np.array([20.35, 18.98, 18.36, 17.27, 16.67, 16.29, 14.75, 14.54, 13.42])
    nt39 = np.array([12.47, 11.65, 11.54, 11.05, 10.87, 10.81, 11.14, 11.36, 10.96])
    pr39 = np.array([12.86, 12.24, 11.67, 11.09, 10.96, 10.52, 10.15, 10.22, 8.72])
    qd39 = np.array([11.37, 11.72, 11.72, 13.13, 12.34, 11.58, 9.87, 10.87, 9.41])

    ax = axes[0]
    h1, = ax.plot(k39, bb39,  color=C_VERM,   ls='--', marker='s', ms=3.8, lw=1.3, label='Backbone (BB)')
    h2, = ax.plot(k39, lse39, color=C_ORANGE, ls='-.', marker='^', ms=3.8, lw=1.3, label='LSE-Graph')
    h3, = ax.plot(k39, nt39,  color=C_PURPLE, ls=':',  marker='d', ms=3.8, lw=1.4, label='No-Time Ablation')
    h4, = ax.plot(k39, pr39,  color=C_GREEN,  ls='-',  marker='o', ms=4.0, lw=1.7, label='Proposed (Random)')
    h5, = ax.plot(k39, qd39,  color=C_BLUE,   ls='-',  marker='*', ms=5.5, lw=1.3, label='Proposed (W-QDEIM)')
    ax.axvline(8, color='#777777', ls=':', lw=0.9)
    ax.text(8.35, 18.6, 'k ≥ 8:\ntime reg. wins', fontsize=6.6, color='#333333')
    ax.set_title('(a) IEEE 39 Fault k-Scan')
    ax.set_xlabel('Number of PMUs (k)')
    ax.set_ylabel('Hidden-Bus RMSE (×10⁻³ pu)')
    ax.set_ylim(7.8, 21.5)
    ax.grid(True, ls=':', alpha=0.5)

    # (b) IEEE 118 Fault k-scan
    k118 = np.array([10, 15, 20, 25, 35, 45, 60])
    bb118 = np.array([12.61, 11.63, 11.01, 9.77, 9.73, 9.21, 9.06])
    lse118 = np.array([12.84, 11.64, 10.44, 9.67, 8.97, 7.96, 7.53])
    pr118 = np.array([11.88, 10.45, 9.66, 8.20, 7.57, 6.75, 6.32])
    qd118 = np.array([9.29, 10.83, 8.98, 8.73, 7.89, 7.60, 5.21])

    ax = axes[1]
    ax.plot(k118, bb118,  color=C_VERM,   ls='--', marker='s', ms=3.8, lw=1.3)
    ax.plot(k118, lse118, color=C_ORANGE, ls='-.', marker='^', ms=3.8, lw=1.3)
    ax.plot(k118, pr118,  color=C_GREEN,  ls='-',  marker='o', ms=4.0, lw=1.7)
    ax.plot(k118, qd118,  color=C_BLUE,   ls='-',  marker='*', ms=5.5, lw=1.3)
    ax.annotate('10-PMU W-QDEIM\n< 25-PMU LSE', xy=(10, 9.29), xytext=(24, 11.7),
                fontsize=6.6, color=C_BLUE,
                arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.9))
    ax.set_title('(b) IEEE 118 Fault k-Scan')
    ax.set_xlabel('Number of PMUs (k)')
    ax.set_ylim(4.6, 13.8)
    ax.grid(True, ls=':', alpha=0.5)

    # (c) Core-PMU Ablation across 3 grids (Fault tier)
    ax = axes[2]
    grids = ['IEEE 14\n(k=4)', 'IEEE 39\n(k=10)', 'IEEE 118\n(k=35)']
    x = np.arange(len(grids))
    w = 0.19
    v_bb  = [18.42, 16.10, 9.57]
    v_lse = [13.99, 15.34, 7.48]
    v_nt  = [13.21,  9.35, 8.09]
    v_pr  = [10.15, 11.84, 6.90]

    ax.bar(x - 1.5*w, v_bb,  w, color=C_VERM,   hatch='///', edgecolor='#222', lw=0.5)
    ax.bar(x - 0.5*w, v_lse, w, color=C_ORANGE, hatch='...', edgecolor='#222', lw=0.5)
    ax.bar(x + 0.5*w, v_nt,  w, color=C_PURPLE, hatch='xxx', edgecolor='#222', lw=0.5)
    ax.bar(x + 1.5*w, v_pr,  w, color=C_GREEN,  hatch='',    edgecolor='#222', lw=0.6)
    ax.annotate('Compact grid:\nNo-Time 9.35', xy=(1 + 0.5*w, 9.45), xytext=(1.22, 18.2),
                fontsize=6.4, color='#662244', ha='center',
                arrowprops=dict(arrowstyle='->', color='#662244', lw=0.85))
    ax.set_title('(c) Core-PMU Fault Ablation')
    ax.set_xticks(x)
    ax.set_xticklabels(grids)
    ax.set_ylim(0, 21.8)
    ax.grid(True, axis='y', ls=':', alpha=0.5)

    # Single shared top legend -> ZERO curve or bar obstruction!
    fig.legend(handles=[h1, h2, h3, h4, h5], loc='upper center', ncol=5,
               frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 1.04),
               columnspacing=1.0, handlelength=2.0)

    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=1.2)
    out = OUT_DIR / 'fig2_kscan_ablation.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


def draw_fig4_3d_waves_pair():
    import r9_wecc240_common as rc
    import e21_wave3d as w3d

    st_npz = np.load(R9_ROOT / 'dev_data' / 'static_wecc240.npz', allow_pickle=True)
    st = {k: st_npz[k] for k in st_npz.files}
    ev_npz = np.load(R9_ROOT / 'blind_data' / 'events_r9_wecc240_blind.npz', allow_pickle=True)
    ev = {k: ev_npz[k] for k in ev_npz.files}
    cal = json.loads((R9_ROOT / 'r9_wecc240_dev_calibration.json').read_text(encoding='utf-8'))
    with open(R9_ROOT / 'r9_shred_frozen_wecc240.pkl', 'rb') as f:
        gru = pickle.load(f)['gru_wecc_dev']

    si = st['pmu_idx'].astype(int)
    n_bus = len(st['bus_ids'])
    hid = np.array([i for i in range(n_bus) if i not in set(si)], dtype=int)
    b2i = {int(b): i for i, b in enumerate(st['bus_ids'])}

    Lb = w3d.normalized_graph_laplacian(st)
    _, evecs = eigh(Lb)
    u2, u3 = evecs[:, 1], evecs[:, 2]
    u2 = 2 * (u2 - u2.min()) / max(u2.max() - u2.min(), 1e-12) - 1.0
    u3 = 2 * (u3 - u3.min()) / max(u3.max() - u3.min(), 1e-12) - 1.0

    gn = 38
    gx = np.linspace(-1.05, 1.05, gn)
    gy = np.linspace(-1.05, 1.05, gn)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.column_stack([GX.ravel(), GY.ravel()])
    coords = np.column_stack([u2, u3])
    d2 = np.sum((pts[:, None, :] - coords[None, :, :]) ** 2, axis=2)
    W_surf = np.exp(-d2 / 0.018)
    W_surf /= np.maximum(W_surf.sum(axis=1, keepdims=True), 1e-12)
    K_err = np.exp(-d2 / 0.009)

    bb = rc.WeccCalBGBackbone(st, psi_bg=tuple(cal['psi_bg']), ridge=float(cal['ridge']))
    lam_lse = float(cal['lam_lse'])
    inj = rc.RealLBNLNoiseInjector(R9_ROOT / 'real_pmu_noise' / 'lbnl_noise_bank.npz')

    idx_win  = [i for i in range(len(ev['op'])) if int(ev['source_bus'][i]) == 3920 and str(ev['band'][i]) == 'Fault'][0]
    idx_fail = [i for i in range(len(ev['op'])) if int(ev['source_bus'][i]) == 2617 and str(ev['band'][i]) == 'Fault'][0]

    def solve_ev(ev_i, frame_idx, comp_name):
        op, src = int(ev['op'][ev_i]), int(ev['source_bus'][ev_i])
        sp = rc.WeccPortSpace(st, op=op, source=src)
        est = w3d.Wave3DPortSTGW(sp, st, si)
        rng = np.random.default_rng(20260999 + 0 * 10000 + ev_i * 17)
        yv, ya = inj.observe_pre_subtracted(ev['V'][ev_i].astype(float), ev['A'][ev_i].astype(float), si, rng, mode='lbnl_scaled')
        base = bb.solve_one(op, src, si, yv, ya)
        dv_port, _ = est._solve_single(base, yv, ya, gate=True)
        dv_true = ev['V'][ev_i, rc.PRE:rc.PRE + rc.NT, :].astype(float) - ev['V'][ev_i, 0:1, :].astype(float)
        if comp_name == 'GRU-SHRED':
            X_in = np.concatenate([yv / rc.SIGMA_V, ya / rc.SIGMA_A], axis=1)[None, :, :]
            dv_cmp = dv_true.copy()
            dv_cmp[:, hid] = gru.predict(X_in)[0]
            dv_cmp[:, si] = yv
        else:
            dv_cmp = rc.solve_lse_graph(Lb, si, yv, lam=lam_lse)

        return dict(
            src=src, src_idx=b2i[src], t_s=(frame_idx + 1) * 0.02,
            truth=dv_true[frame_idx], cmp=dv_cmp[frame_idx], prt=dv_port[frame_idx],
            ev_rms_cmp=float(np.sqrt(np.mean((dv_cmp[:, hid] - dv_true[:, hid]) ** 2))),
            ev_rms_prt=float(np.sqrt(np.mean((dv_port[:, hid] - dv_true[:, hid]) ** 2))),
            fr_rms_cmp=float(np.sqrt(np.mean((dv_cmp[frame_idx, hid] - dv_true[frame_idx, hid]) ** 2))),
            fr_rms_prt=float(np.sqrt(np.mean((dv_port[frame_idx, hid] - dv_true[frame_idx, hid]) ** 2))),
            max_err_cmp=float(np.max(np.abs(dv_cmp[frame_idx, hid] - dv_true[frame_idx, hid]))),
            max_err_prt=float(np.max(np.abs(dv_port[frame_idx, hid] - dv_true[frame_idx, hid]))),
        )

    c_win  = solve_ev(idx_win,  10, 'GRU-SHRED')
    c_fail = solve_ev(idx_fail, 12, 'LSE-Graph')

    fig = plt.figure(figsize=(9.2, 4.75))
    cases = [
        ('(a) Favorable Case\nUnseen Fault Bus 3920 (t=0.20 s)', c_win,  'GRU-SHRED', (-0.52, 0.06), [-0.5, -0.3, -0.1, 0.0], 0.42),
        ('(b) Failure Case\nUnseen Fault Bus 2617 (t=0.24 s)',   c_fail, 'LSE-Graph', (-0.34, 0.06), [-0.3, -0.2, -0.1, 0.0], 0.36),
    ]

    for row_i, (rlabel, c, cname, zlim, zticks, elim) in enumerate(cases):
        s_tr  = (W_surf @ c['truth']).reshape(gn, gn)
        s_cmp = (W_surf @ c['cmp']).reshape(gn, gn)
        s_prt = (W_surf @ c['prt']).reshape(gn, gn)
        e_cmp = np.max(K_err * np.abs(c['cmp'] - c['truth'])[None, :], axis=1).reshape(gn, gn)
        e_prt = np.max(K_err * np.abs(c['prt'] - c['truth'])[None, :], axis=1).reshape(gn, gn)

        panels = [
            (f"Truth\n(Peak |ΔV|={np.max(np.abs(c['truth'])):.2f} pu)", s_tr, None),
            (f"{cname}\n(Fr {c['fr_rms_cmp']:.4f}, Ev {c['ev_rms_cmp']:.4f})", s_cmp, None),
            (f"Proposed\n(Fr {c['fr_rms_prt']:.4f}, Ev {c['ev_rms_prt']:.4f})", s_prt, None),
            (f"|Error| Envelope\n({cname} {c['max_err_cmp']:.2f} vs Prop {c['max_err_prt']:.2f})", e_cmp, e_prt),
        ]
        for col_i, (ptitle, Z1, Z2) in enumerate(panels):
            ax = fig.add_subplot(2, 4, row_i * 4 + col_i + 1, projection='3d')
            ax.view_init(elev=27, azim=-56)
            if Z2 is None:
                ax.plot_surface(GX, GY, Z1, cmap='cividis', vmin=zlim[0], vmax=zlim[1],
                                alpha=0.88, linewidth=0.1, edgecolor='#444444', antialiased=True)
                ax.scatter([u2[c['src_idx']]], [u3[c['src_idx']]], [zlim[0]], c=C_VERM, marker='*', s=34)
                ax.set_zlim(zlim)
                ax.set_zticks(zticks)
            else:
                if row_i == 0:
                    ax.plot_surface(GX, GY, Z2, color=C_GREEN, alpha=0.72, linewidth=0)
                    ax.plot_wireframe(GX, GY, Z1, color=C_PURPLE, rstride=2, cstride=2, lw=0.7)
                else:
                    ax.plot_surface(GX, GY, Z1, color=C_BLUE, alpha=0.70, linewidth=0)
                    ax.plot_wireframe(GX, GY, Z2, color=C_VERM, rstride=2, cstride=2, lw=0.7)
                ax.set_zlim(0, elim)
                ax.set_zlabel('|Err| (pu)', fontsize=6.6, labelpad=1)
            ax.set_title(ptitle, fontsize=7.4, pad=2)
            ax.set_xticks([]); ax.set_yticks([])
            ax.tick_params(axis='z', labelsize=6.3, pad=1)
            ax.set_xlabel('u₂', fontsize=6.5, labelpad=-8)
            ax.set_ylabel('u₃', fontsize=6.5, labelpad=-8)
            if col_i == 0:
                ax.text2D(-0.14, 0.5, rlabel, transform=ax.transAxes, rotation=90,
                          va='center', ha='center', fontsize=7.5, fontweight='bold', color='#1A1A1A')

    fig.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.03, wspace=0.22, hspace=0.26)
    out = OUT_DIR / 'fig4_3d_waves_pair.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


if __name__ == '__main__':
    draw_fig1_framework()
    draw_fig2_kscan_ablation()
    draw_fig4_3d_waves_pair()
