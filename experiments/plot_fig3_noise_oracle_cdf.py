"""
plot_fig3_noise_oracle_cdf.py — Render 3-panel publication-grade IEEE TPWRS Fig. 3:
  (a) P0-3 Noise-Level Crossover Sweep (WECC-243 Dev): Fixed σ=0.01 vs Online σ̂_V vs LSE-Graph
  (b) P0-4 Model-Known Oracle DSE Comparison (IEEE 39 Dev, 220-State True DAE KF-UI & RTS-UI)
  (c) P1-2 Post-Hoc Operational Validation (R9 WECC-243 Fault): Per-Bus RMSE CDF + Voltage Nadir MAE inset
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import numpy as np

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR.parent / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.0,
    'axes.titlesize': 8.5,
    'axes.labelsize': 8.0,
    'xtick.labelsize': 7.4,
    'ytick.labelsize': 7.4,
    'legend.fontsize': 6.6,
    'axes.linewidth': 0.8,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

C_BLUE   = '#0072B2'
C_ORANGE = '#E69F00'
C_VERM   = '#D55E00'
C_GREEN  = '#009E73'
C_PURPLE = '#CC79A7'
C_GRAY   = '#4D4D4D'


def main():
    p03 = json.loads((EXP_DIR / 'p03_noise_sweep_results.json').read_text(encoding='utf-8'))['results']
    p04 = json.loads((EXP_DIR / 'p04_oracle_dse_results.json').read_text(encoding='utf-8'))
    p12 = json.loads((EXP_DIR / 'p12_p13_posthoc_timing.json').read_text(encoding='utf-8'))

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.85))

    # --- (a) P0-3 Noise-Level Crossover Sweep (LBNL colored correlation structure, Fault tier) ---
    keys = ['native_4.75e-5', 'lbnl_1e-4', 'lbnl_3e-4', 'lbnl_1e-3', 'lbnl_3e-3', 'lbnl_1e-2']
    sigmas = np.array([p03[k]['sigma_v'] for k in keys])
    y_bb  = np.array([p03[k]['bands']['Fault']['bb_rms'] * 1e3 for k in keys])
    y_lse = np.array([p03[k]['bands']['Fault']['lse_rms'] * 1e3 for k in keys])
    y_fix = np.array([p03[k]['bands']['Fault']['port_fixed_rms'] * 1e3 for k in keys])
    y_onl = np.array([p03[k]['bands']['Fault']['port_online_sigma_rms'] * 1e3 for k in keys])

    ax = axes[0]
    ax.axvspan(3e-3, 1.3e-2, color='#E6F5EF', alpha=0.75, zorder=0)
    ax.plot(sigmas, y_bb,  color=C_VERM,   ls='--', marker='s', ms=3.5, lw=1.2, label='Backbone (BB)')
    ax.plot(sigmas, y_lse, color=C_ORANGE, ls='-.', marker='^', ms=3.8, lw=1.4, label='LSE-Graph')
    ax.plot(sigmas, y_fix, color=C_PURPLE, ls=':',  marker='d', ms=3.6, lw=1.4, label='Proposed (Fixed σ=0.01)')
    ax.plot(sigmas, y_onl, color=C_GREEN,  ls='-',  marker='o', ms=4.2, lw=1.8, label='Proposed (Online σ̂_V)')
    ax.set_xscale('log')
    ax.set_xlim(3.5e-5, 1.3e-2)
    ax.set_ylim(5.8, 13.6)
    ax.axvline(3e-3, color='#555555', ls=':', lw=0.8)
    ax.text(2.7e-3, 6.02, 'Parity ~3e-3;\nwins at 1e-2', fontsize=5.8, color='#0E5C45', fontweight='bold', ha='center')
    ax.annotate('Online σ̂_V:\n+49.7%→+2.8%\n(geom vs LSE)', xy=(4.75e-5, y_onl[0]), xytext=(1.1e-4, 8.2),
                fontsize=5.9, color='#0E5C45',
                arrowprops=dict(arrowstyle='->', color='#0E5C45', lw=0.8))
    ax.set_title('(a) WECC-243 Dev Noise Sweep (Fault)')
    ax.set_xlabel('PMU Voltage Noise σ_V (pu, log)')
    ax.set_ylabel('Hidden-Bus RMSE (×10⁻³ pu)')
    ax.grid(True, which='both', ls=':', alpha=0.45)
    ax.legend(loc='upper left', frameon=True, framealpha=0.94, ncol=2,
              fontsize=5.8, columnspacing=0.6, handlelength=1.4, borderpad=0.25)

    # --- (b) P0-4 Model-Known Oracle DSE (IEEE 39 Dev, 220-State True ANDES DAE KF-UI) ---
    ax = axes[1]
    bands = ['Mild', 'Moderate', 'Transition', 'Fault']
    bt = p04['best_tier_comparison']
    v_lse = [bt[b]['lse_rms'] * 1e3 for b in bands]
    v_bb  = [bt[b]['bb_rms'] * 1e3 for b in bands]
    v_pr  = [bt[b]['proposed_rms'] * 1e3 for b in bands]
    v_kf  = [bt[b]['oracle_kf_ui_rms'] * 1e3 for b in bands]

    x = np.arange(len(bands))
    w = 0.20
    ax.bar(x - 1.5*w, v_lse, w, color=C_ORANGE, hatch='...', edgecolor='#222', lw=0.45, label='LSE-Graph')
    ax.bar(x - 0.5*w, v_bb,  w, color=C_VERM,   hatch='///', edgecolor='#222', lw=0.45, label='Backbone (BB)')
    ax.bar(x + 0.5*w, v_pr,  w, color=C_GREEN,  hatch='',    edgecolor='#222', lw=0.55, label='Proposed (No Params)')
    ax.bar(x + 1.5*w, v_kf,  w, color=C_BLUE,   hatch='\\\\\\', edgecolor='#222', lw=0.45, label='Lin. KF-UI (True DAE)')
    ax.set_title('(b) IEEE 39 Dev vs. Lin. True-DAE KF')
    ax.set_xticks(x)
    ax.set_xticklabels(['Mild', 'Mod.', 'Trans.', 'Fault'])
    ax.set_ylabel('Hidden-Bus RMSE (×10⁻³ pu)')
    ax.set_ylim(0, max(max(v_bb), max(v_lse), max(v_kf)) * 1.28)
    ax.grid(True, axis='y', ls=':', alpha=0.45)
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, ncol=1, handlelength=1.4, borderpad=0.3)

    # --- (c) P1-2 Post-Hoc Operational Validation (R9 WECC-243 Fault: 193 Hidden-Bus CDF + Nadir MAE Inset) ---
    ax = axes[2]
    arrs = p12['r9_fault_per_bus_rmse_arrays']
    styles = [
        ('bb',   'BB',        C_VERM,   '--'),
        ('lse',  'LSE-Graph', C_ORANGE, '-.'),
        ('gru',  'GRU-SHRED', C_PURPLE, ':'),
        ('port', 'Proposed',  C_GREEN,  '-'),
    ]
    for m, lbl, col, ls in styles:
        s = np.sort(np.asarray(arrs[m]) * 1e3)
        cdf = np.arange(1, len(s) + 1) / len(s)
        lw = 1.8 if m == 'port' else 1.25
        ax.plot(s, cdf, color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 1.03)
    ax.set_title('(c) R9 Fault Per-Bus CDF & Nadir MAE')
    ax.set_xlabel('Per-Bus Hidden RMSE (×10⁻³ pu)')
    ax.set_ylabel('Empirical CDF (193 Buses)')
    ax.grid(True, ls=':', alpha=0.45)
    ax.legend(loc='center right', bbox_to_anchor=(0.99, 0.72), frameon=True,
              framealpha=0.94, handlelength=1.5, borderpad=0.25)

    # Inset: Per-bus Voltage Nadir MAE (×10⁻³ pu)
    ax_in = inset_axes(ax, width='44%', height='40%', loc='lower right', borderpad=1.0)
    nad = p12['r9_fault_nadir_posthoc']
    nm = ['BB', 'LSE', 'GRU', 'Prop']
    nv = [nad[k]['per_bus_nadir_mae_pu'] * 1e3 for k in ('bb', 'lse', 'gru', 'port')]
    nc = [C_VERM, C_ORANGE, C_PURPLE, C_GREEN]
    ax_in.bar(np.arange(4), nv, color=nc, edgecolor='#222', lw=0.4)
    for j, val in enumerate(nv):
        ax_in.text(j, val + 0.6, f'{val:.1f}', ha='center', va='bottom', fontsize=5.4, fontweight='bold')
    ax_in.set_xticks(np.arange(4))
    ax_in.set_xticklabels(nm, fontsize=5.6)
    ax_in.set_ylim(0, 21.5)
    ax_in.set_title('Nadir MAE (×10⁻³)', fontsize=6.0, pad=1.5)
    ax_in.tick_params(axis='y', labelsize=5.5)
    ax_in.grid(True, axis='y', ls=':', alpha=0.4)

    fig.tight_layout(w_pad=1.1)
    out = OUT_DIR / 'fig3_noise_oracle_cdf.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
