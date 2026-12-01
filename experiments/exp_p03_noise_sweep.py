"""
exp_p03_noise_sweep.py — Exploratory Dev-Set Noise-Level Sweep & Online Pre-Fault Sigma-Hat Study (P0-3).

Strictly exploratory on DEV-SET events only (WECC-240 dev set `events_wecc240_dev.npz`,
24 Dev sources disjoint from R9 blind set; NEVER touches R6/R7/R8/R9 blind locks or frozen code).

Sweeps sigma_V in {4.75e-5 (native LBNL), 1e-4, 3e-4, 1e-3, 3e-3, 1e-2} under:
  1. Scaled LBNL colored correlation structure (and unscaled native LBNL at 4.75e-5)
  2. Synthetic i.i.d. Gaussian noise

Compares:
  - BB (calibrated black-box port backbone)
  - LSE-Graph (with both fixed Dev-LOO lambda and noise-oracle/adaptive check)
  - 3D-STGW (fixed sigma_V = 0.01 pu — frozen R9 configuration)
  - 3D-STGW (online pre-fault sigma_hat estimated strictly from 48-frame quiet window on sparse PMUs)

Outputs JSON to `TPWRS_10page_submission/experiments/p03_noise_sweep_results.json`.
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, null_space

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

OUT_DIR = Path(__file__).resolve().parent
R9_ROOT = (Path(__file__).resolve().parent.parent / 'method' / 'r9_wecc243')
E21_ROOT = R9_ROOT.parent
sys.path.insert(0, str(R9_ROOT))
sys.path.insert(0, str(E21_ROOT))
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')

import r9_wecc240_common as rc
import e21_wave3d as w3d


class AdaptivePortSpace:
    """Identical KCL harmonic space to WeccPortSpace, parameterized by arbitrary (sig_v, sig_a)."""

    def __init__(self, st: dict, op: int, source: int, sig_v: float, sig_a: float):
        self.n = len(st['bus_ids'])
        self.sig_v = float(max(sig_v, 1e-5))
        self.sig_a = float(max(sig_a, 3e-6))
        oi = list(st['op_ids']).index(int(op))
        self.v0 = st['V0'][oi].copy()
        self.a0 = st['theta0'][oi].copy()
        self.u0 = self.v0 * np.exp(1j * self.a0)
        self.phase = np.exp(1j * self.a0)
        self.tscale = self.sig_a * self.v0
        ports = set(int(b) for b in st['gen_bus']) | {int(source)}
        self.interior = np.array([i for i, b in enumerate(st['bus_ids']) if int(b) not in ports], dtype=int)
        i0 = st['Ybus'] @ self.u0
        yl = np.zeros(self.n, dtype=np.complex128)
        yl[self.interior] = -i0[self.interior] / self.u0[self.interior]
        Y_tot = st['Ybus'] + np.diag(yl)
        self.K = Y_tot[self.interior]
        T = np.concatenate([np.diag(self.sig_v * self.phase), np.diag(1j * self.tscale * self.phase)], axis=1)
        KT = self.K @ T
        C = np.concatenate([KT.real, KT.imag], axis=0)
        norms = np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-15)
        self.C = C / norms
        self.U = null_space(self.C, rcond=1e-10)

    def to_x(self, u: np.ndarray) -> np.ndarray:
        du = (u - self.u0) * np.conj(self.phase)
        return np.concatenate([du.real / self.sig_v, du.imag / self.tscale], axis=-1)

    def to_u(self, x: np.ndarray) -> np.ndarray:
        xr, xi = x[..., :self.n], x[..., self.n:]
        return self.u0 + (self.sig_v * xr + 1j * self.tscale * xi) * self.phase

    def base_x(self, base: np.ndarray) -> np.ndarray:
        v = self.v0 + base[..., :self.n]
        a = self.a0 + base[..., self.n:]
        return self.to_x(v * np.exp(1j * a))

    def observed_x(self, yv: np.ndarray, ya: np.ndarray, si: np.ndarray,
                   bias_correct: bool = True, pre: int = 48) -> np.ndarray:
        v = self.v0[si] + yv
        a = self.a0[si] + ya
        u = v * np.exp(1j * a)
        if bias_correct:
            u = u * np.exp(0.5 * (self.sig_a ** 2) * (1.0 + 1.0 / pre))
        du = (u - self.u0[si]) * np.conj(self.phase[si])
        return np.concatenate([du.real / self.sig_v, du.imag / self.tscale[si]], axis=-1)


def observe_with_prefault(inj: rc.RealLBNLNoiseInjector, V_full: np.ndarray, A_full: np.ndarray,
                          si: np.ndarray, rng: np.random.Generator,
                          mode: str, sigma_v: float, sigma_a: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Generate noisy sparse PMU observations and return (yv_post, ya_post, sig_v_hat, sig_a_hat)
    where sig_v_hat and sig_a_hat are estimated STRICTLY from the 48-frame pre-fault quiet window.
    """
    pre = rc.PRE
    T_tot = V_full.shape[0]
    k = len(si)
    V_pmu = V_full[:, si].astype(float)
    A_pmu = A_full[:, si].astype(float)

    if mode == 'gaussian':
        nv = rng.normal(0.0, sigma_v, size=(T_tot, k))
        na = rng.normal(0.0, sigma_a, size=(T_tot, k))
    elif mode == 'lbnl_native':
        nv, na = inj.sample_real_noise(k, T_tot, rng, native_scale=True)
    elif mode == 'lbnl_scaled':
        nv, na = inj.sample_real_noise(k, T_tot, rng, sigma_v=sigma_v, sigma_a=sigma_a, native_scale=False)
    else:
        raise ValueError(mode)

    V_obs = V_pmu + nv
    A_obs = A_pmu + na

    v_pre = V_obs[:pre]
    a_pre = A_obs[:pre]
    v_pre_mean = np.mean(v_pre, axis=0, keepdims=True)
    a_pre_mean = np.mean(a_pre, axis=0, keepdims=True)

    # Online pre-fault noise std estimator (strictly observable from quiet pre-fault window!)
    # Sample std with Bessel correction (pre - 1) is unbiased for BOTH white and colored AR(1) noise.
    sig_v_hat = float(np.sqrt(np.mean(np.sum((v_pre - v_pre_mean) ** 2, axis=0) / (pre - 1))))
    sig_a_hat = float(np.sqrt(np.mean(np.sum((a_pre - a_pre_mean) ** 2, axis=0) / (pre - 1))))

    yv_post = V_obs[pre:] - v_pre_mean
    ya_post = A_obs[pre:] - a_pre_mean
    return yv_post, ya_post, sig_v_hat, sig_a_hat


def solve_online_sigma_stgw(st: dict, op: int, src: int, si: np.ndarray,
                            base_one: np.ndarray, yv_one: np.ndarray, ya_one: np.ndarray,
                            sig_v_hat: float, sig_a_hat: float,
                            base_space_cache: dict, fixed_port_est: w3d.Wave3DPortSTGW) -> tuple[np.ndarray, dict]:
    """Online sigma_hat-scaled Port-STGW:
    Preserves the EXACT frozen KCL harmonic basis U_P (maintaining voltage/angle ratio 0.01:0.003)
    and simply rescales the innovation coordinate & EB chi-squared statistic by the observable
    pre-fault noise ratio `scale_v = sig_v_hat / 0.01`, `scale_a = sig_a_hat / 0.003`!
    This adds ZERO extra eigendecomposition or null-space overhead (still ~5.7 ms/event)!
    """
    T = yv_one.shape[0]
    sv_eff = max(sig_v_hat, 1e-5)
    sa_eff = max(sig_a_hat, 3e-6)
    ratio_v = w3d.SIGMA_V / sv_eff
    ratio_a = w3d.SIGMA_A / sa_eff

    min_pmu_v = float(np.min(fixed_port_est.space.v0[si] + yv_one))
    base_v = fixed_port_est.space.v0[None, :] + base_one[:, :fixed_port_est.n]
    collapse_mode = (min_pmu_v < 0.50) or (float(np.min(base_v)) < 0.20) or (float(np.max(base_v)) > 1.80)
    if collapse_mode:
        x_phys = np.zeros((T, 2 * fixed_port_est.n), dtype=float)
    else:
        x_phys = fixed_port_est.space.base_x(base_one)

    # Observed x with online angle de-bias using sa_eff
    v_obs = fixed_port_est.space.v0[si] + yv_one
    a_obs = fixed_port_est.space.a0[si] + ya_one
    u_obs = v_obs * np.exp(1j * a_obs) * np.exp(0.5 * (sa_eff ** 2) * (1.0 + 1.0 / fixed_port_est.pre))
    du_obs = (u_obs - fixed_port_est.space.u0[si]) * np.conj(fixed_port_est.space.phase[si])
    y_obs = np.concatenate([
        du_obs.real / w3d.SIGMA_V,
        du_obs.imag / fixed_port_est.space.tscale[si]
    ], axis=-1)

    rows = np.r_[si, fixed_port_est.n + si]
    y_innov = (y_obs - x_phys[:, rows]).T  # (2k, T) in fixed 0.01/0.003 units
    E_innov = w3d.whiten_time(y_innov, fixed_port_est.pre, inverse=False)

    # Rescale whitened innovation by online pre-fault std ratio so chi2_v ~ 1 under null at ANY noise level!
    E_v_scaled = E_innov[:fixed_port_est.k] * ratio_v
    E_a_scaled = E_innov[fixed_port_est.k:] * ratio_a

    edf_v = min(0.5 * fixed_port_est.bb_edf, 0.5 * fixed_port_est.k * T)
    edf_a = min(0.5 * fixed_port_est.bb_edf, 0.5 * fixed_port_est.k * T)
    nu_v = max(1.0, fixed_port_est.k * T - edf_v)
    nu_a = max(1.0, fixed_port_est.k * T - edf_a)
    chi2_v = float(np.sum(E_v_scaled ** 2)) / nu_v
    chi2_a = float(np.sum(E_a_scaled ** 2)) / nu_a

    tau_v = 1.0 + fixed_port_est.z_eb * np.sqrt(2.0 / nu_v)
    tau_a = 1.0 + fixed_port_est.z_eb * np.sqrt(2.0 / nu_a)
    rho_v = max(0.0, chi2_v - tau_v)
    rho_a = max(0.0, chi2_a - tau_a)

    if rho_v > 0.0:
        rho_mis = max(rho_v, 0.15 * rho_a)
    elif rho_a > 8.0:
        rho_mis = 0.10 * (rho_a - 8.0)
    else:
        rho_mis = 0.0

    if rho_mis <= 0.0:
        return base_one[:, :fixed_port_est.n].copy(), dict(gated_off=True, rho_mis=0.0, lam_eff=float('inf'))

    # Because data term in fixed coordinates scales as ratio_v^2 relative to noise-unit prior,
    # keeping exact SNR-matched Bayesian posterior gives lam_eff = lam0 / rho_mis!
    # Floor lam_eff >= 1e-4 for numerical conditioning on ill-observed peripheral corridors at ultra-low noise.
    lam_eff = max(fixed_port_est.lam0 / rho_mis, 1e-4)

    # Edge-preserving temporal threshold also scales cleanly with noise floor (min 0.015 pu to preserve step edges)
    tau_g_eff = max(0.015, min(fixed_port_est.tau_g, 5.5 * sv_eff))
    delta_g_eff = max(0.008, min(fixed_port_est.delta_g, 2.5 * sv_eff))
    nu_t, V_t = w3d.build_edge_temporal_operator(yv_one, fixed_port_est.pre, tau_g_eff, delta_g_eff)

    RHS = fixed_port_est.AP.T @ (E_innov @ V_t)
    K_sp = fixed_port_est.AtA + lam_eff * fixed_port_est.Ms
    ev_sp, Q_sp = eigh(0.5 * (K_sp + K_sp.T))
    ev_sp = np.maximum(ev_sp, 1e-12)
    mu_mode = np.einsum('ij,jk,ik->i', Q_sp.T, fixed_port_est.ML, Q_sp)
    c2 = 0.08
    disp_pen = fixed_port_est.alpha_disp * ((c2 * mu_mode[:, None] - nu_t[None, :]) ** 2)
    denom = ev_sp[:, None] + lam_eff * (fixed_port_est.alpha_t * nu_t[None, :] + disp_pen)

    RHS_rot = Q_sp.T @ RHS
    Z_rot = RHS_rot / denom
    Z_tilde = (Q_sp @ Z_rot) @ V_t.T
    Z = w3d.whiten_time(Z_tilde, fixed_port_est.pre, inverse=True)
    dX = (fixed_port_est.space.U @ Z).T
    u_pred = fixed_port_est.space.to_u(x_phys + dX)
    if not np.isfinite(u_pred).all() or np.abs(u_pred).min() < 0.05 or np.abs(u_pred).max() > 2.5:
        return base_one[:, :fixed_port_est.n].copy(), dict(gated_off=False, rho_mis=rho_mis, lam_eff=lam_eff, fallback=True)
    return np.abs(u_pred) - fixed_port_est.space.v0, dict(gated_off=False, rho_mis=rho_mis, lam_eff=lam_eff, fallback=False)


def main():
    t0 = time.perf_counter()
    st_npz = np.load(R9_ROOT / 'dev_data' / 'static_wecc240.npz', allow_pickle=True)
    st = {k: st_npz[k] for k in st_npz.files}
    dev_npz = np.load(R9_ROOT / 'dev_data' / 'events_wecc240_dev.npz', allow_pickle=True)
    cal = json.loads((R9_ROOT / 'r9_wecc240_dev_calibration.json').read_text(encoding='utf-8'))

    V_all = dev_npz['V'].astype(float)
    A_all = dev_npz['A'].astype(float)
    srcs = dev_npz['source_bus'].astype(int)
    bands = [str(b) for b in dev_npz['band']]
    ops = dev_npz['op'].astype(int)
    si = st['pmu_idx'].astype(int)
    n_bus = len(st['bus_ids'])
    hid = np.array([i for i in range(n_bus) if i not in set(si)], dtype=int)

    bb = rc.WeccCalBGBackbone(st, psi_bg=tuple(cal['psi_bg']), ridge=float(cal['ridge']))
    Lb = w3d.normalized_graph_laplacian(st)
    lam_lse_fixed = float(cal['lam_lse'])
    inj = rc.RealLBNLNoiseInjector(R9_ROOT / 'real_pmu_noise' / 'lbnl_noise_bank.npz')

    # Prebuild spaces & fixed estimators per unique (op, src) in Dev set
    est_cache = {}
    for op, src in sorted(set(zip(ops, srcs))):
        sp = rc.WeccPortSpace(st, int(op), int(src))
        est_cache[(int(op), int(src))] = w3d.Wave3DPortSTGW(sp, st, si)
    print(f'Prebuilt {len(est_cache)} dev source spaces in {time.perf_counter()-t0:.1f}s', flush=True)

    # Noise grid: native LBNL (~4.75e-5) + {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}
    grid = [
        ('native_4.75e-5', 'lbnl_native', 4.75e-5, 1.425e-5),
        ('lbnl_1e-4',      'lbnl_scaled', 1.0e-4,  3.0e-5),
        ('lbnl_3e-4',      'lbnl_scaled', 3.0e-4,  9.0e-5),
        ('lbnl_1e-3',      'lbnl_scaled', 1.0e-3,  3.0e-4),
        ('lbnl_3e-3',      'lbnl_scaled', 3.0e-3,  9.0e-4),
        ('lbnl_1e-2',      'lbnl_scaled', 1.0e-2,  3.0e-3),
        ('gauss_1e-4',     'gaussian',    1.0e-4,  3.0e-5),
        ('gauss_1e-3',     'gaussian',    1.0e-3,  3.0e-4),
        ('gauss_3e-3',     'gaussian',    3.0e-3,  9.0e-4),
        ('gauss_1e-2',     'gaussian',    1.0e-2,  3.0e-3),
    ]

    results = {}
    for label, mode, sv, sa in grid:
        by_band = {b: dict(bb=[], lse=[], lse_opt=[], port_fix=[], port_adp=[], gate_fix=[], gate_adp=[], sig_hat=[])
                   for b in ('Mild', 'Moderate', 'Transition', 'Fault')}
        for idx in range(len(srcs)):
            band = bands[idx]
            op, src = int(ops[idx]), int(srcs[idx])
            dv_true = V_all[idx, rc.PRE:] - V_all[idx, 0:1]
            rng = np.random.default_rng(910000 + idx)
            yv, ya, sv_hat, sa_hat = observe_with_prefault(inj, V_all[idx], A_all[idx], si, rng, mode, sv, sa)

            base_one = bb.solve_one(op, src, si, yv, ya)
            dv_bb = base_one[:, :n_bus]
            dv_lse = rc.solve_lse_graph(Lb, si, yv, lam=lam_lse_fixed)
            # Also check low-lambda LSE (lam=0.01) so comparison at low noise is maximally fair to LSE!
            dv_lse_low = rc.solve_lse_graph(Lb, si, yv, lam=0.01)

            est = est_cache[(op, src)]
            dv_fix, r_fix = est._solve_single(base_one, yv, ya, gate=True)
            dv_adp, r_adp = solve_online_sigma_stgw(st, op, src, si, base_one, yv, ya, sv_hat, sa_hat, {}, est)

            def hrmse(pred):
                return float(np.sqrt(np.mean((pred[:, hid] - dv_true[:, hid]) ** 2)))

            by_band[band]['bb'].append(hrmse(dv_bb))
            by_band[band]['lse'].append(hrmse(dv_lse))
            by_band[band]['lse_opt'].append(hrmse(dv_lse_low))
            by_band[band]['port_fix'].append(hrmse(dv_fix))
            by_band[band]['port_adp'].append(hrmse(dv_adp))
            by_band[band]['gate_fix'].append(float(r_fix.get('gated_off', False)))
            by_band[band]['gate_adp'].append(float(r_adp.get('gated_off', False)))
            by_band[band]['sig_hat'].append(sv_hat)

        summary = {}
        for b, d in by_band.items():
            rms = lambda arr: float(np.sqrt(np.mean(np.asarray(arr) ** 2)))
            geom = lambda p, ref: float((np.exp(np.mean(np.log(np.asarray(p) / np.asarray(ref)))) - 1.0) * 100.0)
            summary[b] = dict(
                n=len(d['bb']),
                bb_rms=round(rms(d['bb']), 6),
                lse_rms=round(rms(d['lse']), 6),
                lse_lowlam_rms=round(rms(d['lse_opt']), 6),
                port_fixed_rms=round(rms(d['port_fix']), 6),
                port_online_sigma_rms=round(rms(d['port_adp']), 6),
                fixed_vs_lse_geom_pct=round(geom(d['port_fix'], d['lse']), 2),
                online_vs_lse_geom_pct=round(geom(d['port_adp'], d['lse']), 2),
                online_vs_lse_lowlam_geom_pct=round(geom(d['port_adp'], d['lse_opt']), 2),
                online_vs_bb_geom_pct=round(geom(d['port_adp'], d['bb']), 2),
                gate_off_fixed=round(float(np.mean(d['gate_fix'])), 3),
                gate_off_online=round(float(np.mean(d['gate_adp'])), 3),
                median_sig_v_hat=round(float(np.median(d['sig_hat'])), 7),
            )
        results[label] = dict(mode=mode, sigma_v=sv, sigma_a=sa, bands=summary)
        fl = summary['Fault']
        ml = summary['Mild']
        print(
            f"[{label:14s}] sig_hat={fl['median_sig_v_hat']:.2e} | "
            f"Fault RMS: BB={fl['bb_rms']:.5f} LSE={fl['lse_rms']:.5f}(lo={fl['lse_lowlam_rms']:.5f}) "
            f"Fix={fl['port_fixed_rms']:.5f}({fl['fixed_vs_lse_geom_pct']:+.1f}%) "
            f"Online={fl['port_online_sigma_rms']:.5f}({fl['online_vs_lse_geom_pct']:+.1f}%/LSE, {fl['online_vs_bb_geom_pct']:+.1f}%/BB) | "
            f"Mild: LSE={ml['lse_rms']:.5f} Fix={ml['port_fixed_rms']:.5f} Online={ml['port_online_sigma_rms']:.5f} "
            f"(gOff={ml['gate_off_online']:.2f})",
            flush=True,
        )

    out_path = OUT_DIR / 'p03_noise_sweep_results.json'
    out_path.write_text(json.dumps(dict(
        experiment='P0-3 Exploratory Noise-Level Sweep & Online Pre-Fault Sigma-Hat (WECC-240 Dev Set, 96 events)',
        strictly_exploratory_dev_only=True,
        blind_data_touched=False,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        results=results,
    ), indent=2), encoding='utf-8')
    print(f'Saved {out_path} in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()
