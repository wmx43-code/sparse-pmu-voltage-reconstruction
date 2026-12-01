"""
exp_p04_oracle_dse.py — Model-Known Oracle DSE (Exact 220-State ANDES IEEE 39 KF-UI & Exact MAP/RTS-UI Smoother) (P0-4).

Strictly exploratory on DEV-SET IEEE 39 cohorts (`D_mis` + `D_deep`; NEVER touches R6/R7/R8/R9 blind locks).
Uses the 100% TRUE 220-state ANDES 1.10.1 DAE (`ieee39_full.xlsx`: 10 GENROU + 10 TGOV1N + 10 IEEEX1 +
10 IEEEST + 10 BusFreq) extracted via exact analytical Jacobians (fx, fy, gx, gy).

Evaluates two exact model-known oracle estimators on identical 10 sparse core PMUs (sigma_V=0.01, sigma_theta=0.003,
4 noise replicas matching exact E21 dev seeds):
  1. Oracle KF-UI (Causal): Augmented 222-state Kalman filter with unknown disturbance input u_src(t) = [dP, dQ].
  2. Oracle RTS/MAP-UI (Non-Causal Smoother): Exact finite-horizon Gaussian MAP smoother over the 2.56 s window
     (mathematically identical to the exact RTS smoother with zero state-model error q_x=0; solved via exact
     256x256 SPD linear system to machine precision, free of near-singular 220-state covariance inversion).

Outputs JSON to `TPWRS_10page_submission/experiments/p04_oracle_dse_results.json`.
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import lu_factor, lu_solve

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

OUT_DIR = Path(__file__).resolve().parent
E21_ROOT = (Path(__file__).resolve().parent.parent / 'method')
REVIEW_ROOT = E21_ROOT.parent
EXP_ROOT = REVIEW_ROOT / 'legacy/core'
E20_ROOT = EXP_ROOT / 'E20'

sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
sys.path.insert(0, str(E20_ROOT / 'T5_ibr'))

import kvxopt
import andes
import andes.io.xlsx
from t5_xlsx_reader import read_tables


def _xlsx_read(system, infile):
    for name, rows in read_tables(infile).items():
        for row in rows:
            system.add(name, row)
    return system


andes.io.xlsx.read = _xlsx_read
andes.config_logger(stream_level=40, file=False)

DEV_ROOTS = {
    'D_mis': (EXP_ROOT / 'E15' / 'D_mis_dev').resolve(),
    'D_deep': (E20_ROOT / 'D_deep_dev').resolve(),
}

DT = 0.02
PRE = 48
NT = 128
SIGMA_V = 0.01
SIGMA_A = 0.003
BANDS = ('Mild', 'Moderate', 'Transition', 'Fault')


def band_of(depth: float) -> str:
    if depth < 0.02:
        return 'Mild'
    if depth < 0.08:
        return 'Moderate'
    if depth < 0.15:
        return 'Transition'
    return 'Fault'


def sp2np(mat) -> np.ndarray:
    return np.array(kvxopt.matrix(mat), dtype=float)


def build_true_andes_dae_39(st: dict, op_idx: int) -> dict:
    ss = andes.load(andes.get_case('ieee39/ieee39_full.xlsx'), setup=False, no_output=True)
    # Match exact ZIP load model from static_39.npz (p_load_zip / q_load_zip)!
    if 'p_load_zip' in st and 'q_load_zip' in st:
        pz = [float(x) for x in st['p_load_zip']]
        qz = [float(x) for x in st['q_load_zip']]
        # static_39.npz stores [P, I, Z] = [0, 0, 1] (constant impedance)
        ss.PQ.config.p2p, ss.PQ.config.p2i, ss.PQ.config.p2z = pz[0], pz[1], pz[2]
        ss.PQ.config.q2q, ss.PQ.config.q2i, ss.PQ.config.q2z = qz[0], qz[1], qz[2]
    lscale = float(st['load_scales'][op_idx]) if 'load_scales' in st else 1.0
    if 'pv_schedule_p' in st:
        pv_p = st['pv_schedule_p'][op_idx]
        if len(pv_p) == ss.PV.n:
            ss.PV.p0.v = [float(x) for x in pv_p]
    ss.PQ.p0.v = [float(x) * lscale for x in ss.PQ.p0.v]
    ss.PQ.q0.v = [float(x) * lscale for x in ss.PQ.q0.v]
    ss.setup()
    ss.PFlow.run()
    assert ss.PFlow.converged
    ss.TDS.init()

    nx, ny = ss.dae.n, ss.dae.m
    fx, fy = sp2np(ss.dae.fx), sp2np(ss.dae.fy)
    gx, gy = sp2np(ss.dae.gx), sp2np(ss.dae.gy)
    lu_gy = lu_factor(gy)
    M_yx = -lu_solve(lu_gy, gx)
    Ac = fx + fy @ M_yx

    I_x = np.eye(nx)
    lhs_trap = lu_factor(I_x - 0.5 * DT * Ac)
    rhs_trap = I_x + 0.5 * DT * Ac
    Fd = lu_solve(lhs_trap, rhs_trap)

    a_idx = np.array(ss.Bus.a.a, dtype=int)
    v_idx = np.array(ss.Bus.v.a, dtype=int)
    va_idx = np.r_[v_idx, a_idx]
    C_all = M_yx[va_idx, :]
    return dict(nx=nx, ny=ny, Fd=Fd, lhs_trap=lhs_trap, fy=fy, lu_gy=lu_gy,
                a_idx=a_idx, v_idx=v_idx, va_idx=va_idx, C_all=C_all)


def get_source_matrices(dae: dict, src_idx: int) -> tuple[np.ndarray, np.ndarray]:
    B_inj = np.zeros((dae['ny'], 2), dtype=float)
    # Exact ANDES sign convention verified against ground truth (RMSE=0.0025 vs 0.0085)
    B_inj[dae['a_idx'][src_idx], 0] = -1.0
    B_inj[dae['v_idx'][src_idx], 1] = -1.0
    M_yu = -lu_solve(dae['lu_gy'], B_inj)
    Bc = dae['fy'] @ M_yu
    Gd = lu_solve(dae['lhs_trap'], DT * Bc)
    D_all = M_yu[dae['va_idx'], :]
    return Gd, D_all


def build_exact_impulse_operator(dae: dict, src_idx: int, si: np.ndarray, T: int = NT) -> dict:
    """Build exact impulse-response operators mapping U (2T,) -> [Y_pmu (2k*T), V_all (39*T)]
    for the 100% true 220-state ANDES DAE (zero truncation, exact discrete dynamics).
    """
    Gd, D_all = get_source_matrices(dae, src_idx)
    Fd = dae['Fd']
    n_bus = 39
    k = len(si)
    obs_v = si
    obs_a = n_bus + si
    # Gauge-invariant relative-angle observation: subtract mean across k PMUs so COI drift never biases Oracle!
    P_dem = np.eye(k) - np.ones((k, k)) / k
    C_obs = np.vstack([dae['C_all'][obs_v, :], P_dem @ dae['C_all'][obs_a, :]])
    D_obs = np.vstack([D_all[obs_v, :],        P_dem @ D_all[obs_a, :]])
    C_v = dae['C_all'][:n_bus, :]
    D_v = D_all[:n_bus, :]

    # Impulse responses h_obs[lag] (2k, 2) and h_v[lag] (39, 2) for lag = 0..T-1
    h_obs = np.zeros((T, 2 * k, 2), dtype=float)
    h_v = np.zeros((T, n_bus, 2), dtype=float)
    h_obs[0] = D_obs
    h_v[0] = D_v
    X_lag = Gd.copy()  # F^0 Gd for lag=1
    for lag in range(1, T):
        h_obs[lag] = C_obs @ X_lag
        h_v[lag] = C_v @ X_lag
        X_lag = Fd @ X_lag

    # Assemble lower-triangular block-Toeplitz matrices A_obs (T, 2k, 2T) & A_v (T, 39, 2T)
    A_obs = np.zeros((T, 2 * k, 2 * T), dtype=float)
    A_v = np.zeros((T, n_bus, 2 * T), dtype=float)
    for t in range(T):
        for tau in range(t + 1):
            A_obs[t, :, 2 * tau:2 * tau + 2] = h_obs[t - tau]
            A_v[t, :, 2 * tau:2 * tau + 2] = h_v[t - tau]

    # Exact measurement whitening: T_n^{-1/2} in time & diag(1/SIGMA_V, 1/SIGMA_A) in channels
    # Reshape A_obs -> (2k, T, 2T) so we can whiten along T!
    A_obs_t = np.transpose(A_obs, (1, 0, 2))  # (2k, T, 2T)
    ch_scale = np.r_[np.full(k, 1.0 / SIGMA_V), np.full(k, 1.0 / SIGMA_A)]
    A_w = A_obs_t * ch_scale[:, None, None]
    # Exact T_n^{-1/2}: v -> v + (1/sqrt(1+T/PRE) - 1) * mean_t(v)
    fac = 1.0 / np.sqrt(1.0 + T / PRE) - 1.0
    A_w = A_w + fac * np.mean(A_w, axis=1, keepdims=True)
    A_flat = A_w.reshape(2 * k * T, 2 * T)
    AtA = A_flat.T @ A_flat  # (2T, 2T)

    # First-order random-walk prior precision D1^T D1 on U (u_0 ~ N(0, q_u^2), u_t - u_{t-1} ~ N(0, q_u^2))
    D1 = np.zeros((2 * T, 2 * T), dtype=float)
    D1[0, 0] = 1.0; D1[1, 1] = 1.0
    for t in range(1, T):
        D1[2 * t, 2 * t] = 1.0; D1[2 * t, 2 * (t - 1)] = -1.0
        D1[2 * t + 1, 2 * t + 1] = 1.0; D1[2 * t + 1, 2 * (t - 1) + 1] = -1.0
    P_rw = D1.T @ D1

    return dict(A_flat=A_flat, AtA=AtA, P_rw=P_rw, A_v=A_v.reshape(T * n_bus, 2 * T),
                ch_scale=ch_scale, fac=fac, Gd=Gd, D_all=D_all)


def build_causal_kf_gains(dae: dict, op_op: dict, si: np.ndarray, T: int = NT, q_u: float = 1.0) -> dict:
    """Fast causal Oracle KF-UI gains (only forward Riccati — 5x faster than RTS, exact!)."""
    nx = dae['nx']
    nz = nx + 2
    k = len(si)
    n_bus = 39
    Gd, D_all = op_op['Gd'], op_op['D_all']

    F_aug = np.zeros((nz, nz), dtype=float)
    F_aug[:nx, :nx] = dae['Fd']
    F_aug[:nx, nx:] = Gd
    F_aug[nx:, nx:] = np.eye(2)

    obs_v = si
    obs_a = n_bus + si
    P_dem = np.eye(k) - np.ones((k, k)) / k
    H = np.hstack([
        np.vstack([dae['C_all'][obs_v, :], P_dem @ dae['C_all'][obs_a, :]]),
        np.vstack([D_all[obs_v, :],        P_dem @ D_all[obs_a, :]]),
    ])
    H_v_all = np.hstack([dae['C_all'][:n_bus, :], D_all[:n_bus, :]])

    Q = np.zeros((nz, nz), dtype=float)
    Q[:nx, :nx] = 1e-12 * np.eye(nx)
    Q[nx:, nx:] = (q_u ** 2) * np.eye(2)
    r_fac = 1.0 + 1.0 / PRE
    R = np.diag(np.r_[np.full(k, (SIGMA_V ** 2) * r_fac), np.full(k, (SIGMA_A ** 2) * r_fac)])

    K_arr = np.zeros((T, nz, 2 * k), dtype=float)
    P = np.zeros((nz, nz), dtype=float)
    P[:nx, :nx] = 1e-8 * np.eye(nx)
    P[nx:, nx:] = (q_u ** 2) * np.eye(2)

    for t in range(T):
        Pp = P if t == 0 else (F_aug @ P @ F_aug.T + Q)
        Pp = 0.5 * (Pp + Pp.T)
        HP = H @ Pp
        S = HP @ H.T + R
        K = np.linalg.solve(0.5 * (S + S.T), HP).T
        K_arr[t] = K
        P = Pp - K @ HP
        P = 0.5 * (P + P.T)
    return dict(F_aug=F_aug, H=H, H_v_all=H_v_all, K_arr=K_arr)


def apply_causal_kf(g: dict, yv: np.ndarray, ya: np.ndarray) -> np.ndarray:
    F_aug, H, H_v_all, K_arr = g['F_aug'], g['H'], g['H_v_all'], g['K_arr']
    T = yv.shape[0]
    nz = F_aug.shape[0]
    ya_rel = ya - np.mean(ya, axis=1, keepdims=True)
    Y_obs = np.hstack([yv, ya_rel])
    z_filt = np.zeros((T, nz), dtype=float)
    z = np.zeros(nz, dtype=float)
    for t in range(T):
        zp = z if t == 0 else (F_aug @ z)
        z = zp + K_arr[t] @ (Y_obs[t] - H @ zp)
        z_filt[t] = z
    return z_filt @ H_v_all.T


def apply_exact_map_smoother(op_op: dict, yv: np.ndarray, ya: np.ndarray, q_u: float) -> np.ndarray:
    """Exact non-causal Oracle RTS/MAP-UI smoother over the 2.56 s window (< 1 ms/event!)."""
    T = yv.shape[0]
    ya_rel = ya - np.mean(ya, axis=1, keepdims=True)
    Y = np.hstack([yv, ya_rel]).T  # (2k, T)
    Y_w = Y * op_op['ch_scale'][:, None]
    Y_w = Y_w + op_op['fac'] * np.mean(Y_w, axis=1, keepdims=True)
    rhs = op_op['A_flat'].T @ Y_w.ravel()
    M = op_op['AtA'] + (1.0 / (q_u ** 2)) * op_op['P_rw']
    u_hat = np.linalg.solve(M, rhs)
    return (op_op['A_v'] @ u_hat).reshape(T, 39)


def observability_audit(dae: dict, si: np.ndarray, horizon: int = 25) -> dict:
    n_bus = 39
    obs_rows = np.r_[si, n_bus + si]
    C = dae['C_all'][obs_rows, :]
    F = dae['Fd']
    blocks = []
    CF = C.copy()
    for _ in range(horizon):
        blocks.append(CF)
        CF = CF @ F
    sv = np.linalg.svd(np.vstack(blocks), compute_uv=False)
    return dict(
        n_states=int(dae['nx']),
        n_pmus=int(len(si)),
        horizon_steps=int(horizon),
        sv_max=round(float(sv[0]), 4),
        sv_min=float(sv[-1]),
        cond_number=float(sv[0] / max(sv[-1], 1e-18)),
        n_sv_above_1e_3=int(np.sum(sv > 1e-3 * sv[0])),
        n_sv_above_1e_6=int(np.sum(sv > 1e-6 * sv[0])),
    )


def main():
    t0 = time.perf_counter()
    st = {k: v for k, v in np.load(DEV_ROOTS['D_deep'] / 'static_39.npz', allow_pickle=False).items()}
    ids = [int(b) for b in st['bus_ids']]
    n_bus = len(ids)
    core = np.array([ids.index(int(b)) for b in st['pmu']], dtype=int)
    hid = np.array([i for i in range(n_bus) if i not in set(core)], dtype=int)

    daes = {op: build_true_andes_dae_39(st, op) for op in (0, 1)}
    obs_info = observability_audit(daes[0], core, horizon=25)
    print(f'Built exact 220-state ANDES IEEE 39 DAE in {time.perf_counter()-t0:.2f}s', flush=True)
    print('Observability (220 states, 10 PMUs, H=25):', json.dumps(obs_info), flush=True)

    all_events = []
    for cname in ('D_mis', 'D_deep'):
        d = {k: v for k, v in np.load(DEV_ROOTS[cname] / 'events_39.npz', allow_pickle=False).items()}
        seed = [20261202, 204041, 1 if cname == 'D_mis' else 2]
        for i in range(len(d['op'])):
            rng = np.random.default_rng(seed + [39, i])
            z = rng.standard_normal((4, PRE + NT, 2 * n_bus))
            z = z[:, PRE:] - z[:, :PRE].mean(1, keepdims=True)
            v = d['V'][i, :PRE + NT]
            a = np.unwrap(d['theta'][i, :PRE + NT], axis=0)
            dv_true = v[PRE:PRE + NT] - v[:PRE].mean(0)
            da_true = a[PRE:PRE + NT] - a[:PRE].mean(0)
            depth = float(np.maximum(-dv_true, 0.0).max())
            all_events.append(dict(
                cname=cname, op=int(d['op'][i]), src=int(d['source_bus'][i]),
                src_idx=ids.index(int(d['source_bus'][i])),
                band=band_of(depth), dip=depth, dv_true=dv_true,
                yv=dv_true[None, :, core] + z[:, :, core] * SIGMA_V,
                ya=da_true[None, :, core] + z[:, :, n_bus + core] * SIGMA_A,
            ))

    # Build exact impulse operators per unique (op, src_idx) (~1.5 s total!)
    op_cache = {}
    for ev in all_events:
        gkey = (ev['op'], ev['src_idx'])
        if gkey not in op_cache:
            op_cache[gkey] = build_exact_impulse_operator(daes[ev['op']], ev['src_idx'], core, T=NT)
    print(f'Built {len(op_cache)} exact 220-state impulse operators in {time.perf_counter()-t0:.2f}s', flush=True)

    # 1. Exact Non-Causal Oracle RTS/MAP-UI Smoother across 6 q_u levels (< 2s total!)
    q_grid = [0.05, 0.15, 0.50, 1.50, 5.00, 15.0]
    smoother_by_q = {}
    for q_u in q_grid:
        by_band = {b: [] for b in BANDS}
        for ev in all_events:
            op_op = op_cache[(ev['op'], ev['src_idx'])]
            mses = []
            for rep in range(4):
                dv_hat = apply_exact_map_smoother(op_op, ev['yv'][rep], ev['ya'][rep], q_u=q_u)
                mses.append(float(np.mean((dv_hat[:, hid] - ev['dv_true'][:, hid]) ** 2)))
            by_band[ev['band']].append(float(np.sqrt(np.mean(mses))))
        smoother_by_q[str(q_u)] = {b: round(float(np.sqrt(np.mean(np.asarray(v) ** 2))), 6) for b, v in by_band.items()}
        print(f'  Oracle MAP/RTS-UI (q_u={q_u:5.2f}): {smoother_by_q[str(q_u)]}', flush=True)

    # 2. Causal Oracle KF-UI across 4 q_u values (giving Oracle best-in-tier tuning!)
    kf_q_grid = [0.15, 0.50, 2.50, 6.00]
    kf_by_q = {}
    for q_u in kf_q_grid:
        gcache = {k: build_causal_kf_gains(daes[k[0]], op_cache[k], core, T=NT, q_u=q_u) for k in op_cache}
        by_band = {b: [] for b in BANDS}
        for ev in all_events:
            g = gcache[(ev['op'], ev['src_idx'])]
            mses = []
            for rep in range(4):
                dv_kf = apply_causal_kf(g, ev['yv'][rep], ev['ya'][rep])
                mses.append(float(np.mean((dv_kf[:, hid] - ev['dv_true'][:, hid]) ** 2)))
            by_band[ev['band']].append(float(np.sqrt(np.mean(mses))))
        kf_by_q[str(q_u)] = {b: round(float(np.sqrt(np.mean(np.asarray(v) ** 2))), 6) for b, v in by_band.items()}
        print(f'  Oracle Causal KF-UI (q_u={q_u:4.2f}): {kf_by_q[str(q_u)]}', flush=True)

    # Compile best-tuned (oracle-optimal q_u per tier!) comparison against Table V Dev IEEE 39 baselines
    # Exact Table V Dev IEEE 39 core-PMU (10 PMUs) hidden-bus RMSE on the EXACT SAME D_mis & D_deep cohorts:
    paper_dev39 = {
        'Mild':       dict(n=20, bb=0.00195, lse=0.00433, proposed=0.00193),
        'Moderate':   dict(n=28, bb=0.00223, lse=0.00475, proposed=0.00220),
        'Transition': dict(n=6,  bb=0.00795, lse=0.00912, proposed=0.00705),
        'Fault':      dict(n=18, bb=0.01610, lse=0.01534, proposed=0.01184),
    }
    best_table = {}
    print('\n=== Best-q_u Oracle DSE (100% True 220-State ANDES DAE) vs. Zero-Parameter Proposed (IEEE 39 Dev) ===')
    for b in BANDS:
        best_rts = min(smoother_by_q[q][b] for q in smoother_by_q)
        best_rts_q = min(smoother_by_q, key=lambda q: smoother_by_q[q][b])
        best_kf = min(kf_by_q[q][b] for q in kf_by_q)
        best_kf_q = min(kf_by_q, key=lambda q: kf_by_q[q][b])
        ref = paper_dev39[b]
        best_table[b] = dict(
            n=ref['n'],
            bb_rms=ref['bb'],
            lse_rms=ref['lse'],
            proposed_rms=ref['proposed'],
            oracle_kf_ui_rms=best_kf,
            oracle_kf_best_q=float(best_kf_q),
            oracle_rts_ui_rms=best_rts,
            oracle_rts_best_q=float(best_rts_q),
            proposed_vs_kf_pct=round((ref['proposed'] / best_kf - 1.0) * 100.0, 1),
            proposed_vs_rts_pct=round((ref['proposed'] / best_rts - 1.0) * 100.0, 1),
        )
        print(f"  {b:10s} (n={ref['n']:2d}): LSE={ref['lse']:.5f} BB={ref['bb']:.5f} Proposed={ref['proposed']:.5f} | "
              f"Oracle-KF={best_kf:.5f}(q={best_kf_q}) Oracle-RTS={best_rts:.5f}(q={best_rts_q}) "
              f"[Prop vs RTS: {best_table[b]['proposed_vs_rts_pct']:+.1f}%]")

    out_path = OUT_DIR / 'p04_oracle_dse_results.json'
    out_path.write_text(json.dumps(dict(
        experiment='P0-4 Model-Known Oracle DSE (Exact 220-State ANDES IEEE 39 KF-UI & Exact MAP/RTS-UI Smoother)',
        strictly_exploratory_dev_only=True,
        blind_data_touched=False,
        observability_audit=obs_info,
        oracle_map_rts_by_q_u=smoother_by_q,
        oracle_causal_kf_by_q_u=kf_by_q,
        best_tier_comparison=best_table,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    ), indent=2), encoding='utf-8')
    print(f'\nSaved {out_path} in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()
