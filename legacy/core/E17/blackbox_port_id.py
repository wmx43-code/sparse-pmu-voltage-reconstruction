"""E17: Pure Black-Box Local Port Identification (Paper 1 Weak-Form + Hurwitz OE + Direction C EIV)
Plugged into E16 Hybrid Water Model (ZERO DAE Parameters Read Anywhere!).

Two-Stage Black-Box Local Port Identification (Paper 1 §3.1 & §4.2 + Direction C C3):
  Stage 1 (Initialization & Quiet-Window EIV):
    - Estimates measurement noise variances strictly from pre-event quiet window (PRE=48)
      via Direction C's unbiased 2nd-difference estimator (ZERO oracle noise!).
    - Computes C^2 sin^3(pi u) modulating-function weak-form EIV-BCLS initial parameters
      for BOTH channels:
        * Active power P (admittance): (dV_b, dtheta_b) -> dP_g  (with exact AC gauge invariance bA0 === 0)
        * Reactive power Q (Paper 1 impedance/droop): (dQ_g, dtheta_b) -> dV_b
          (remains uniformly well-conditioned even for stiff high-gain AVR / ideal PV buses,
           and stamps directly as an Index-1 DAE block without inversion!)
  Stage 2 (Hurwitz-Parameterized Time-Domain Output-Error Refinement, Paper 1 §4.2):
    - Parameterizes denominator poles strictly Hurwitz (a1 = exp(eta1) > 0, a0 = exp(eta0) > 0)
      with physical passivity bounds (bQ2 <= -1e-4, bQ0 <= 0 for V_imp; bA2 <= -1e-3 for P_adm).
    - Vectorized trapezoidal simulation across all R4 events matches E16's exact discrete-time
      integrator and captures BOTH the t=0+ instantaneous reactance jump AND the 0.2-3 Hz
      electromechanical / AVR / governor dynamics!
  Stage 3 (Paper 1 Selective Abstention / Safety Gate):
    - Event-level R4 holdout split (18 train / 6 validation events from unseen R4 sources,
      ZERO R5 touched!) scored in weak-form projected space (immune to white-noise feedthrough)
      + 1-by-1 closed-loop stability gate against the R4 PMU-LOO calibrated water background.
    - Rejected nodes safely fall back to the calibrated water background!
"""
from pathlib import Path
import sys, json
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares

_EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_EXP_ROOT / 'E14'))
from gls_risk import *
sys.path.insert(0, str(_EXP_ROOT / 'E16'))
from method_b_hybrid_node_dae import map_generator_dae_indices

OUT = Path(__file__).resolve().parent
R4 = _EXP_ROOT / 'E14_dev' / 'R4_dev'
R5 = _EXP_ROOT / 'E15' / 'D_mis_dev'
BG_JSON = _EXP_ROOT / 'E16' / 'Unified_Hybrid_Experiments' / 'calibrated_bg_params.json'


def simpson_weights(n_pts: int, dt: float) -> np.ndarray:
    if n_pts % 2 == 1:
        w = np.ones(n_pts, dtype=float)
        w[1:-1:2] = 4.0; w[2:-2:2] = 2.0
        return w * (dt / 3.0)
    w = np.zeros(n_pts, dtype=float)
    w[:-1] = simpson_weights(n_pts - 1, dt)
    w[-2] += 0.5 * dt; w[-1] += 0.5 * dt
    return w


def build_c2_modulating_matrices(t_win: np.ndarray, n_harmonics: int = 6):
    t0, t1 = float(t_win[0]), float(t_win[-1])
    T = t1 - t0; dt = float(t_win[1] - t_win[0])
    K = len(t_win); u = (t_win - t0) / T
    q = simpson_weights(K, dt)
    s = np.sin(np.pi * u); c = np.cos(np.pi * u)
    env = s ** 3
    denv = 3.0 * np.pi * (s ** 2) * c
    d2env = 3.0 * (np.pi ** 2) * (2.0 * s * (c ** 2) - (s ** 3))
    int_env = float(q @ env)

    W0_rows, W1_rows, W2_rows = [], [], []
    for k in range(1, n_harmonics + 1):
        w_k = 2.0 * np.pi * k
        for kind in ('sin', 'cos'):
            if kind == 'sin':
                b = np.sin(w_k * u); db = w_k * np.cos(w_k * u); d2b = -(w_k ** 2) * b
            else:
                b = np.cos(w_k * u); db = -w_k * np.sin(w_k * u); d2b = -(w_k ** 2) * b
            raw0 = env * b
            raw1 = (denv * b + env * db) / T
            raw2 = (d2env * b + 2.0 * denv * db + env * d2b) / (T ** 2)
            cm = float(q @ raw0) / int_env
            phi = raw0 - cm * env
            dphi = raw1 - cm * (denv / T)
            d2phi = raw2 - cm * (d2env / (T ** 2))
            nrm = float(np.sqrt(q @ (phi ** 2)))
            W0_rows.append(q * phi / nrm)
            W1_rows.append(-q * dphi / nrm)
            W2_rows.append(q * d2phi / nrm)
    return np.vstack(W0_rows), np.vstack(W1_rows), np.vstack(W2_rows)


def estimate_quiet_noise_vars(V_pre, A_pre, P_pre, Q_pre):
    def var_d2(arr):
        d2 = np.diff(arr, n=2, axis=1)
        return float(max(0.0, np.mean(np.var(d2, axis=1, ddof=1)) / 6.0))
    return dict(vV=var_d2(V_pre), vA=var_d2(A_pre), vP=var_d2(P_pre), vQ=var_d2(Q_pre))


def build_channel_weak_matrices(dY_ev, dU1_ev, dA_ev, W0, W1, W2, order=2):
    X_list, y_list = [], []
    for k in range(len(dY_ev)):
        Y = dY_ev[k]; U1 = dU1_ev[k]; A = dA_ev[k]
        if order == 2:
            y_k = W2 @ Y
            X_list.append(np.column_stack([-(W1 @ Y), -(W0 @ Y), W2 @ U1, W1 @ U1, W0 @ U1, W2 @ A, W1 @ A]))
        else:
            y_k = W1 @ Y
            X_list.append(np.column_stack([-(W0 @ Y), W1 @ U1, W0 @ U1, W1 @ A]))
        y_list.append(y_k)
    return np.vstack(X_list), np.concatenate(y_list)


def exact_eiv_noise_moments(W0, W1, W2, vY, vU1, vA, n_windows, order=2):
    G00 = float(np.sum(W0 * W0)); G11 = float(np.sum(W1 * W1)); G22 = float(np.sum(W2 * W2))
    G01 = float(np.sum(W0 * W1)); G02 = float(np.sum(W0 * W2)); G12 = float(np.sum(W1 * W2))
    if order == 2:
        S_NN = np.zeros((7, 7)); S_Ny = np.zeros(7)
        S_NN[0, 0] = vY * G11; S_NN[1, 1] = vY * G00; S_NN[0, 1] = S_NN[1, 0] = vY * G01
        S_Ny[0] = -vY * G12; S_Ny[1] = -vY * G02
        S_NN[2, 2] = vU1 * G22; S_NN[3, 3] = vU1 * G11; S_NN[4, 4] = vU1 * G00
        S_NN[2, 3] = S_NN[3, 2] = vU1 * G12; S_NN[2, 4] = S_NN[4, 2] = vU1 * G02; S_NN[3, 4] = S_NN[4, 3] = vU1 * G01
        S_NN[5, 5] = vA * G22; S_NN[6, 6] = vA * G11; S_NN[5, 6] = S_NN[6, 5] = vA * G12
    else:
        S_NN = np.zeros((4, 4)); S_Ny = np.zeros(4)
        S_NN[0, 0] = vY * G00; S_Ny[0] = -vY * G01
        S_NN[1, 1] = vU1 * G11; S_NN[2, 2] = vU1 * G00; S_NN[1, 2] = S_NN[2, 1] = vU1 * G01
        S_NN[3, 3] = vA * G11
    return n_windows * S_NN, n_windows * S_Ny


def fit_channel_weak_eiv(dY_ev, dU1_ev, dA_ev, t_win, vY, vU1, vA, *,
                         order=2, n_harmonics=6, use_eiv=True, ridge_rel=1e-5, eiv_cap=0.75, precomp=None):
    K = len(t_win); K_half = (K // 2) | 1
    if precomp is None:
        W0, W1, W2 = build_c2_modulating_matrices(t_win, n_harmonics=n_harmonics)
        W0_h, W1_h, W2_h = build_c2_modulating_matrices(t_win[:K_half], n_harmonics=max(3, n_harmonics // 2))
        W0_t, W1_t, W2_t = build_c2_modulating_matrices(t_win[K - K_half:], n_harmonics=max(3, n_harmonics // 2))
    else:
        (W0, W1, W2), (W0_h, W1_h, W2_h), (W0_t, W1_t, W2_t) = precomp

    X1, y1 = build_channel_weak_matrices(dY_ev, dU1_ev, dA_ev, W0, W1, W2, order=order)
    X2, y2 = build_channel_weak_matrices(dY_ev[:, :K_half], dU1_ev[:, :K_half], dA_ev[:, :K_half], W0_h, W1_h, W2_h, order=order)
    X3, y3 = build_channel_weak_matrices(dY_ev[:, K - K_half:], dU1_ev[:, K - K_half:], dA_ev[:, K - K_half:], W0_t, W1_t, W2_t, order=order)
    X = np.vstack([X1, X2, X3]); y = np.concatenate([y1, y2, y3])

    col_scale = np.sqrt(np.mean(X ** 2, axis=0))
    col_scale = np.where(col_scale > 1e-12, col_scale, 1.0)
    Xs = X / col_scale[None, :]
    G = Xs.T @ Xs; rhs = Xs.T @ y

    if use_eiv and (vY > 0 or vU1 > 0 or vA > 0):
        n_ev = len(dY_ev)
        N1, n1 = exact_eiv_noise_moments(W0, W1, W2, vY, vU1, vA, n_ev, order=order)
        N2, n2 = exact_eiv_noise_moments(W0_h, W1_h, W2_h, vY, vU1, vA, n_ev, order=order)
        N3, n3 = exact_eiv_noise_moments(W0_t, W1_t, W2_t, vY, vU1, vA, n_ev, order=order)
        S_NN = (N1 + N2 + N3) / np.outer(col_scale, col_scale)
        S_Ny = (n1 + n2 + n3) / col_scale
        G_reg = G + ridge_rel * np.trace(G) / len(G) * np.eye(len(G))
        eigvals, eigvecs = np.linalg.eigh(G_reg)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-15))) @ eigvecs.T
        max_ratio = float(np.max(np.linalg.eigvalsh(inv_sqrt @ S_NN @ inv_sqrt)))
        alpha_eiv = 1.0 if max_ratio <= eiv_cap else (eiv_cap / max_ratio)
        G_eff = G_reg - alpha_eiv * S_NN; rhs_eff = rhs - alpha_eiv * S_Ny
        gamma_snr = 1.0 / max(max_ratio, 1e-12)
    else:
        G_eff = G + ridge_rel * np.trace(G) / len(G) * np.eye(len(G))
        rhs_eff = rhs; alpha_eiv = 0.0; gamma_snr = np.inf

    theta = np.linalg.solve(G_eff, rhs_eff) / col_scale
    if order == 2:
        a1, a0, b1_2, b1_1, b1_0, bA2, bA1 = theta
        return dict(order=2, a1=float(a1), a0=float(a0), b1_2=float(b1_2), b1_1=float(b1_1), b1_0=float(b1_0),
                    bA2=float(bA2), bA1=float(bA1), bA0=0.0, alpha_eiv=float(alpha_eiv), gamma_snr=float(gamma_snr))
    else:
        a1, b1_1, b1_0, bA1 = theta
        return dict(order=1, a1=float(a1), a0=0.0, b1_2=0.0, b1_1=float(b1_1), b1_0=float(b1_0),
                    bA2=0.0, bA1=float(bA1), bA0=0.0, alpha_eiv=float(alpha_eiv), gamma_snr=float(gamma_snr))


def sim_channel_batch(params, dU1_ev, dA_ev, dt=0.02, substeps=2):
    """Vectorized trapezoidal simulation of 1st- or 2nd-order port block across all events simultaneously."""
    n_ev, T = dU1_ev.shape
    h = dt / substeps
    out = np.zeros((n_ev, T))
    if params['order'] == 2:
        a1, a0 = params['a1'], params['a0']
        b1_2, b1_1, b1_0 = params['b1_2'], params['b1_1'], params['b1_0']
        bA2, bA1 = params['bA2'], params['bA1']
        A = np.array([[-a1, 1.0], [-a0, 0.0]])
        B1 = np.array([b1_1 - a1 * b1_2, b1_0 - a0 * b1_2])
        BA = np.array([bA1 - a1 * bA2, -a0 * bA2])
        M_inv = np.linalg.inv(np.eye(2) - 0.5 * h * A)
        M_step = M_inv @ (np.eye(2) + 0.5 * h * A)
        K1 = h * (M_inv @ B1); KA = h * (M_inv @ BA)
        z = np.zeros((n_ev, 2))
        out[:, 0] = b1_2 * dU1_ev[:, 0] + bA2 * dA_ev[:, 0]
        for k in range(T - 1):
            u0, u1 = dU1_ev[:, k], dU1_ev[:, k + 1]
            a_0, a_1 = dA_ev[:, k], dA_ev[:, k + 1]
            for s in range(substeps):
                f = (s + 0.5) / substeps
                um = (1.0 - f) * u0 + f * u1; am = (1.0 - f) * a_0 + f * a_1
                z = z @ M_step.T + um[:, None] * K1[None, :] + am[:, None] * KA[None, :]
            out[:, k + 1] = z[:, 0] + b1_2 * u1 + bA2 * a_1
    else:
        a1 = params['a1']
        b1_1, b1_0, bA1 = params['b1_1'], params['b1_0'], params['bA1']
        B1 = b1_0 - a1 * b1_1; BA = -a1 * bA1
        lhs = 1.0 + 0.5 * h * a1; rhs = (1.0 - 0.5 * h * a1) / lhs
        K1 = h * B1 / lhs; KA = h * BA / lhs
        z = np.zeros(n_ev)
        out[:, 0] = b1_1 * dU1_ev[:, 0] + bA1 * dA_ev[:, 0]
        for k in range(T - 1):
            u0, u1 = dU1_ev[:, k], dU1_ev[:, k + 1]
            a_0, a_1 = dA_ev[:, k], dA_ev[:, k + 1]
            for s in range(substeps):
                f = (s + 0.5) / substeps
                z = rhs * z + K1 * ((1.0 - f) * u0 + f * u1) + KA * ((1.0 - f) * a_0 + f * a_1)
            out[:, k + 1] = z + b1_1 * u1 + bA1 * a_1
    return out


def fit_oe_hurwitz(dY_ev, dU1_ev, dA_ev, dt=0.02, mode='V_imp', init_p=None, W_proj=None):
    """Paper 1 §4.2 Stage-2 Hurwitz-Parameterized Output-Error refinement (order=2).

    If W_proj is provided (noisy PMU regime): minimizes BOTH weak-form projected residual
    (suppresses input white-noise feedthrough!) and lightly weighted time-domain step-onset fit.
    If W_proj is None (clean DFR): minimizes exact time-domain trajectory residual across all events.
    """
    a1_0 = np.clip(init_p['a1'] if (init_p and 0.2 < init_p['a1'] < 70.0) else 5.0, 0.3, 60.0)
    a0_0 = np.clip(init_p['a0'] if (init_p and 0.2 < init_p['a0'] < 2500.0) else 40.0, 0.3, 2000.0)
    if mode == 'V_imp':
        x0 = np.array([
            np.log(a1_0), np.log(a0_0),
            np.clip(init_p['b1_2'] if init_p else -0.02, -1.5, -2e-4),
            np.clip(init_p['b1_1'] if init_p else -0.1, -400.0, 400.0),
            np.clip(init_p['b1_0'] if init_p else -0.5, -4000.0, 0.0),
            np.clip(init_p['bA2'] if init_p else 0.0, -4.0, 4.0),
            np.clip(init_p['bA1'] if init_p else 0.0, -40.0, 40.0),
        ])
        lb = [np.log(0.25), np.log(0.25), -2.0, -500.0, -5000.0, -5.0, -50.0]
        ub = [np.log(80.0), np.log(4000.0), -1e-4, 500.0, 0.0, 5.0, 50.0]
    else:
        x0 = np.array([
            np.log(a1_0), np.log(a0_0),
            np.clip(init_p['b1_2'] if init_p else 0.0, -400.0, 400.0),
            np.clip(init_p['b1_1'] if init_p else 0.0, -4000.0, 4000.0),
            np.clip(init_p['b1_0'] if init_p else 0.0, -4000.0, 4000.0),
            np.clip(init_p['bA2'] if init_p else -15.0, -1500.0, -0.05),
            np.clip(init_p['bA1'] if init_p else -20.0, -15000.0, 200.0),
        ])
        lb = [np.log(0.25), np.log(0.25), -500.0, -5000.0, -5000.0, -2000.0, -20000.0]
        ub = [np.log(80.0), np.log(4000.0), 500.0, 5000.0, 5000.0, -1e-3, 500.0]
    x0 = np.clip(x0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)

    def unpack(x):
        return dict(order=2, a1=float(np.exp(x[0])), a0=float(np.exp(x[1])),
                    b1_2=float(x[2]), b1_1=float(x[3]), b1_0=float(x[4]),
                    bA2=float(x[5]), bA1=float(x[6]), bA0=0.0)

    if W_proj is None:
        def res(x):
            pred = sim_channel_batch(unpack(x), dU1_ev, dA_ev, dt=dt, substeps=2)
            return (pred[:, 8:] - dY_ev[:, 8:]).ravel()
    else:
        # Noisy PMU regime: optimize weak-form projected residual (eliminates white sensor noise!)
        target_w = dY_ev @ W_proj.T
        def res(x):
            pred = sim_channel_batch(unpack(x), dU1_ev, dA_ev, dt=dt, substeps=2)
            return ((pred @ W_proj.T) - target_w).ravel()

    sol = least_squares(res, x0, bounds=(lb, ub), max_nfev=100, ftol=1e-6, xtol=1e-6)
    out = unpack(sol.x)
    out['alpha_eiv'] = float(init_p['alpha_eiv']) if init_p else 0.0
    out['gamma_snr'] = float(init_p['gamma_snr']) if init_p else np.inf
    return out


def identify_generator_blackbox_ports(st_r4, data_r4, op, *,
                                      noise_spec=None, seed=20261130,
                                      use_eiv=True, n_harmonics=6,
                                      r2_min=0.60, bus_subset=None):
    """Identify pure black-box local port blocks for generators at `op` using ONLY R4 data.

    Two-stage Paper 1 + Direction C pipeline:
      1. Quiet-window noise estimation + C^2 modulating-function weak-form EIV initialization.
      2. Hurwitz-parameterized Output-Error refinement (exact time-domain on clean DFR;
         weak-form projected OE on noisy PMU data to avoid input-noise feedthrough bias!).
      3. R4 internal unseen-source holdout split (18 train / 6 validation events from held-out
         R4 source buses, ZERO R5 touched!) for Paper 1 selective abstention gate.
    """
    idx_op = np.flatnonzero(data_r4['op'] == op)
    srcs_op = data_r4['source_bus'][idx_op]
    # Unseen-source internal R4 validation split: hold out every 4th unique R4 source bus (~6/24 events)
    uniq_src = np.unique(srcs_op)
    val_srcs = set(int(s) for s in uniq_src[::4])
    va_mask = np.array([int(s) in val_srcs for s in srcs_op], dtype=bool)
    tr_mask = ~va_mask

    t_full = data_r4['t']
    dt = float(t_full[1] - t_full[0])
    i_start = PRE - 8; i_end = i_start + 135
    t_win = t_full[i_start:i_end] - t_full[i_start]
    K = len(t_win); K_half = (K // 2) | 1

    W0, W1, W2 = build_c2_modulating_matrices(t_win, n_harmonics=n_harmonics)
    W0_h, W1_h, W2_h = build_c2_modulating_matrices(t_win[:K_half], n_harmonics=max(3, n_harmonics // 2))
    W0_t, W1_t, W2_t = build_c2_modulating_matrices(t_win[K - K_half:], n_harmonics=max(3, n_harmonics // 2))
    precomp = ((W0, W1, W2), (W0_h, W1_h, W2_h), (W0_t, W1_t, W2_t))
    # Build multi-scale projection matrix for noisy-PMU weak-form OE (full + 2 half windows)
    W_proj_full = np.zeros((W0.shape[0] + W0_h.shape[0] + W0_t.shape[0], K))
    W_proj_full[:W0.shape[0], :] = W0
    W_proj_full[W0.shape[0]:W0.shape[0] + W0_h.shape[0], :K_half] = W0_h
    W_proj_full[W0.shape[0] + W0_h.shape[0]:, K - K_half:] = W0_t

    rng = np.random.default_rng(seed + 100 * int(op))
    bus_ids = list(st_r4['bus_ids'])
    gen_buses = [int(b) for b in st_r4['gen_bus']]
    target_set = None if bus_subset is None else set(int(b) for b in bus_subset)

    results = {}
    for gi, b in enumerate(gen_buses):
        ib = bus_ids.index(b)
        V_raw = data_r4['V'][idx_op, :, ib].copy()
        A_raw = np.unwrap(data_r4['theta'][idx_op, :, ib], axis=1)
        P_raw = data_r4['Pg'][idx_op, :, gi].copy()
        Q_raw = data_r4['Qg'][idx_op, :, gi].copy()

        if noise_spec is not None:
            sV, sA, sP, sQ = noise_spec
            V_raw += rng.normal(0.0, sV, V_raw.shape)
            A_raw += rng.normal(0.0, sA, A_raw.shape)
            P_raw += rng.normal(0.0, sP, P_raw.shape)
            Q_raw += rng.normal(0.0, sQ, Q_raw.shape)

        if target_set is not None and b not in target_set:
            results[b] = dict(bus=b, accepted=False, P=None, V_imp=None, reject_reason='not-requested')
            continue

        qvars = estimate_quiet_noise_vars(V_raw[:, :PRE], A_raw[:, :PRE], P_raw[:, :PRE], Q_raw[:, :PRE])
        dV = V_raw[:, i_start:i_end] - V_raw[:, :i_start].mean(axis=1, keepdims=True)
        dA = A_raw[:, i_start:i_end] - A_raw[:, :i_start].mean(axis=1, keepdims=True)
        dP = P_raw[:, i_start:i_end] - P_raw[:, :i_start].mean(axis=1, keepdims=True)
        dQ = Q_raw[:, i_start:i_end] - Q_raw[:, :i_start].mean(axis=1, keepdims=True)

        # Decide whether data has non-negligible sensor noise strictly from quiet-window estimate!
        noisy_regime = (qvars['vV'] > 1e-10 or qvars['vQ'] > 1e-10)
        W_oe = W_proj_full if noisy_regime else None

        def fit_and_validate(dY, dU1, vY, vU1, mode):
            # 1. Train-split fit -> R4 unseen-source validation R^2 (in weak-form space W0)
            init_tr = fit_channel_weak_eiv(
                dY[tr_mask], dU1[tr_mask], dA[tr_mask], t_win, vY, vU1, qvars['vA'],
                order=2, n_harmonics=n_harmonics, use_eiv=use_eiv, precomp=precomp,
            )
            p_tr = fit_oe_hurwitz(dY[tr_mask], dU1[tr_mask], dA[tr_mask], dt=dt, mode=mode, init_p=init_tr, W_proj=W_oe)
            pred_va = sim_channel_batch(p_tr, dU1[va_mask], dA[va_mask], dt=dt, substeps=2)
            # Score in weak-form projected space (immune to high-freq sensor noise!)
            wp = pred_va @ W0.T; wy = dY[va_mask] @ W0.T
            sst_w = float(np.sum(wy ** 2))
            val_r2_w = 1.0 - float(np.sum((wp - wy) ** 2)) / max(sst_w, 1e-18)

            # 2. Full R4-op fit (still ZERO R5!)
            init_full = fit_channel_weak_eiv(
                dY, dU1, dA, t_win, vY, vU1, qvars['vA'],
                order=2, n_harmonics=n_harmonics, use_eiv=use_eiv, precomp=precomp,
            )
            p_full = fit_oe_hurwitz(dY, dU1, dA, dt=dt, mode=mode, init_p=init_full, W_proj=W_oe)
            return dict(params=p_full, val_r2_weak=float(val_r2_w))

        best_P = fit_and_validate(dP, dV, qvars['vP'], qvars['vV'], 'P_adm')
        best_V = fit_and_validate(dV, dQ, qvars['vV'], qvars['vQ'], 'V_imp')
        accepted = (best_P['val_r2_weak'] >= r2_min and best_V['val_r2_weak'] >= r2_min)
        results[b] = dict(bus=b, accepted=accepted, P=best_P, V_imp=best_V, qvars=qvars)
    return results


def build_blackbox_hybrid_descriptor(s, full_d, st, op, bb_buses, bb_ports, bg_params, full_outputs=False):
    """Assemble hybrid descriptor with ZERO ANDES generator DAE equations read!"""
    gen_map = map_generator_dae_indices(s)
    n_x = full_d['original_n']; n_tot = len(full_d['full_mass'])
    nb = len(st['bus_ids']); ng = len(st['gen_bus'])
    oi = int(np.flatnonzero(st['op_ids'] == op)[0])

    # DROP EVERY SINGLE GENERATOR'S ANDES DAE VARIABLES!
    drop = set()
    for b in st['gen_bus']:
        drop.update(gen_map[int(b)])

    keep_orig = np.array([i for i in range(n_tot) if i not in drop], dtype=int)
    pos_map = {int(orig_i): new_i for new_i, orig_i in enumerate(keep_orig)}

    mass_sub = full_d['full_mass'][keep_orig].copy()
    J_sub = full_d['full_J'][np.ix_(keep_orig, keep_orig)].copy()
    U_sub = full_d['full_U'][keep_orig].copy()
    C_sub = (full_d['full_C'][:, keep_orig] if full_outputs else full_d['full_C'][:2 * nb, keep_orig]).copy()

    bus_a_orig = n_x + s.Bus.a.a; bus_v_orig = n_x + s.Bus.v.a
    sgn_p, sgn_q = -1.0, -1.0
    gen_bus_list = [int(b) for b in st['gen_bus']]
    bb_set = set(int(b) for b in bb_buses)

    active_bb = []; water_buses = []
    for b in gen_bus_list:
        if b in bb_set and b in bb_ports and bb_ports[b]['accepted']:
            active_bb.append(b)
        else:
            water_buses.append(b)

    n_bb_vars = sum(bb_ports[b]['P']['params']['order'] + bb_ports[b]['V_imp']['params']['order'] + 1 for b in active_bb)
    n_w_vars = 3 * len(water_buses)
    n_new = len(keep_orig) + n_bb_vars + n_w_vars

    mass = np.zeros(n_new); mass[:len(keep_orig)] = mass_sub
    J = np.zeros((n_new, n_new)); J[:len(keep_orig), :len(keep_orig)] = J_sub
    U = np.zeros((n_new, U_sub.shape[1])); U[:len(keep_orig)] = U_sub
    C = np.zeros((C_sub.shape[0], n_new)); C[:, :len(keep_orig)] = C_sub
    cursor = len(keep_orig)

    # 1. Stamp accepted pure black-box port blocks
    for b in active_bb:
        gi = gen_bus_list.index(b); ib = list(st['bus_ids']).index(b)
        row_ba = pos_map[int(bus_a_orig[ib])]; row_bv = pos_map[int(bus_v_orig[ib])]
        row_qg_out = 2 * nb + gi
        if full_outputs:
            C[row_qg_out, :] = 0.0

        pP = bb_ports[b]['P']['params']
        a1, a0 = pP['a1'], pP['a0']
        bV2, bV1, bV0 = pP['b1_2'], pP['b1_1'], pP['b1_0']
        bA2, bA1 = pP['bA2'], pP['bA1']
        z1, z2 = cursor, cursor + 1; cursor += 2
        mass[z1] = 1.0
        J[z1, z1] = -a1; J[z1, z2] = 1.0
        J[z1, row_bv] = bV1 - a1 * bV2; J[z1, row_ba] = bA1 - a1 * bA2
        mass[z2] = 1.0
        J[z2, z1] = -a0
        J[z2, row_bv] = bV0 - a0 * bV2; J[z2, row_ba] = -a0 * bA2
        J[row_ba, z1] += sgn_p * 1.0
        J[row_ba, row_bv] += sgn_p * bV2
        J[row_ba, row_ba] += sgn_p * bA2

        pV = bb_ports[b]['V_imp']['params']
        idx_qg = cursor; cursor += 1
        J[row_bv, idx_qg] += sgn_q * 1.0
        if full_outputs:
            C[row_qg_out, idx_qg] = 1.0
        a1, a0 = pV['a1'], pV['a0']
        bQ2, bQ1, bQ0 = pV['b1_2'], pV['b1_1'], pV['b1_0']
        bA2, bA1 = pV['bA2'], pV['bA1']
        w1, w2 = cursor, cursor + 1; cursor += 2
        mass[w1] = 1.0
        J[w1, w1] = -a1; J[w1, w2] = 1.0
        J[w1, idx_qg] = bQ1 - a1 * bQ2; J[w1, row_ba] = bA1 - a1 * bA2
        mass[w2] = 1.0
        J[w2, w1] = -a0
        J[w2, idx_qg] = bQ0 - a0 * bQ2; J[w2, row_ba] = -a0 * bA2
        J[idx_qg, row_bv] = -1.0; J[idx_qg, w1] = 1.0; J[idx_qg, idx_qg] = bQ2; J[idx_qg, row_ba] = bA2

    # 2. Stamp R4 PMU-LOO calibrated generic water model at all remaining generators
    X_bg = float(bg_params['X']); m_bg = float(bg_params['m'])
    damp_bg = float(bg_params['damp']); tau_bg = float(bg_params['tau']); gain_bg = float(bg_params['gain'])
    V0_arr = st['V0'][oi] * np.exp(1j * st['theta0'][oi])
    Sg0_arr = st['Pg0'][oi] + 1j * st['Qg0'][oi]

    for b in water_buses:
        gi = gen_bus_list.index(b); ib = list(st['bus_ids']).index(b)
        row_ba = pos_map[int(bus_a_orig[ib])]; row_bv = pos_map[int(bus_v_orig[ib])]
        row_qg_out = 2 * nb + gi
        if full_outputs:
            C[row_qg_out, :] = 0.0

        v0 = V0_arr[ib]; V0 = abs(v0); rat = float(st['model_ratings'][gi])
        yg = rat / (1j * X_bg); i0 = (Sg0_arr[gi] / v0).conj()
        e0 = v0 + i0 / yg; a0_e = abs(e0)
        dv_dV = v0 / V0; dv_dth = 1j * v0
        dS_dV = dv_dV * i0.conj() + v0 * (-yg * dv_dV).conj()
        dS_dth = dv_dth * i0.conj() + v0 * (-yg * dv_dth).conj()

        J[row_ba, row_bv] += sgn_p * dS_dV.real; J[row_ba, row_ba] += sgn_p * dS_dth.real
        J[row_bv, row_bv] += sgn_q * dS_dV.imag; J[row_bv, row_ba] += sgn_q * dS_dth.imag
        if full_outputs:
            C[row_qg_out, row_bv] += dS_dV.imag; C[row_qg_out, row_ba] += dS_dth.imag

        idx_d, idx_w, idx_a = cursor, cursor + 1, cursor + 2; cursor += 3
        de_dd = 1j * e0; de_da = e0 / a0_e
        dS_dd = v0 * (yg * de_dd).conj(); dS_da = v0 * (yg * de_da).conj()
        J[row_ba, idx_d] += sgn_p * dS_dd.real; J[row_ba, idx_a] += sgn_p * dS_da.real
        J[row_bv, idx_d] += sgn_q * dS_dd.imag; J[row_bv, idx_a] += sgn_q * dS_da.imag
        if full_outputs:
            C[row_qg_out, idx_d] += dS_dd.imag; C[row_qg_out, idx_a] += dS_da.imag

        ds_dd = (de_dd * i0.conj() + e0 * (yg * de_dd).conj()) / rat
        ds_da = (de_da * i0.conj() + e0 * (yg * de_da).conj()) / rat
        ds_dV = (e0 * (-yg * dv_dV).conj()) / rat; ds_dth = (e0 * (-yg * dv_dth).conj()) / rat
        s0_im = float((e0 * i0.conj() / rat).imag)
        negq = -gain_bg / tau_bg / a0_e
        restoring = (-1.0 + gain_bg * s0_im / (a0_e ** 2)) / tau_bg

        mass[idx_d] = 1.0; J[idx_d, idx_w] = 1.0
        mass[idx_w] = 1.0
        J[idx_w, idx_d] = -ds_dd.real / m_bg; J[idx_w, idx_w] = -damp_bg / m_bg
        J[idx_w, idx_a] = -ds_da.real / m_bg; J[idx_w, row_bv] = -ds_dV.real / m_bg; J[idx_w, row_ba] = -ds_dth.real / m_bg
        mass[idx_a] = 1.0
        J[idx_a, idx_d] = negq * ds_dd.imag; J[idx_a, idx_a] = negq * ds_da.imag + restoring
        J[idx_a, row_bv] = negq * ds_dV.imag; J[idx_a, row_ba] = negq * ds_dth.imag

    off = J.copy(); np.fill_diagonal(off, 0.0)
    dead = (mass == 0) & (np.max(abs(off), axis=0) < 1e-12) & (np.max(abs(off), axis=1) < 1e-12)
    dead &= (abs(np.diag(J)) < 1e-7) & (np.max(abs(U), axis=1) == 0) & (np.max(abs(C), axis=0) == 0)
    keep = np.flatnonzero(~dead)
    return dict(
        mass=mass[keep], J=J[np.ix_(keep, keep)], U=U[keep], C=C[:, keep],
        zero_time_constants=int(np.sum(mass[keep] == 0)),
        bus_ids=st['bus_ids'], gen_bus=st['gen_bus'], active_bb=active_bb,
    )


def verify_closed_loop_stability(hyb, st, probe_bus_idx=0):
    """Safety gate: verify closed-loop descriptor produces bounded step response (probing both
    a network bus and any newly inserted generator bus)."""
    try:
        solver = dp.trapezoid_solver(hyb, 0.02 / 4, backend='sparse')
        nb = len(st['bus_ids'])
        k_resp = dp.triangle_kernel(hyb, nt=NT + 2, dt=0.02, substeps=4, width_steps=8,
                                    columns=[probe_bus_idx, nb + probe_bus_idx], solver=solver)
        if not np.all(np.isfinite(k_resp)):
            return False, None
        v_resp = np.abs(k_resp[:, :nb, :])
        if np.max(v_resp[-16:]) > max(3.5 * np.max(v_resp[:32]), 3.0):
            return False, None
        return True, solver
    except Exception:
        return False, None
