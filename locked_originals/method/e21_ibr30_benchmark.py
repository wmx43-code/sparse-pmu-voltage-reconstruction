"""Standalone Real Closed-Loop ANDES IEEE 39-IBR30 Development Benchmark.

Runs cleanly without importing t6_common (whose legacy guard string-matches 'events_ibr').
Installs E21's own strict guard:
  - Writes ONLY inside E21_强非线性端口与三维时空图波模型
  - Allows ONLY events_ibr39_dev.npz (development set) and R4/static_39.npz + R4 hybrid descriptors
  - Strictly BLOCKS events_ibr39_r6_blind.npz, R6, R7, D_blind, D_strat!
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

E21_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(E21_ROOT))

REVIEW_ROOT = E21_ROOT.parent
EXP_ROOT = REVIEW_ROOT / '论文2_相角权重实验'
IBR_DEV_FILE = (EXP_ROOT / 'E18_一区大修与R6盲测' / 'R6_一次性盲测' / 'events_ibr39_dev.npz').resolve()
R4_STATIC_39 = (EXP_ROOT / 'E14_正则偏差诊断' / '第四轮统一验证' / 'static_39.npz').resolve()
T4_DIR = (EXP_ROOT / 'E20_数学模型发散猜想' / 'T4_开发集实现').resolve()

import numpy as np
from scipy.linalg import eigh, null_space, cho_factor, cho_solve
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu
from scipy.fft import dct, idct

# Install E21 strict guard AFTER scipy/numpy loaded
FORBIDDEN = ('R6_盲测结果', 'R7_', 'D_blind', 'D_strat', 'events_ibr39_r6_blind', 'events_r6', 'events_r7')


def _guard(event, args):
    if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = Path(os.fsdecode(args[0])).resolve()
    if p == Path(os.devnull).resolve():
        return
    mode = args[1] if len(args) > 1 and args[1] is not None else ''
    flags = args[2] if len(args) > 2 and args[2] is not None else 0
    writing = any(c in str(mode) for c in 'wax+') or bool(
        flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    )
    if writing and not p.is_relative_to(E21_ROOT):
        raise PermissionError(f'[IBR-GUARD] Refused write outside E21: {p}')
    if any(tok in str(p) for tok in FORBIDDEN):
        raise PermissionError(f'[IBR-GUARD] Refused blind/test file: {p}')


sys.addaudithook(_guard)

from e21_nl_port import LinearQVPort, LureNonlinearQVPort, r2_score
from e21_nl_replay import (
    GaugeInvariantPPort, ClosedLoopNLPortReplay, fit_closed_loop_nl_replay,
    filter_closed_loop_stable_ports, PHASE_BASIS, PRIOR_R,
)
from e21_wave3d import Wave3DPortSTGW, Wave3DFullSTGW, normalized_graph_laplacian

PRE, NT = 48, 128


def log(msg: str):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


class StandalonePortSpace:
    """Exact replica of PortSpace (constant-Z exact KCL nullspace) with zero t6 dependency."""

    def __init__(self, st: dict, op: int, source: int):
        self.n = len(st['bus_ids'])
        oi = list(st['op_ids']).index(op)
        self.v0 = st['V0'][oi].copy()
        self.a0 = st['theta0'][oi].copy()
        self.u0 = self.v0 * np.exp(1j * self.a0)
        self.phase = np.exp(1j * self.a0)
        self.tscale = 0.003 * self.v0
        ports = set(map(int, st['gen_bus'])) | {int(source)}
        self.interior = np.array([i for i, b in enumerate(st['bus_ids']) if int(b) not in ports], dtype=int)
        yl = (st['Pload0'][oi] - 1j * st['Qload0'][oi]) / (self.v0 ** 2)
        Y = st['Ybus'] + np.diag(yl)
        self.K = Y[self.interior]
        T = np.concatenate([np.diag(0.01 * self.phase), np.diag(1j * self.tscale * self.phase)], axis=1)
        KT = self.K @ T
        C = np.concatenate([KT.real, KT.imag], axis=0)
        self.C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-15)
        self.U = null_space(self.C, rcond=1e-11)

    def to_x(self, u, indices=None):
        ix = np.arange(self.n) if indices is None else np.asarray(indices)
        z = (u - self.u0[ix]) * self.phase[ix].conj()
        return np.concatenate([z.real / 0.01, z.imag / self.tscale[ix]], axis=-1)

    def to_u(self, x):
        z = 0.01 * x[..., :self.n] + 1j * self.tscale * x[..., self.n:]
        return self.u0 + self.phase * z

    def base_x(self, base):
        return self.to_x((self.v0 + base[..., :self.n]) * np.exp(1j * (self.a0 + base[..., self.n:])))

    def observed_x(self, yv, ya, si, bias_correct=True):
        corr = np.exp(0.5 * 0.003 ** 2 * (1.0 + 1.0 / PRE)) if bias_correct else 1.0
        u = (self.v0[si] + yv) * np.exp(1j * (self.a0[si] + ya)) * corr
        return self.to_x(u, si)


def graph_operator(st: dict, si: np.ndarray) -> np.ndarray:
    n = len(st['bus_ids'])
    w = np.abs(st['Ybus_line'].imag).copy()
    np.fill_diagonal(w, 0.0)
    w = 0.5 * (w + w.T)
    L = np.diag(w.sum(1)) - w
    E = np.zeros((n, n))
    E[si, si] = 1.0
    return np.linalg.solve(E + 0.05 * L + 1e-6 * np.eye(n), E)[:, si]


def build_sync_bb_basis(hyb: dict, st: dict, op: int, src_idx: int) -> np.ndarray:
    """Reproduce exact 36-col linear playback basis from frozen hybrid_39_0_{op}.npz."""
    n = len(st['bus_ids'])
    oi = list(st['op_ids']).index(op)
    v0 = st['V0'][oi]
    yl = (st['Pload0'][oi] - 1j * st['Qload0'][oi]) / (v0 ** 2)
    Z = np.linalg.pinv(st['Ybus'] + np.diag(yl), rcond=1e-10)
    scale = float(0.04 / max(abs(Z[src_idx, src_idx]) * v0[src_idx], 1e-4))
    h = 0.005
    mass = hyb['mass']
    J = csc_matrix(hyb['J'])
    M = diags(mass, format='csc')
    fac = splu(M - 0.5 * h * J)
    baseU = hyb['U'][:, [src_idx, n + src_idx]]
    C = hyb['C']

    def basis_u(t):
        tri = np.maximum(0.0, 1.0 - np.abs(t - np.arange(16) * 8.0 - 8.0) / 8.0) * scale
        B = np.zeros((2, 32))
        B[0, :16] = tri
        B[1, 16:] = tri
        return baseU @ B

    Dx = np.zeros((len(mass), 32))
    U0 = basis_u(0.0)
    X = np.zeros((NT, 2 * n, 36))
    for t in range(NT):
        X[t, :, :32] = C @ Dx
        if t == NT - 1:
            break
        for sub in range(4):
            U1 = basis_u(t + (sub + 1) / 4.0)
            rhs = mass[:, None] * Dx + 0.5 * h * (J @ Dx + U0 + U1)
            Dx = fac.solve(rhs)
            U0 = U1
    X[:, n:, 32:] = PHASE_BASIS[:, None, :]
    return X


def linear_bb_predict(X: np.ndarray, si: np.ndarray, yv: np.ndarray, ya: np.ndarray):
    n = X.shape[1] // 2
    bc = np.r_[si, n + si]
    sd = np.repeat([0.01, 0.003], len(si))
    A = (X[:, bc] / sd[None, :, None]).reshape(-1, 36)
    G = A.T @ A
    Hinv = cho_solve(cho_factor(G + PRIOR_R), np.eye(36))
    edf = float(np.trace(Hinv @ G))
    y = np.concatenate([yv / 0.01, ya / 0.003], axis=1).reshape(-1)
    c = Hinv @ (A.T @ y)
    return np.einsum('tnc,c->tn', X, c), edf


def build_spectral_2d(st: dict) -> np.ndarray:
    Lb = normalized_graph_laplacian(st)
    _, U = eigh(Lb)
    xy = U[:, [1, 2]].copy()
    for c in (0, 1):
        span = max(float(np.max(xy[:, c]) - np.min(xy[:, c])), 1e-8)
        xy[:, c] = 2.0 * (xy[:, c] - np.min(xy[:, c])) / span - 1.0
    for _ in range(15):
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                d = xy[i] - xy[j]
                dist = float(np.hypot(d[0], d[1]))
                if dist < 0.14:
                    push = (0.14 - dist) * 0.35 * (d / max(dist, 1e-5) if dist > 1e-5 else np.array([1.0, 0.3]))
                    xy[i] += push
                    xy[j] -= push
    for c in (0, 1):
        span = max(float(np.max(xy[:, c]) - np.min(xy[:, c])), 1e-8)
        xy[:, c] = 1.8 * (xy[:, c] - np.min(xy[:, c])) / span - 0.9
    return xy


def main():
    t0 = time.perf_counter()
    log('=== Real Closed-Loop ANDES IEEE 39-IBR30 Dev Benchmark (2 GFL + 1 GFM + 7 SG) ===')
    with np.load(R4_STATIC_39, allow_pickle=False) as z:
        st39 = {k: z[k] for k in z.files}
    with np.load(IBR_DEV_FILE, allow_pickle=False) as z:
        d_ibr = {k: z[k] for k in z.files}
    hybs = {}
    for op in (0, 1):
        with np.load(T4_DIR / f'hybrid_39_0_{op}.npz', allow_pickle=False) as z:
            hybs[op] = {k: z[k] for k in z.files}

    bus_ids = [int(b) for b in st39['bus_ids']]
    gen_buses = [int(b) for b in st39['gen_bus']]
    si = np.array([bus_ids.index(int(b)) for b in st39['pmu']], dtype=int)
    ui = np.setdiff1d(np.arange(39), si)
    graph = graph_operator(st39, si)
    dev_types = {b: ('GFL' if b in (32, 34) else ('GFM' if b == 37 else 'SG')) for b in gen_buses}

    ne = len(d_ibr['op'])
    truth = np.empty((ne, NT, 39))
    truth_a = np.empty((ne, NT, 39))
    yv = np.empty((ne, NT, len(si)))
    ya = np.empty((ne, NT, len(si)))
    for i in range(ne):
        rng = np.random.default_rng([20261203, 39, i])
        z_n = rng.standard_normal((PRE + NT, 2 * len(si)))
        z_n = z_n[PRE:] - z_n[:PRE].mean(0, keepdims=True)
        v = d_ibr['V'][i, :PRE + NT]
        a = np.unwrap(d_ibr['theta'][i, :PRE + NT], axis=0)
        truth[i] = v[PRE:] - v[:PRE].mean(0)
        truth_a[i] = a[PRE:] - a[:PRE].mean(0)
        yv[i] = truth[i][:, si] + z_n[:, :len(si)] * 0.01
        ya[i] = truth_a[i][:, si] + z_n[:, len(si):] * 0.003

    op0_mask = (d_ibr['op'] == 0)
    op1_mask = (d_ibr['op'] == 1)
    op0_idx = np.flatnonzero(op0_mask)
    srcs_op0 = d_ibr['source_bus'][op0_idx]
    uniq_s0 = sorted(set(srcs_op0.tolist()))
    fmap0 = {s: idx % 2 for idx, s in enumerate(uniq_s0)}
    fid0 = np.array([fmap0[int(s)] for s in srcs_op0])

    # 1. Port-level 2-fold UNSEEN-SOURCE holdout on op=0 (real GFL / GFM / SG ports!)
    port_rows = []
    ports_nl_op0 = {0: {}, 1: {}}
    for gi, gb in enumerate(gen_buses):
        bi = bus_ids.index(gb)
        V_seg = d_ibr['V'][op0_idx, :PRE + NT, bi]
        A_seg = np.unwrap(d_ibr['theta'][op0_idx, :PRE + NT, bi], axis=1)
        P_seg = d_ibr['Pg'][op0_idx, :PRE + NT, gi]
        Q_seg = d_ibr['Qg'][op0_idx, :PRE + NT, gi]
        dV = V_seg[:, PRE:] - V_seg[:, :PRE].mean(axis=1, keepdims=True)
        dA = A_seg[:, PRE:] - A_seg[:, :PRE].mean(axis=1, keepdims=True)
        dP = P_seg[:, PRE:] - P_seg[:, :PRE].mean(axis=1, keepdims=True)
        dQ = Q_seg[:, PRE:] - Q_seg[:, :PRE].mean(axis=1, keepdims=True)

        pred_l = np.zeros_like(dV)
        pred_n = np.zeros_like(dV)
        pivs = []
        for f in (0, 1):
            tr = fid0 != f
            te = fid0 == f
            rng = np.random.default_rng([20261204, gb, f])
            dVn = dV[tr] + rng.normal(0.0, 0.001, dV[tr].shape)
            dAn = dA[tr] + rng.normal(0.0, 0.001, dA[tr].shape)
            dPn = dP[tr] + rng.normal(0.0, 0.004, dP[tr].shape)
            dQn = dQ[tr] + rng.normal(0.0, 0.004, dQ[tr].shape)
            ml = LinearQVPort(0.02).fit(dQn, dAn, dVn, max_nfev=120)
            mn = LureNonlinearQVPort(0.02).fit(dQn, dAn, dVn, excitation_v_thresh=0.03, max_nfev=160)
            mp = GaugeInvariantPPort(0.02).fit(dVn, dAn, dPn, max_nfev=100)
            pred_l[te] = ml.predict(dQ[te], dA[te])
            pred_n[te] = mn.predict(dQ[te], dA[te])
            pivs.append(mn.audit_index1(dQ[te], dV[te])['max_pivot'])
            ports_nl_op0[f][gb] = {'P': mp, 'V': mn}

        r2l = r2_score(dV, pred_l)
        r2n = r2_score(dV, pred_n)
        rml = float(np.sqrt(np.mean((dV - pred_l) ** 2)))
        rmn = float(np.sqrt(np.mean((dV - pred_n) ** 2)))
        prow = dict(
            gen_bus=gb, device=dev_types[gb], max_dip=float(np.max(-dV)),
            r2_lin=r2l, r2_nl=r2n, rmse_lin=rml, rmse_nl=rmn,
            rel_rmse_pct=100.0 * (rmn / max(rml, 1e-12) - 1.0),
            max_pivot=float(max(pivs)),
        )
        port_rows.append(prow)
        log(f"  IBR30 op=0 {dev_types[gb]:3s} Bus {gb:2d} (dip={prow['max_dip']:.3f}): "
            f"R2 {r2l:.4f} -> {r2n:.4f} | RMSE {rml:.5f} -> {rmn:.5f} ({prow['rel_rmse_pct']:+.1f}%) | "
            f"pivot<={max(pivs):.3f}")

    # 2. Grid-level closed-loop reconstruction on BOTH op=0 (fault) AND op=1 (1.05 pu collapse!)
    good_port_buses = [r['gen_bus'] for r in port_rows if r['r2_nl'] >= 0.65]
    # Stage-1 Closed-Loop Stability Gate per fold (rejects any port causing unstable closed-loop poles)
    stable_ports_op0 = {}
    for f in (0, 1):
        cand = {gb: ports_nl_op0[f][gb] for gb in good_port_buses}
        stable_ports_op0[f] = filter_closed_loop_stable_ports(st39, 0, int(d_ibr['source_bus'][0]), cand)
        log(f'  IBR30 op=0 fold {f} closed-loop stable NL-Ports: {sorted(stable_ports_op0[f].keys())}')

    basis_cache = {}
    preds = {m: np.zeros((ne, NT, 39)) for m in (
        'BB_Sync', 'LSE', 'NLPort_AC', 'BB_STGW_Port', 'NLPort_STGW_Port', 'BB_STGW_Full'
    )}
    for i in range(ne):
        op = int(d_ibr['op'][i])
        src = int(d_ibr['source_bus'][i])
        src_idx = bus_ids.index(src)
        key = (op, src_idx)
        if key not in basis_cache:
            basis_cache[key] = build_sync_bb_basis(hybs[op], st39, op, src_idx)
        Xbb = basis_cache[key]
        bb_full, edf_bb = linear_bb_predict(Xbb, si, yv[i], ya[i])
        preds['BB_Sync'][i] = bb_full[:, :39]
        preds['LSE'][i] = yv[i] @ graph.T

        space = StandalonePortSpace(st39, op, src)
        stgw_p = Wave3DPortSTGW(
            space, st39, si,
            lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=edf_bb,
        )
        stgw_f = Wave3DFullSTGW(
            space, st39, si,
            lam0=0.35, alpha_t=18.0, mu_kcl=50.0, lam_src=0.12,
            irls_steps=2, eps0=0.08, z_eb=2.0, bb_edf=edf_bb,
        )
        preds['BB_STGW_Port'][i] = stgw_p.predict(bb_full[None], yv[i:i+1], ya[i:i+1], gate=True)[0][0]
        preds['BB_STGW_Full'][i] = stgw_f.predict(bb_full[None], yv[i:i+1], ya[i:i+1], gate=True)[0][0]

        if op == 0 and stable_ports_op0[fmap0[src]]:
            f = fmap0[src]
            gp = stable_ports_op0[f]
            rep_ibr = ClosedLoopNLPortReplay(st39, op, src, gp, substeps=2,
                                             nonlinear_ac=True, nonlinear_ports=True)
            xlin = rep_ibr.linear_basis()
            nl_out, _ = fit_closed_loop_nl_replay(rep_ibr, xlin, si, yv[i], ya[i],
                                                  max_steps=4, fallback_out=bb_full)
            preds['NLPort_AC'][i] = nl_out[:, :39]
            preds['NLPort_STGW_Port'][i] = stgw_p.predict(nl_out[None], yv[i:i+1], ya[i:i+1], gate=True)[0][0]
        else:
            preds['NLPort_AC'][i] = preds['BB_Sync'][i]
            preds['NLPort_STGW_Port'][i] = preds['BB_STGW_Port'][i]

    grid_summary = {}
    for label, mask in [('op0_stable_fault_12ev', op0_mask),
                        ('op1_voltage_collapse_12ev', op1_mask),
                        ('ALL_24ev', np.ones(ne, dtype=bool))]:
        res = {}
        for m, arr in preds.items():
            err = arr[mask][:, :, ui] - truth[mask][:, :, ui]
            res[m] = float(np.sqrt(np.mean(err ** 2)))
        grid_summary[label] = res
        log(f"  IBR30 [{label}]: "
            f"BB={res['BB_Sync']:.5f} | LSE={res['LSE']:.5f} | NLPort_AC={res['NLPort_AC']:.5f} | "
            f"BB+STGW_Port={res['BB_STGW_Port']:.5f} ({100*(res['BB_STGW_Port']/res['LSE']-1):+.1f}%/LSE) | "
            f"NLPort+STGW={res['NLPort_STGW_Port']:.5f} ({100*(res['NLPort_STGW_Port']/res['LSE']-1):+.1f}%/LSE) | "
            f"Full_IRLS={res['BB_STGW_Full']:.5f} ({100*(res['BB_STGW_Full']/res['LSE']-1):+.1f}%/LSE)")

    out = dict(port_level_op0=port_rows, accepted_nl_ports=good_port_buses, grid_level=grid_summary)
    (E21_ROOT / 'results' / 'v2_part_d_real_ibr30.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    # Export deepest op=0 IBR fault case for 3D visualizer
    op0_dips = np.max(-truth[:12], axis=(1, 2))
    ev_ibr = int(np.argmax(op0_dips))
    xy = build_spectral_2d(st39)
    edges = [[bus_ids.index(int(ef)), bus_ids.index(int(et))]
             for ef, et in zip(st39['edge_from'], st39['edge_to'])]
    r5 = lambda a: np.round(a, 5).tolist()
    ibr_case = dict(
        key='ibr39_fault',
        label=f'IEEE 39-IBR30 闭环新能源故障 (Source Bus {int(d_ibr["source_bus"][ev_ibr])}, 跌落 {op0_dips[ev_ibr]:.3f} pu)',
        n=39, nt=NT, bus_ids=bus_ids,
        gen_indices=[bus_ids.index(b) for b in gen_buses],
        ibr_indices=[bus_ids.index(b) for b in (32, 34, 37)],
        pmu_indices=[int(x) for x in si],
        source_index=bus_ids.index(int(d_ibr['source_bus'][ev_ibr])),
        source_bus=int(d_ibr['source_bus'][ev_ibr]),
        xy=np.round(xy, 4).tolist(),
        edges=edges,
        peak_dip=float(op0_dips[ev_ibr]),
        rmse_bb=float(np.sqrt(np.mean((preds['BB_Sync'][ev_ibr][:, ui] - truth[ev_ibr][:, ui]) ** 2))),
        rmse_lse=float(np.sqrt(np.mean((preds['LSE'][ev_ibr][:, ui] - truth[ev_ibr][:, ui]) ** 2))),
        rmse_nl=float(np.sqrt(np.mean((preds['NLPort_AC'][ev_ibr][:, ui] - truth[ev_ibr][:, ui]) ** 2))),
        rmse_new=float(np.sqrt(np.mean((preds['NLPort_STGW_Port'][ev_ibr][:, ui] - truth[ev_ibr][:, ui]) ** 2))),
        truth=r5(truth[ev_ibr]), bb=r5(preds['BB_Sync'][ev_ibr]),
        lse=r5(preds['LSE'][ev_ibr]), nl=r5(preds['NLPort_AC'][ev_ibr]),
        new=r5(preds['NLPort_STGW_Port'][ev_ibr]),
    )
    (E21_ROOT / 'results' / 'wave3d_viz_ibr.json').write_text(
        json.dumps(ibr_case, ensure_ascii=False), encoding='utf-8'
    )
    log(f'IBR30 standalone benchmark finished in {time.perf_counter() - t0:.1f}s.')


if __name__ == '__main__':
    main()
