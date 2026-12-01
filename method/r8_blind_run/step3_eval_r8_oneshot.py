"""R8 v3.1 Step 3: Strictly One-Shot Frozen Blind Evaluation & Holm-Bonferroni Scoring.

Verifies ALL THREE cryptographic locks BEFORE running a single prediction:
  1. r8_v3.1_method_lock.sha256 (6ec3298f...) + all 7 frozen E21 code files
  2. r8_shred_frozen_models.sha256 (pre-trained on DEV only, BEFORE R8 data existed)
  3. r8_data_lock.sha256 (R8 independent blind datasets generated in ANDES 1.10.1)

Executes ONE pass of frozen models -> locks r8_pred_lock.sha256 -> calls frozen
`r8_v3_eval_template.py` ONCE -> writes `r8_v31_final_verdict.json`.
Zero tuning, zero post-hoc arm switching, zero event deletion!
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

R8_RUN_DIR = Path(__file__).resolve().parent
E21_ROOT = R8_RUN_DIR.parent
R8_V3_DIR = E21_ROOT / 'r8_prereg_v3'
R8_V31_DIR = E21_ROOT / 'r8_prereg_v3.1'
REVIEW_ROOT = E21_ROOT.parent
EXP_ROOT = REVIEW_ROOT / 'legacy/core'
E18 = EXP_ROOT / 'E18'
DATA_DIR = R8_RUN_DIR / 'data'

sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
sys.path.insert(0, str(EXP_ROOT / 'E20' / 'T5_ibr'))
from t5_xlsx_reader import read_tables
import andes
import andes.io.xlsx
def _xlsx_read(system, infile):
    for name, rows in read_tables(infile).items():
        for row in rows:
            system.add(name, row)
    return system
andes.io.xlsx.read = _xlsx_read
andes.config_logger(stream_level=40, file=False)

import numpy as np
from scipy.linalg import null_space, cho_factor, cho_solve
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu

sys.path.insert(0, str(E21_ROOT))
sys.path.insert(0, str(R8_V3_DIR))
sys.path.insert(0, str(EXP_ROOT / 'E14'))
sys.path.insert(0, str(EXP_ROOT / 'E16'))
sys.path.insert(0, str(EXP_ROOT / 'E17'))

from gls_risk import operating_grid, md, ext118, dp
from unified_hybrid_water_exp import select_dae_buses
import blackbox_port_id as bb_mod

from e21_wave3d import Wave3DPortSTGW, Wave3DFullSTGW
from e21_nl_port import LinearQVPort, LureNonlinearQVPort, r2_score
from e21_nl_replay import PHASE_BASIS, PRIOR_R
from r8_v3_eval_template import evaluate_confirmation_family, exact_sign_flip_p, holm_adjust

PRE = 48
NT = 128


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def sha256_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(msg: str):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def band_of(dip: float) -> str:
    if dip < 0.02:
        return 'Mild'
    if dip < 0.08:
        return 'Moderate'
    if dip < 0.15:
        return 'Transition'
    return 'Fault'


def verify_all_three_locks():
    # 1. R8 v3.1 method & code lock
    v31_p = R8_V31_DIR / 'r8_v3.1_method_lock.json'
    v31_exp = (R8_V31_DIR / 'r8_v3.1_method_lock.sha256').read_text(encoding='utf-8').strip().split()[0]
    v31_act = sha256_lf(v31_p)
    assert v31_act == v31_exp, f'R8 v3.1 lock mismatch: {v31_act} != {v31_exp}'
    v31_lock = json.loads(v31_p.read_text(encoding='utf-8'))
    for fname, info in v31_lock['frozen_code_hashes'].items():
        fp = (R8_V3_DIR / fname) if fname.startswith('r8_') else (E21_ROOT / fname)
        assert sha256_lf(fp) == info['sha256_lf'], f'Frozen code changed: {fname}'

    # 2. Pre-data frozen SHRED models lock
    shred_pkl = R8_RUN_DIR / 'r8_shred_frozen_models.pkl'
    s_exp = (R8_RUN_DIR / 'r8_shred_frozen_models.sha256').read_text(encoding='utf-8').strip().split()[0]
    s_act = sha256_raw(shred_pkl)
    assert s_act == s_exp, f'SHRED lock mismatch: {s_act} != {s_exp}'

    # 3. R8 independent blind data lock
    d_p = DATA_DIR / 'r8_data_lock.json'
    d_exp = (DATA_DIR / 'r8_data_lock.sha256').read_text(encoding='utf-8').strip().split()[0]
    d_act = sha256_lf(d_p)
    assert d_act == d_exp, f'R8 data lock mismatch: {d_act} != {d_exp}'
    d_lock = json.loads(d_p.read_text(encoding='utf-8'))
    assert d_lock['r8_v31_freeze_sha_lf'] == v31_act
    assert d_lock['shred_frozen_models_sha256'] == s_act
    for gname, ginfo in d_lock['grids'].items():
        suf = 'ibr39' if 'IBR' in gname else gname.split('_')[1]
        assert sha256_raw(DATA_DIR / f'static_r8_{suf}.npz') == ginfo['static_sha256']
        assert sha256_raw(DATA_DIR / f'events_r8_{suf}.npz') == ginfo['events_sha256']

    log(f'[VERIFIED ALL 3 LOCKS] v3.1={v31_act[:12]}... | shred={s_act[:12]}... | data={d_act[:12]}...')
    return v31_act, s_act, d_act


class R8PortSpace:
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


def load_frozen_r4_ports(n: int) -> dict:
    raw = json.loads((E18 / 'r4_identified_ports.json').read_text(encoding='utf-8'))[str(n)]
    mode_dict = raw['PMU-0.1%/0.4%-EIV']
    out = {}
    for op_s, b_dict in mode_dict.items():
        op = int(op_s)
        out[op] = {}
        for b_s, info in b_dict.items():
            inf = dict(info)
            for ch in ('P', 'V_imp'):
                if inf.get(ch) and inf[ch].get('params'):
                    p = dict(inf[ch]['params'])
                    for k in ('a', 'b1', 'bA'):
                        if k in p:
                            p[k] = np.asarray(p[k], float)
                    inf[ch] = dict(inf[ch], params=p)
            out[op][int(b_s)] = inf
    return out


def build_bb_basis_from_hyb(hyb: dict, st: dict, op: int, src_idx: int) -> np.ndarray:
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
    C = hyb['C'][:2 * n]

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


def build_frozen_r4_bb_hybrids(n: int, st: dict):
    """Build exact frozen R4-LOO-gated linear BB-PMU descriptors on brand-new R8 operating points."""
    prereg = json.loads((E18 / 'prereg_r6.json').read_text(encoding='utf-8'))['grids'][str(n)]
    bg = dict(prereg['bg_params'])
    mode_cfg = prereg['modes']['PMU-0.1%/0.4%-EIV']
    ports_op = load_frozen_r4_ports(n)

    fixed_buses = list(mode_cfg['fixed_global_buses'])
    adapt = mode_cfg['adaptive_best']
    # Create operating-point ANDES descriptor pairs for static_r8_{n}
    desc_by_op = {}
    grid_by_op = {}
    sn_map = None
    for oi, op in enumerate([int(x) for x in st['op_ids']]):
        s = ext118.create(-1) if n == 118 else md.create(n, -1)
        disp = {int(b): float(p) for b, p in zip(st['pv_bus'], st['pv_schedule_p'][oi])}
        s.PV.p0.v[:] = [disp[int(b)] for b in s.PV.bus.v]
        lsc = float(st['load_scales'][oi])
        s.PQ.p0.v[:] = s.PQ.p0.v * lsc
        s.PQ.q0.v[:] = s.PQ.q0.v * lsc
        assert s.PFlow.run()
        if sn_map is None:
            g = s.GENROU
            sn_map = {int(b): float(sn) for b, sn in zip(g.bus.v, g.Sn.v)}
        full_d = dp.export_descriptor(s)
        desc_by_op[op] = (s, full_d)
        if len(fixed_buses) == 0:
            grid_by_op[op] = operating_grid(st, op)[0]

    cache = {}

    def get_hyb(op: int, src_idx: int):
        if len(fixed_buses) > 0:
            req = fixed_buses
        else:
            req = select_dae_buses(st, grid_by_op[op], src_idx, int(adapt['k']), str(adapt['rule']), sn_map)
        key = (op, tuple(sorted(req)))
        if key not in cache:
            s_obj, full_d = desc_by_op[op]
            # Use op-matched R4 ports (op 0 or 1)
            hyb = bb_mod.build_blackbox_hybrid_descriptor(
                s_obj, full_d, st, op, req, ports_op[op], bg, full_outputs=True
            )
            ok, _ = bb_mod.verify_closed_loop_stability(hyb, st, probe_bus_idx=0)
            if not ok:
                hyb = bb_mod.build_blackbox_hybrid_descriptor(
                    s_obj, full_d, st, op, [], ports_op[op], bg, full_outputs=True
                )
            cache[key] = hyb
        return cache[key]

    return get_hyb


def linear_bb_predict_batch(X: np.ndarray, si: np.ndarray, yv: np.ndarray, ya: np.ndarray):
    """yv, ya: (R, NT, k) -> pred (R, NT, 2N), edf."""
    n = X.shape[1] // 2
    bc = np.r_[si, n + si]
    sd = np.repeat([0.01, 0.003], len(si))
    A = (X[:, bc] / sd[None, :, None]).reshape(-1, 36)
    G = A.T @ A
    Hinv = cho_solve(cho_factor(G + PRIOR_R), np.eye(36))
    edf = float(np.trace(Hinv @ G))
    R = yv.shape[0]
    preds = np.empty((R, NT, 2 * n), dtype=float)
    for r in range(R):
        y = np.concatenate([yv[r] / 0.01, ya[r] / 0.003], axis=1).reshape(-1)
        c = Hinv @ (A.T @ y)
        preds[r] = np.einsum('tnc,c->tn', X, c)
    return preds, edf


def make_r8_noise(grid_id: int, source_idx: int, slot_id: int, n_pmu: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact R8 v3.1 frozen noise seed schema: [20261221, grid_id, source_idx, slot_id, replica_id]."""
    zv = np.empty((4, NT, n_pmu), dtype=float)
    za = np.empty((4, NT, n_pmu), dtype=float)
    for rep in range(4):
        rng = np.random.default_rng([20261221, int(grid_id), int(source_idx), int(slot_id), int(rep)])
        z = rng.standard_normal((PRE + NT, 2 * n_pmu))
        z = z[PRE:] - z[:PRE].mean(axis=0, keepdims=True)
        zv[rep] = z[:, :n_pmu] * 0.01
        za[rep] = z[:, n_pmu:] * 0.003
    return zv, za


def pack_pmu(yv: np.ndarray, ya: np.ndarray) -> np.ndarray:
    return np.concatenate([yv / 0.01, ya / 0.003], axis=-1)


def ev_hidden_rmse(pred: np.ndarray, truth: np.ndarray, ui: np.ndarray) -> float:
    """pred: (4, NT, N), truth: (NT, N) -> scalar hidden-bus RMSE across 4 replicas & 128 frames."""
    err = pred[:, :, ui] - truth[None, :, ui]
    return float(np.sqrt(np.mean(err ** 2)))


def eval_ibr_h3c_single_port(st_ibr: dict, d_ibr: dict) -> list[dict]:
    """Evaluate H3c: offline single-port Lur'e-NLPort vs Linear Q->V on non-collapse R8 IBR30 events."""
    m0 = d_ibr['dip'] < 0.90
    V = d_ibr['V'][m0, :PRE + NT]
    A = np.unwrap(d_ibr['theta'][m0, :PRE + NT], axis=1)
    Qg = d_ibr['Qg'][m0, :PRE + NT]
    srcs = d_ibr['source_bus'][m0]
    uniq = sorted(set(int(s) for s in srcs))
    fold_map = {s: i % 2 for i, s in enumerate(uniq)}
    fold_id = np.array([fold_map[int(s)] for s in srcs])

    bus_ids = [int(b) for b in st_ibr['bus_ids']]
    gen_buses = [int(b) for b in st_ibr['gen_bus']]
    rows = []
    for gb, dtype in [(32, 'GFL'), (34, 'GFL'), (37, 'GFM')]:
        gi = gen_buses.index(gb)
        bi = bus_ids.index(gb)
        dV = V[:, PRE:, bi] - V[:, :PRE, bi].mean(axis=1, keepdims=True)
        dA = A[:, PRE:, bi] - A[:, :PRE, bi].mean(axis=1, keepdims=True)
        dQ = Qg[:, PRE:, gi] - Qg[:, :PRE, gi].mean(axis=1, keepdims=True)
        rng = np.random.default_rng([20261221, 390, gb])
        dVn = dV + rng.normal(0.0, 0.001, dV.shape)
        dAn = dA + rng.normal(0.0, 0.001, dA.shape)
        dQn = dQ + rng.normal(0.0, 0.004, dQ.shape)
        pred_lin = np.zeros_like(dV)
        pred_nl = np.zeros_like(dV)
        pivots = []
        for f in (0, 1):
            tr, te = fold_id != f, fold_id == f
            m_lin = LinearQVPort(0.02).fit(dQn[tr], dAn[tr], dVn[tr], max_nfev=120)
            m_nl = LureNonlinearQVPort(0.02).fit(dQn[tr], dAn[tr], dVn[tr], excitation_v_thresh=0.04, max_nfev=140)
            pred_lin[te] = m_lin.predict(dQn[te], dAn[te])
            pred_nl[te] = m_nl.predict(dQn[te], dAn[te])
            pivots.append(m_nl.audit_index1(dQ[te], dV[te], J_qv_min=1.0)['max_pivot'])
        r2_l = float(r2_score(dV, pred_lin))
        r2_n = float(r2_score(dV, pred_nl))
        rm_l = float(np.sqrt(np.mean((pred_lin - dV) ** 2)))
        rm_n = float(np.sqrt(np.mean((pred_nl - dV) ** 2)))
        rows.append(dict(
            gen_bus=gb, device=dtype, max_dip=float(np.maximum(-dV, 0.0).max()),
            r2_lin=r2_l, r2_nl=r2_n, rmse_lin=rm_l, rmse_nl=rm_n,
            rel_rmse_pct=100.0 * (rm_n / rm_l - 1.0),
            max_schur_pivot=float(max(pivots)),
        ))
    return rows


def main():
    t_all = time.perf_counter()
    v31_sha, shred_sha, data_sha = verify_all_three_locks()

    with (R8_RUN_DIR / 'r8_shred_frozen_models.pkl').open('rb') as f:
        shred_pack = pickle.load(f)

    all_sync_records = []
    grid_summaries = {}
    pred_lock_records = {}

    # ---- Part A: Synchronous Grids (IEEE 14, 39, 118) ----
    for n in (14, 39, 118):
        t0 = time.perf_counter()
        log(f'=== One-Shot Frozen R8 v3.1 Evaluation: IEEE-{n} ===')
        with np.load(DATA_DIR / f'static_r8_{n}.npz', allow_pickle=False) as z:
            st = {k: z[k] for k in z.files}
        with np.load(DATA_DIR / f'events_r8_{n}.npz', allow_pickle=False) as z:
            ev = {k: z[k] for k in z.files}

        bus_ids = [int(b) for b in st['bus_ids']]
        si = np.array([bus_ids.index(int(b)) for b in st['pmu']], dtype=int)
        ui = np.setdiff1d(np.arange(n), si)
        graph = graph_operator(st, si)
        get_hyb = build_frozen_r4_bb_hybrids(n, st)

        sh_g = shred_pack['sync'][n]
        gru_deep = sh_g['gru_deep']
        esn_deep = sh_g['esn_deep']
        gru_r4 = sh_g['gru_r4']

        uniq_srcs = sorted(set(int(s) for s in ev['source_bus']))
        src_to_idx = {s: i for i, s in enumerate(uniq_srcs)}

        basis_cache = {}
        space_cache = {}
        ne = len(ev['op'])
        g_recs = []

        for i in range(ne):
            op = int(ev['op'][i])
            src = int(ev['source_bus'][i])
            slot = int(ev['slot_id'][i])
            src_idx = bus_ids.index(src)
            key = (op, src)
            if key not in basis_cache:
                hyb = get_hyb(op, src_idx)
                basis_cache[key] = build_bb_basis_from_hyb(hyb, st, op, src_idx)
                space_cache[key] = R8PortSpace(st, op, src)
            X = basis_cache[key]
            space = space_cache[key]

            v_tr = ev['V'][i, :PRE + NT]
            a_tr = np.unwrap(ev['theta'][i, :PRE + NT], axis=0)
            truth_v = v_tr[PRE:] - v_tr[:PRE].mean(0)
            truth_a = a_tr[PRE:] - a_tr[:PRE].mean(0)
            dip = float(np.maximum(-truth_v, 0.0).max())
            band = band_of(dip)

            zv, za = make_r8_noise(n, src_to_idx[src], slot, len(si))
            yv = truth_v[None, :, si] + zv
            ya = truth_a[None, :, si] + za

            # 1. Frozen BB-PMU
            bb_full, edf = linear_bb_predict_batch(X, si, yv, ya)
            p_bb = bb_full[..., :n]
            # 2. LSE-Graph
            p_lse = np.einsum('rts,ns->rtn', yv, graph)
            # 3. Frozen Primary Arm: 3D-STGW(Port) (z_eb=2.0, exact R8 v3.1 hyperparams)
            stgw_port = Wave3DPortSTGW(
                space, st, si,
                lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
                eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=edf,
            )
            p_port, recs_p = stgw_port.predict(bb_full, yv, ya, gate=True)
            # 4. Secondary Arm: 3D-STGW(Full-IRLS)
            stgw_full = Wave3DFullSTGW(
                space, st, si,
                lam0=0.35, alpha_t=18.0, mu_kcl=50.0, lam_src=0.12,
                irls_steps=2, eps0=0.08, z_eb=2.0, bb_edf=edf,
            )
            p_full, _ = stgw_full.predict(bb_full, yv, ya, gate=True)
            # 5. Frozen Pre-Data SHRED Comparators
            U_in = pack_pmu(yv, ya)
            p_gru_deep = gru_deep.predict(U_in)
            p_esn_deep = esn_deep.predict(U_in)
            p_gru_r4 = gru_r4.predict(U_in)

            rec = dict(
                grid=n, event_idx=i, op=op, source_bus=src, slot_id=slot,
                dip=dip, band=band, collapse=bool(dip >= 0.90),
                rmse_bb=ev_hidden_rmse(p_bb, truth_v, ui),
                rmse_lse=ev_hidden_rmse(p_lse, truth_v, ui),
                rmse_primary=ev_hidden_rmse(p_port, truth_v, ui),
                rmse_full=ev_hidden_rmse(p_full, truth_v, ui),
                rmse_gru_deep=ev_hidden_rmse(p_gru_deep, truth_v, ui),
                rmse_esn_deep=ev_hidden_rmse(p_esn_deep, truth_v, ui),
                rmse_gru_r4=ev_hidden_rmse(p_gru_r4, truth_v, ui),
                gated_off_frac=float(np.mean([int(r.get('gated_off', False)) for r in recs_p])),
                fallback_frac=float(np.mean([int(r.get('fallback', False)) for r in recs_p])),
                collapse_switch_frac=float(np.mean([int(r.get('collapse_mode', False)) for r in recs_p])),
            )
            # Per R8 v3.1 protocol: IEEE 39 & 118 primary Holm m=4 includes rmse_shred=GRU(Dev-Deep);
            # IEEE 14 primary Holm m=3 omits rmse_shred (bus-cap power < 0.35), reported as secondary!
            if n in (39, 118):
                rec['rmse_shred'] = rec['rmse_gru_deep']
            g_recs.append(rec)
            all_sync_records.append(rec)

        pred_lock_records[f'IEEE_{n}'] = g_recs
        # Summarize pooled RMS per band
        band_sum = {}
        for b in ('Mild', 'Moderate', 'Transition', 'Fault'):
            sub = [r for r in g_recs if r['band'] == b]
            if not sub:
                continue
            def prms(k):
                return float(np.sqrt(np.mean([r[k] ** 2 for r in sub])))
            bs = {
                'n_events': len(sub),
                'BB': prms('rmse_bb'),
                'LSE': prms('rmse_lse'),
                'STGW_Port': prms('rmse_primary'),
                'STGW_Full': prms('rmse_full'),
                'GRU_Deep': prms('rmse_gru_deep'),
                'ESN_Deep': prms('rmse_esn_deep'),
                'GRU_R4': prms('rmse_gru_r4'),
                'fallback_rate': float(np.mean([r['fallback_frac'] for r in sub])),
            }
            bs['STGW_vs_BB_pct'] = 100.0 * (bs['STGW_Port'] / bs['BB'] - 1.0)
            bs['STGW_vs_LSE_pct'] = 100.0 * (bs['STGW_Port'] / bs['LSE'] - 1.0)
            bs['STGW_vs_GRU_Deep_pct'] = 100.0 * (bs['STGW_Port'] / bs['GRU_Deep'] - 1.0)
            bs['STGW_vs_GRU_R4_pct'] = 100.0 * (bs['STGW_Port'] / bs['GRU_R4'] - 1.0)
            band_sum[b] = bs
            log(f"  R8 IEEE-{n:3d} {b:10s} (n={len(sub):2d}): BB={bs['BB']:.5f} LSE={bs['LSE']:.5f} "
                f"GRU_Deep={bs['GRU_Deep']:.5f} ESN_Deep={bs['ESN_Deep']:.5f} "
                f"STGW={bs['STGW_Port']:.5f} ({bs['STGW_vs_BB_pct']:+.1f}%/BB, {bs['STGW_vs_LSE_pct']:+.1f}%/LSE, "
                f"{bs['STGW_vs_GRU_Deep_pct']:+.1f}%/GRU_Deep)")
        grid_summaries[f'IEEE_{n}'] = band_sum
        log(f'  IEEE-{n} inference done in {time.perf_counter()-t0:.1f}s')

    # ---- Part B: Real Closed-Loop IEEE 39-IBR30 ----
    t0 = time.perf_counter()
    log('=== One-Shot Frozen R8 v3.1 Evaluation: IEEE 39-IBR30 ===')
    with np.load(DATA_DIR / 'static_r8_ibr39.npz', allow_pickle=False) as z:
        st_ibr = {k: z[k] for k in z.files}
    with np.load(DATA_DIR / 'events_r8_ibr39.npz', allow_pickle=False) as z:
        ev_ibr = {k: z[k] for k in z.files}

    bus_ids = [int(b) for b in st_ibr['bus_ids']]
    si39 = np.array([bus_ids.index(int(b)) for b in st_ibr['pmu']], dtype=int)
    ui39 = np.setdiff1d(np.arange(39), si39)
    graph39 = graph_operator(st_ibr, si39)
    # Use frozen synchronous IEEE 39 R4-LOO BB-PMU backbone (ZERO IBR internal params!)
    get_hyb_39 = build_frozen_r4_bb_hybrids(39, st_ibr)
    gru_ibr = shred_pack['ibr30']['gru_ibr']
    esn_ibr = shred_pack['ibr30']['esn_ibr']
    gru_r4_39 = shred_pack['sync'][39]['gru_r4']

    uniq_ibr = sorted(set(int(s) for s in ev_ibr['source_bus']))
    ibr_src_idx = {s: i for i, s in enumerate(uniq_ibr)}
    basis_ibr, space_ibr = {}, {}
    ibr_recs = []

    for i in range(len(ev_ibr['op'])):
        op = int(ev_ibr['op'][i])
        src = int(ev_ibr['source_bus'][i])
        slot = int(ev_ibr['slot_id'][i])
        src_idx = bus_ids.index(src)
        key = (op, src)
        if key not in basis_ibr:
            hyb = get_hyb_39(op, src_idx)
            basis_ibr[key] = build_bb_basis_from_hyb(hyb, st_ibr, op, src_idx)
            space_ibr[key] = R8PortSpace(st_ibr, op, src)
        X = basis_ibr[key]
        space = space_ibr[key]

        v_tr = ev_ibr['V'][i, :PRE + NT]
        a_tr = np.unwrap(ev_ibr['theta'][i, :PRE + NT], axis=0)
        truth_v = v_tr[PRE:] - v_tr[:PRE].mean(0)
        truth_a = a_tr[PRE:] - a_tr[:PRE].mean(0)
        dip = float(np.maximum(-truth_v, 0.0).max())
        is_col = bool(dip >= 0.90)

        zv, za = make_r8_noise(390, ibr_src_idx[src], slot, len(si39))
        yv = truth_v[None, :, si39] + zv
        ya = truth_a[None, :, si39] + za

        bb_full, edf = linear_bb_predict_batch(X, si39, yv, ya)
        p_bb = bb_full[..., :39]
        p_lse = np.einsum('rts,ns->rtn', yv, graph39)
        stgw_port = Wave3DPortSTGW(
            space, st_ibr, si39,
            lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=edf,
        )
        p_port, recs_p = stgw_port.predict(bb_full, yv, ya, gate=True)
        stgw_full = Wave3DFullSTGW(
            space, st_ibr, si39,
            lam0=0.35, alpha_t=18.0, mu_kcl=50.0, lam_src=0.12,
            irls_steps=2, eps0=0.08, z_eb=2.0, bb_edf=edf,
        )
        p_full, _ = stgw_full.predict(bb_full, yv, ya, gate=True)

        U_in = pack_pmu(yv, ya)
        p_gru_ibr = gru_ibr.predict(U_in)
        p_esn_ibr = esn_ibr.predict(U_in)
        p_gru_r4 = gru_r4_39.predict(U_in)

        ibr_recs.append(dict(
            grid=390, event_idx=i, op=op, source_bus=src, slot_id=slot,
            dip=dip, collapse=is_col,
            rmse_bb=ev_hidden_rmse(p_bb, truth_v, ui39),
            rmse_lse=ev_hidden_rmse(p_lse, truth_v, ui39),
            rmse_primary=ev_hidden_rmse(p_port, truth_v, ui39),
            rmse_full=ev_hidden_rmse(p_full, truth_v, ui39),
            rmse_gru_ibr=ev_hidden_rmse(p_gru_ibr, truth_v, ui39),
            rmse_esn_ibr=ev_hidden_rmse(p_esn_ibr, truth_v, ui39),
            rmse_gru_r4=ev_hidden_rmse(p_gru_r4, truth_v, ui39),
            collapse_switch_frac=float(np.mean([int(r.get('collapse_mode', False)) for r in recs_p])),
        ))

    pred_lock_records['IEEE_39_IBR30'] = ibr_recs
    h3c_ports = eval_ibr_h3c_single_port(st_ibr, ev_ibr)
    for pr in h3c_ports:
        log(f"  R8 IBR30 H3c Port Bus {pr['gen_bus']} ({pr['device']}): "
            f"R2 {pr['r2_lin']:.4f} -> {pr['r2_nl']:.4f} | RMSE {pr['rel_rmse_pct']:+.1f}% | pivot<={pr['max_schur_pivot']:.3f}")

    # ---- LOCK PREDICTIONS BEFORE SCORING! ----
    pred_lock = dict(
        schema='R8-v3.1-OneShot-Prediction-Lock',
        r8_v31_freeze_sha_lf=v31_sha,
        shred_frozen_models_sha256=shred_sha,
        r8_data_lock_sha_lf=data_sha,
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        records=pred_lock_records,
        h3c_single_port=h3c_ports,
    )
    pred_p = R8_RUN_DIR / 'r8_pred_lock.json'
    pred_p.write_text(json.dumps(pred_lock, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pred_sha = sha256_lf(pred_p)
    (R8_RUN_DIR / 'r8_pred_lock.sha256').write_text(f'{pred_sha}  r8_pred_lock.json\n', encoding='utf-8')
    log(f'[LOCKED PREDICTIONS] r8_pred_lock.json SHA-256={pred_sha}')

    # ---- ONE-SHOT FROZEN HOLM SCORING ----
    log('=== Calling Frozen r8_v3_eval_template.evaluate_confirmation_family ONCE ===')
    sync_verdict = evaluate_confirmation_family(all_sync_records, alpha=0.05)

    # Secondary check for IEEE 14 H1c_DeepCV & SHRED_R4 (explicitly NOT in IEEE 14 primary m=3 Holm)
    def sec_test(recs, band_name, num_k, den_k):
        by_s = {}
        for r in recs:
            if r['band'] != band_name:
                continue
            by_s.setdefault(int(r['source_bus']), []).append(
                math.log(max(r[num_k], 1e-12)) - math.log(max(r[den_k], 1e-12))
            )
        arr = np.array([float(np.mean(v)) for _, v in sorted(by_s.items())], dtype=float)
        return exact_sign_flip_p(arr, margin=0.0)

    ieee14_recs = pred_lock_records['IEEE_14']
    ieee14_secondary = dict(
        H1c_DeepCV_secondary=sec_test(ieee14_recs, 'Fault', 'rmse_primary', 'rmse_gru_deep'),
        H1c_ESN_Deep_secondary=sec_test(ieee14_recs, 'Fault', 'rmse_primary', 'rmse_esn_deep'),
        H1c_GRU_R4_aux=sec_test(ieee14_recs, 'Fault', 'rmse_primary', 'rmse_gru_r4'),
    )

    # IBR30 Independent Family H3a (non-collapse) & H3b (collapse)
    def ibr_subset_verdict(sub_recs, label):
        if not sub_recs:
            return dict(n_events=0)
        def prms(k):
            return float(np.sqrt(np.mean([r[k] ** 2 for r in sub_recs])))
        def cl_test(den_k):
            by_s = {}
            for r in sub_recs:
                by_s.setdefault(int(r['source_bus']), []).append(
                    math.log(max(r['rmse_primary'], 1e-12)) - math.log(max(r[den_k], 1e-12))
                )
            return exact_sign_flip_p(np.array([float(np.mean(v)) for _, v in sorted(by_s.items())]), 0.0)
        t_bb = cl_test('rmse_bb')
        t_lse = cl_test('rmse_lse')
        t_gru = cl_test('rmse_gru_ibr')
        t_esn = cl_test('rmse_esn_ibr')
        adj = holm_adjust([t_bb['p_one_sided'], t_lse['p_one_sided'], t_gru['p_one_sided']])
        for rec, ph in zip((t_bb, t_lse, t_gru), adj):
            rec['p_holm_3'] = float(ph)
            rec['pass'] = bool(ph <= 0.05)
        out = dict(
            label=label, n_events=len(sub_recs),
            pooled_rms=dict(
                BB=prms('rmse_bb'), LSE=prms('rmse_lse'), STGW_Port=prms('rmse_primary'),
                STGW_Full=prms('rmse_full'), GRU_IBR=prms('rmse_gru_ibr'),
                ESN_IBR=prms('rmse_esn_ibr'), GRU_R4=prms('rmse_gru_r4'),
            ),
            vs_BB=t_bb, vs_LSE=t_lse, vs_GRU_IBR=t_gru, vs_ESN_IBR=t_esn,
            collapse_switch_rate=float(np.mean([r['collapse_switch_frac'] for r in sub_recs])),
            all_3_confirmed=bool(all(t['pass'] for t in (t_bb, t_lse, t_gru))),
        )
        pr = out['pooled_rms']
        log(f"  R8 IBR30 {label:16s} (n={len(sub_recs):2d}): BB={pr['BB']:.5f} LSE={pr['LSE']:.5f} "
            f"GRU_IBR={pr['GRU_IBR']:.5f} ESN_IBR={pr['ESN_IBR']:.5f} STGW={pr['STGW_Port']:.5f} | "
            f"p_holm(BB/LSE/GRU)={t_bb['p_holm_3']:.4g}/{t_lse['p_holm_3']:.4g}/{t_gru['p_holm_3']:.4g} | "
            f"CONFIRMED={out['all_3_confirmed']}")
        return out

    ibr_verdict = dict(
        H3a_stable_fault=ibr_subset_verdict([r for r in ibr_recs if not r['collapse']], 'H3a_stable_fault'),
        H3b_voltage_collapse=ibr_subset_verdict([r for r in ibr_recs if r['collapse']], 'H3b_collapse'),
        H3c_single_port=h3c_ports,
    )

    final_verdict = dict(
        schema='R8-v3.1-Final-OneShot-Verdict',
        locks=dict(
            r8_v31_freeze_sha_lf=v31_sha,
            shred_frozen_models_sha256=shred_sha,
            r8_data_lock_sha_lf=data_sha,
            r8_pred_lock_sha_lf=pred_sha,
        ),
        sync_confirmation_family=sync_verdict,
        ieee14_secondary_shred=ieee14_secondary,
        sync_band_summaries=grid_summaries,
        ibr30_independent_family=ibr_verdict,
    )
    out_v = R8_RUN_DIR / 'r8_v31_final_verdict.json'
    out_v.write_text(json.dumps(final_verdict, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    log('=== FINAL R8 v3.1 ONE-SHOT CONFIRMATORY VERDICT ===')
    for gname, rep in sync_verdict.items():
        h1a = rep['H1a_fault_lt_BB']
        h1b = rep['H1b_fault_lt_LSE']
        h2 = rep['H2_mild_noninf_1pct']
        h1c = rep.get('H1c_fault_lt_SHRED')
        s_h1c = f"H1c={h1c['geom_ratio_pct']:+.1f}% (pH={h1c['p_holm']:.4g}, {h1c['pass']})" if h1c else 'H1c=secondary(m=3)'
        log(f"  {gname:8s}: H1a={h1a['geom_ratio_pct']:+.1f}% (pH={h1a['p_holm']:.4g}, {h1a['pass']}) | "
            f"H1b={h1b['geom_ratio_pct']:+.1f}% (pH={h1b['p_holm']:.4g}, {h1b['pass']}) | "
            f"{s_h1c} | H2={h2['geom_ratio_pct']:+.2f}% (pH={h2['p_holm']:.4g}, {h2['pass']}) | "
            f"ALL_CONFIRMED={rep['all_confirmed']}")
    log(f"  IEEE_14 Secondary GRU(Dev-Deep): {ieee14_secondary['H1c_DeepCV_secondary']['geom_ratio_pct']:+.1f}% "
        f"(p={ieee14_secondary['H1c_DeepCV_secondary']['p_one_sided']:.4g})")
    log(f'Saved {out_v} | total={time.perf_counter()-t_all:.1f}s')


if __name__ == '__main__':
    main()
