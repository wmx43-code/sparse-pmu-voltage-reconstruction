"""R8 v3.1 Step 2: Generate Strictly Independent New-Source Confirmation Blind Cohort R8
in ANDES 1.10.1 (IEEE 14, IEEE 39, IEEE 118, and real closed-loop IEEE 39-IBR30).

Prerequisites verified BEFORE generating a single event:
  1. r8_v3.1_method_lock.json matches r8_v3.1_method_lock.sha256 (6ec3298f...)
  2. All 7 frozen E21 code files match their frozen LF SHA-256
  3. r8_shred_frozen_models.pkl matches r8_shred_frozen_models.sha256 (pre-trained on DEV only!)

Strict Exclusions (per r8_v3.1_protocol.md §3):
  - Zero overlap in operating points / load scaling with R4 (1.0), R5, R6 (0.95/1.05, -1.75), R7 (0.97/1.03, +/-0.75):
      * Sync grids (14, 39, 118): op=0 (+1.10*p_diff, load=0.93x), op=1 (-1.10*p_diff, load=1.07x)
      * IEEE 39-IBR30: op=0 (+0.50*p_diff, load=0.94x stable), op=1 (-0.50*p_diff, load=1.06x collapse pressure)
  - IEEE 118: 24 NEVER-USED non-slack buses randomly drawn (seed [20261221, 118, 0]) from 57 unseen buses!
  - IEEE 39-IBR30: 12 unseen non-slack buses strictly disjoint from events_ibr39_dev & events_ibr39_r6_blind!
  - Exact 176 frames (PRE=48 + NT=128 at 50 Hz = 3.52 s).
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
R4 = EXP_ROOT / 'E14_dev' / 'R4_dev'
R5 = EXP_ROOT / 'E15' / 'D_mis_dev'
R6 = EXP_ROOT / 'E18' / 'R6'
R7 = EXP_ROOT / 'E19' / 'R7_data'
D_DEEP = EXP_ROOT / 'E20' / 'D_deep_dev'
IBR_XLSX = EXP_ROOT / 'E18' / 'ieee39_ibr30.xlsx'

DATA_DIR = R8_RUN_DIR / 'data'
DATA_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.02
PRE = 48
NT = 128
T_TOTAL = PRE + NT  # 176 frames = 3.52 s
ON8 = 1.46
OFF8_MOD = 1.90
OFF8_FLT = 1.68  # brand-new 0.22 s fault clearing duration (differs from R6 0.42s & R7 0.24s!)

# Tier definitions matching R8 v3.1 protocol (dip = max(-(V[PRE:] - V[:PRE].mean(0))))
TIER_CFGS = {
    0: dict(name='Mild',       dv_lo=0.004, dv_hi=0.0185, target=0.011, min_v=0.85, ckind='hold',  off_t=OFF8_MOD, g_ratio=0.45),
    1: dict(name='Moderate',   dv_lo=0.025, dv_hi=0.075,  target=0.048, min_v=0.75, ckind='hold',  off_t=OFF8_MOD, g_ratio=0.28),
    2: dict(name='Transition', dv_lo=0.085, dv_hi=0.145,  target=0.115, min_v=0.60, ckind='pulse', off_t=OFF8_MOD, g_ratio=0.20),
    3: dict(name='Fault',      dv_lo=0.165, dv_hi=0.380,  target=0.240, min_v=0.42, ckind='pulse', off_t=OFF8_FLT, g_ratio=0.14),
}


def _patch_andes():
    if 'F:/claude1/tmp/review4/runtime' not in sys.path:
        sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
    t5_dir = str(EXP_ROOT / 'E20' / 'T5_ibr')
    if t5_dir not in sys.path:
        sys.path.insert(0, t5_dir)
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
    return andes


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def sha256_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(msg: str):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def verify_pre_data_locks():
    lock_p = R8_V31_DIR / 'r8_v3.1_method_lock.json'
    sha_p = R8_V31_DIR / 'r8_v3.1_method_lock.sha256'
    exp = sha_p.read_text(encoding='utf-8').strip().split()[0]
    act = sha256_lf(lock_p)
    assert act == exp, f'R8 v3.1 lock mismatch: {act} != {exp}'
    lock = json.loads(lock_p.read_text(encoding='utf-8'))
    for fname, info in lock['frozen_code_hashes'].items():
        fp = (R8_V3_DIR / fname) if fname.startswith('r8_') else (E21_ROOT / fname)
        assert sha256_lf(fp) == info['sha256_lf'], f'Frozen code changed: {fname}'

    shred_pkl = R8_RUN_DIR / 'r8_shred_frozen_models.pkl'
    shred_sha_p = R8_RUN_DIR / 'r8_shred_frozen_models.sha256'
    assert shred_pkl.exists() and shred_sha_p.exists(), 'Must run step1_train_freeze_shred.py BEFORE R8 data!'
    s_exp = shred_sha_p.read_text(encoding='utf-8').strip().split()[0]
    s_act = sha256_raw(shred_pkl)
    assert s_act == s_exp, f'SHRED frozen weights mismatch: {s_act} != {s_exp}'
    log(f'[VERIFIED] R8 v3.1 lock={act[:16]}... | Frozen SHRED={s_act[:16]}...')
    return act, s_act


def build_r8_static_sync(n: int):
    _patch_andes()
    sys.path.insert(0, str(EXP_ROOT / 'E14'))
    from gls_risk import read_npz, md, ext118
    import numpy as np

    st4 = read_npz(R4 / f'static_{n}.npz')
    out = {k: np.array(st4[k], copy=True) for k in st4.keys()}
    p0_base = st4['pv_schedule_p'][0].copy()
    p_diff = st4['pv_schedule_p'][1] - st4['pv_schedule_p'][0]

    # Brand-new load scalings (0.93 / 1.07) & dispatch coeff (+/-1.10) — disjoint from R4/R5/R6/R7!
    op_specs = [(+1.10, 0.93), (-1.10, 1.07)]
    pv_sched, load_scales = [], []
    V0_list, th0_list, Pg0_list, Qg0_list = [], [], [], []
    Ifr0_list, Ito0_list, Pnet0_list, Qnet0_list, Pload0_list, Qload0_list = [], [], [], [], [], []

    for oi, (coeff, lsc) in enumerate(op_specs):
        s = ext118.create(-1) if n == 118 else md.create(n, -1)
        p_new = np.maximum(p0_base + coeff * p_diff, 0.05)
        disp = {int(b): float(p) for b, p in zip(st4['pv_bus'], p_new)}
        s.PV.p0.v[:] = [disp[int(b)] for b in s.PV.bus.v]
        s.PQ.p0.v[:] = s.PQ.p0.v * lsc
        s.PQ.q0.v[:] = s.PQ.q0.v * lsc
        assert s.PFlow.run(), f'R8 PFlow failed grid={n} op={oi} coeff={coeff} lsc={lsc}'

        pv_sched.append(p_new)
        load_scales.append(lsc)
        v0 = np.asarray(s.Bus.v.v, float).copy()
        th0 = np.asarray(s.Bus.a.v, float).copy()
        V0_list.append(v0)
        th0_list.append(th0)
        s.TDS.config.tf = 0.05
        s.TDS.config.tstep = 0.01
        s.TDS.config.fixt = 1
        s.TDS.init()
        g = s.GENROU
        bus_to_g = {int(b): pos for pos, b in enumerate(g.bus.v)}
        Pg0_list.append(np.array([float(g.Pe.v[bus_to_g[int(b)]]) for b in st4['gen_bus']]))
        Qg0_list.append(np.array([float(g.Qe.v[bus_to_g[int(b)]]) for b in st4['gen_bus']]))

        vc = v0 * np.exp(1j * th0)
        bmap = {int(b): i for i, b in enumerate(st4['bus_ids'])}
        ef = [bmap[int(b)] for b in st4['edge_from']]
        et = [bmap[int(b)] for b in st4['edge_to']]
        Ifr0_list.append(st4['Yff'] * vc[ef] + st4['Yft'] * vc[et])
        Ito0_list.append(st4['Ytf'] * vc[ef] + st4['Ytt'] * vc[et])
        Snet = vc * np.conj(st4['Ybus'] @ vc)
        Pnet0_list.append(Snet.real)
        Qnet0_list.append(Snet.imag)
        # Note: st4['Pload0'][0] is base unscaled PQ load (check: R7 scaled Pload0[oi] * lsc)
        Pload0_list.append(st4['Pload0'][0] * lsc)
        Qload0_list.append(st4['Qload0'][0] * lsc)

    out['pv_schedule_p'] = np.array(pv_sched)
    out['load_scales'] = np.array(load_scales)
    out['V0'] = np.array(V0_list)
    out['theta0'] = np.array(th0_list)
    out['Pg0'] = np.array(Pg0_list)
    out['Qg0'] = np.array(Qg0_list)
    out['I_from0'] = np.array(Ifr0_list)
    out['I_to0'] = np.array(Ito0_list)
    out['Pnet0'] = np.array(Pnet0_list)
    out['Qnet0'] = np.array(Qnet0_list)
    out['Pload0'] = np.array(Pload0_list)
    out['Qload0'] = np.array(Qload0_list)
    out['t'] = np.arange(T_TOTAL, dtype=float) * DT
    out['pre_frames'] = np.int64(PRE)
    return out


def select_r8_sources(n: int, st8: dict):
    import numpy as np
    all_b = [int(x) for x in st8['bus_ids']]
    slack_b = int(st8['reference_bus'])
    non_slack = [b for b in all_b if b != slack_b]

    if n == 14:
        # All 14 buses (bus-count cap; bus 1 has GENROU + slack so check if all 14 work!)
        return np.array(all_b, dtype=int)
    if n == 39:
        idx = np.rint(np.linspace(0, len(non_slack) - 1, 24)).astype(int)
        return np.array([non_slack[i] for i in idx], dtype=int)
    if n == 118:
        # Strictly exclude ALL 60 buses ever used in R4, R5, D_deep, R6, R7!
        used = set()
        for p in (
            R4 / 'events_118.npz',
            R5 / 'events_118.npz',
            D_DEEP / 'events_118.npz',
            R6 / 'events_r6_118.npz',
            R7 / 'events_r7_118.npz',
        ):
            with np.load(p, allow_pickle=False) as z:
                used |= set(int(x) for x in z['source_bus'])
        unused = sorted(b for b in non_slack if b not in used)
        assert len(unused) >= 24, f'Only {len(unused)} unused IEEE 118 buses!'
        rng = np.random.default_rng([20261221, 118, 0])
        chosen = sorted(rng.choice(unused, size=24, replace=False).tolist())
        return np.array(chosen, dtype=int)
    raise ValueError(n)


def _sim_one_sync(n, pv_bus, pv_p, lsc, bus_ids, gen_bus, edge_from, edge_to, Yff, Yft, Ytf, Ytt,
                  src_bus, ckind, g_val, b_val, off_t):
    import numpy as np
    _patch_andes()
    cw_dir = str(EXP_ROOT / 'cross_grid')
    if cw_dir not in sys.path:
        sys.path.insert(0, cw_dir)
    import cross_run as first
    first.ON_CROSS = ON8
    first.OFF_CROSS = off_t
    first.configure(n)
    ratio = abs(float(b_val)) / max(abs(float(g_val)), 1e-6)
    s = first.create_grid(n, -1, (int(src_bus), ckind, float(g_val), ratio))
    disp = {int(b): float(p) for b, p in zip(pv_bus, pv_p)}
    s.PV.p0.v[:] = [disp[int(b)] for b in s.PV.bus.v]
    s.PQ.p0.v[:] = s.PQ.p0.v * float(lsc)
    s.PQ.q0.v[:] = s.PQ.q0.v * float(lsc)
    sh_pos = s.Shunt.idx.v.index('test_mixed_pulse')
    s.Shunt.g.v[sh_pos] = float(g_val)
    s.Shunt.b.v[sh_pos] = float(b_val)
    if not s.PFlow.run():
        return None
    t0_grid = ON8 - PRE * DT
    t_eval = t0_grid + np.arange(T_TOTAL) * DT
    s.TDS.config.tf = float(t_eval[-1] + 0.04)
    s.TDS.config.tstep = 0.01
    s.TDS.config.fixt = 1
    s.TDS.config.criteria = 0
    s.TDS.init()
    ok = s.TDS.run()
    if not ok or s.dae.t < t_eval[-1] - 1e-6:
        return None

    t_sim = np.asarray(s.dae.ts.t, float)
    y_sim = np.asarray(s.dae.ts.y, float)
    ts_z = np.asarray(s.dae.ts.z)
    lim_changed = bool(ts_z.ndim == 2 and ts_z.shape[0] > 1 and np.any(ts_z != ts_z[0:1, :]))

    v_idx = np.asarray(s.Bus.v.a, int)
    a_idx = np.asarray(s.Bus.a.a, int)
    V = np.column_stack([np.interp(t_eval, t_sim, y_sim[:, k]) for k in v_idx])
    Th = np.column_stack([np.interp(t_eval, t_sim, y_sim[:, k]) for k in a_idx])

    g = s.GENROU
    bus_to_g = {int(b): pos for pos, b in enumerate(g.bus.v)}
    pe_a = [int(g.Pe.a[bus_to_g[int(b)]]) for b in gen_bus]
    qe_a = [int(g.Qe.a[bus_to_g[int(b)]]) for b in gen_bus]
    Pg = np.column_stack([np.interp(t_eval, t_sim, y_sim[:, k]) for k in pe_a])
    Qg = np.column_stack([np.interp(t_eval, t_sim, y_sim[:, k]) for k in qe_a])

    vc = V * np.exp(1j * Th)
    bmap = {int(b): i for i, b in enumerate(bus_ids)}
    ef = np.array([bmap[int(b)] for b in edge_from], int)
    et = np.array([bmap[int(b)] for b in edge_to], int)
    I_from = vc[:, ef] * Yff[None, :] + vc[:, et] * Yft[None, :]
    I_to = vc[:, ef] * Ytf[None, :] + vc[:, et] * Ytt[None, :]

    v0 = V[:PRE].mean(axis=0, keepdims=True)
    # Exact negative dip definition matching e21_common.band_of(depth)
    dip = float(np.maximum(-(V[PRE:PRE + NT] - v0), 0.0).max())
    min_v = float(V[PRE:PRE + NT].min())
    return dict(V=V, theta=Th, Pg=Pg, Qg=Qg, I_from=I_from, I_to=I_to,
                dip=dip, min_v=min_v, lim_changed=lim_changed, g_val=g_val, b_val=b_val)


def _worker_sync_event(task):
    import numpy as np
    (n, op, src_bus, slot_id, tier_id, z_diag,
     pv_bus, pv_p, lsc, bus_ids, gen_bus, edge_from, edge_to, Yff, Yft, Ytf, Ytt) = task
    cfg = TIER_CFGS[tier_id]
    dv_lo, dv_hi, target = cfg['dv_lo'], cfg['dv_hi'], cfg['target']
    min_v_req = cfg['min_v']
    ckind = cfg['ckind']
    if tier_id == 1 and op == 1:
        ckind = 'pulse'
    off_t = cfg['off_t']
    g_ratio = cfg['g_ratio']

    b_mag = target / max(z_diag * max(1.0 - target, 0.35), 1e-4)
    best = None
    best_dist = 1e9

    for attempt in range(6):
        b_val = -b_mag
        g_val = g_ratio * b_mag
        res = _sim_one_sync(n, pv_bus, pv_p, lsc, bus_ids, gen_bus, edge_from, edge_to, Yff, Yft, Ytf, Ytt,
                            src_bus, ckind, g_val, b_val, off_t)
        if res is None:
            b_mag *= 0.65
            continue
        dip, mv = res['dip'], res['min_v']
        in_band = (dv_lo <= dip <= dv_hi) and (mv >= min_v_req)
        dist = 0.0 if in_band else abs(dip - target) + (1.0 if mv < min_v_req else 0.0)
        if best is None or dist < best_dist:
            best = res
            best_dist = dist
        if in_band:
            break
        if mv < min_v_req:
            b_mag *= 0.68
        else:
            ratio_adj = float(np.clip(target / max(dip, 1e-5), 0.35, 3.2))
            b_mag *= ratio_adj

    assert best is not None, f'Failed sync event n={n} op={op} src={src_bus} tier={tier_id}'
    best['op'] = int(op)
    best['source_bus'] = int(src_bus)
    best['slot_id'] = int(slot_id)
    best['tier_id'] = int(tier_id)
    return best


def _worker_ibr_event(task):
    import numpy as np
    (op, src_bus, slot_id, kind, lsc, pv_map, gv, bv, bus_ids, gen_bus, edge_from, edge_to, Yff, Yft, Ytf, Ytt) = task
    andes = _patch_andes()
    s = andes.load(str(IBR_XLSX), setup=False, no_output=True)
    pv_bus_to_idx = {int(b): idx for idx, b in zip(s.PV.idx.v, s.PV.bus.v)}
    reg_id = 1
    for b in (32, 34):
        pll_id = f'PLL_IBR_{b}'
        s.add('PLL1', dict(idx=pll_id, bus=b, Kp=50.0, Ki=500.0))
        s.add('REGCP1', dict(idx=reg_id, bus=b, gen=pv_bus_to_idx[b], Sn=100.0,
                             Tg=0.05, pll=pll_id, gammap=1.0, gammaq=1.0,
                             Rrpwr=999.0, Brkpt=0.8, Zerox=0.5, Lvplsw=1.0, Lvpl1=10.0,
                             Volim=1.2, Lvpnt1=1.0, Lvpnt0=0.4, Iolim=0.0, Tfltr=0.05,
                             Khv=0.7, Iqrmax=999.0, Iqrmin=-999.0, Accel=0.0))
        s.add('REECA1', dict(idx=reg_id, reg=reg_id, PFFLAG=0, VFLAG=0, QFLAG=0, PFLAG=0, PQFLAG=0,
                             Vdip=0.8, Vup=1.1, Trv=0.02, dbd1=-0.02, dbd2=0.02, Kqv=10.0,
                             Iqh1=999.0, Iql1=-999.0, Vref0=1.0, Iqfrz=0.0, Thld=-2.0, Thld2=1.0,
                             Tp=0.05, QMax=999.0, QMin=-999.0, VMAX=999.0, VMIN=-999.0,
                             Kqp=1.0, Kqi=0.1, Kvp=1.0, Kvi=0.1, Vref1=1.0, Tiq=0.02,
                             dPmax=999.0, dPmin=-999.0, PMAX=999.0, PMIN=-999.0, Imax=20.0, Tpord=0.02,
                             Vq1=0.2, Iq1=2.0, Vq2=0.4, Iq2=4.0, Vq3=0.8, Iq3=8.0, Vq4=1.0, Iq4=10.0,
                             Vp1=0.2, Ip1=2.0, Vp2=0.4, Ip2=4.0, Vp3=0.8, Ip3=8.0, Vp4=1.0, Ip4=10.0))
        reg_id += 1
    s.add('REGCV1', dict(idx=1, bus=37, gen=pv_bus_to_idx[37], Sn=540.0,
                         gammap=1.0, gammaq=1.0, M=6.0, D=15.0, kw=10.0, kv=0.05,
                         kp1=0.5, ki1=20.0, kp2=0.5, ki2=20.0, ra=0.0, xs=0.15,
                         imax=1.5, Tp=0.05, Tq=0.05))
    t_off = OFF8_MOD if kind == 'fault_pulse' else None
    s.add('Shunt', dict(idx='PERT_SH', bus=int(src_bus), u=0, g=float(gv), b=float(bv)))
    s.add('Toggle', dict(idx='PERT_ON', model='Shunt', dev='PERT_SH', t=float(ON8)))
    if t_off is not None:
        s.add('Toggle', dict(idx='PERT_OFF', model='Shunt', dev='PERT_SH', t=float(t_off)))
    s.setup()
    s.PV.p0.v[:] = [pv_map[int(b)] for b in s.PV.bus.v]
    s.PQ.p0.v[:] = s.PQ.p0.v * float(lsc)
    s.PQ.q0.v[:] = s.PQ.q0.v * float(lsc)
    assert s.PFlow.run(), f'IBR30 PFlow failed op={op} src={src_bus}'

    t0_grid = ON8 - PRE * DT
    t_eval = t0_grid + np.arange(T_TOTAL) * DT
    s.TDS.config.tf = float(t_eval[-1] + 0.04)
    s.TDS.config.tstep = 0.01
    s.TDS.config.fixt = 1
    s.TDS.config.criteria = 0
    s.TDS.init()
    ok = s.TDS.run()
    assert ok and s.dae.t >= t_eval[-1] - 1e-6, f'IBR30 TDS failed op={op} src={src_bus} kind={kind}'

    ts_t = np.asarray(s.dae.ts.t, float)
    ts_y = np.asarray(s.dae.ts.y, float)
    nb = len(bus_ids)
    V = np.column_stack([np.interp(t_eval, ts_t, ts_y[:, s.Bus.v.a[j]]) for j in range(nb)])
    Th = np.column_stack([np.interp(t_eval, ts_t, ts_y[:, s.Bus.a.a[j]]) for j in range(nb)])

    dev_map = {}
    for pos, b in enumerate(s.GENROU.bus.v):
        dev_map[int(b)] = (s.GENROU.Pe.a[pos], s.GENROU.Qe.a[pos])
    for pos, b in enumerate(s.REGCP1.bus.v):
        dev_map[int(b)] = (s.REGCP1.Pe.a[pos], s.REGCP1.Qe.a[pos])
    for pos, b in enumerate(s.REGCV1.bus.v):
        dev_map[int(b)] = (s.REGCV1.Pe.a[pos], s.REGCV1.Qe.a[pos])
    Pg = np.column_stack([np.interp(t_eval, ts_t, ts_y[:, dev_map[int(b)][0]]) for b in gen_bus])
    Qg = np.column_stack([np.interp(t_eval, ts_t, ts_y[:, dev_map[int(b)][1]]) for b in gen_bus])

    vc = V * np.exp(1j * Th)
    bmap = {int(b): i for i, b in enumerate(bus_ids)}
    ef = np.array([bmap[int(b)] for b in edge_from], int)
    et = np.array([bmap[int(b)] for b in edge_to], int)
    I_from = vc[:, ef] * Yff[None, :] + vc[:, et] * Yft[None, :]
    I_to = vc[:, ef] * Ytf[None, :] + vc[:, et] * Ytt[None, :]

    v0 = V[:PRE].mean(axis=0, keepdims=True)
    dip = float(np.maximum(-(V[PRE:PRE + NT] - v0), 0.0).max())
    min_v = float(V[PRE:PRE + NT].min())
    return dict(
        op=int(op), source_bus=int(src_bus), slot_id=int(slot_id), kind=kind,
        g_val=float(gv), b_val=float(bv), dip=dip, min_v=min_v,
        V=V, theta=Th, Pg=Pg, Qg=Qg, I_from=I_from, I_to=I_to,
    )


def build_r8_static_ibr39():
    import numpy as np
    andes = _patch_andes()
    sys.path.insert(0, str(EXP_ROOT / 'E14'))
    from gls_risk import read_npz

    st4 = read_npz(R4 / 'static_39.npz')
    out = {k: np.array(st4[k], copy=True) for k in st4.keys()}
    p0_base = st4['pv_schedule_p'][0].copy()
    p_diff = st4['pv_schedule_p'][1] - st4['pv_schedule_p'][0]
    # Brand-new IBR30 operating points (0.94 / 1.06, +/-0.50*p_diff) — disjoint from R6 IBR (0.95/1.05)!
    op_specs = [(+0.50, 0.94), (-0.50, 1.06)]
    pv_sched, load_scales = [], []
    V0_list, th0_list, Pload0_list, Qload0_list = [], [], [], []
    for oi, (coeff, lsc) in enumerate(op_specs):
        p_new = np.maximum(p0_base + coeff * p_diff, 0.05)
        pv_map = {int(b): float(p) for b, p in zip(st4['pv_bus'], p_new)}
        s = andes.load(str(IBR_XLSX), setup=False, no_output=True)
        s.setup()
        s.PV.p0.v[:] = [pv_map[int(b)] for b in s.PV.bus.v]
        s.PQ.p0.v[:] = s.PQ.p0.v * lsc
        s.PQ.q0.v[:] = s.PQ.q0.v * lsc
        assert s.PFlow.run(), f'R8 IBR static PFlow failed op={oi}'
        pv_sched.append(p_new)
        load_scales.append(lsc)
        V0_list.append(np.asarray(s.Bus.v.v, float).copy())
        th0_list.append(np.asarray(s.Bus.a.v, float).copy())
        Pload0_list.append(st4['Pload0'][0] * lsc)
        Qload0_list.append(st4['Qload0'][0] * lsc)

    out['pv_schedule_p'] = np.array(pv_sched)
    out['load_scales'] = np.array(load_scales)
    out['V0'] = np.array(V0_list)
    out['theta0'] = np.array(th0_list)
    out['Pload0'] = np.array(Pload0_list)
    out['Qload0'] = np.array(Qload0_list)
    out['t'] = np.arange(T_TOTAL, dtype=float) * DT
    out['pre_frames'] = np.int64(PRE)
    return out


def main():
    import numpy as np
    t_all = time.perf_counter()
    v31_sha, shred_sha = verify_pre_data_locks()

    lock_summary = dict(
        schema='R8-v3.1-Independent-Blind-Data-Lock',
        r8_v31_freeze_sha_lf=v31_sha,
        shred_frozen_models_sha256=shred_sha,
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        frames=dict(pre=PRE, nt=NT, total=T_TOTAL, dt=DT),
        grids={},
    )

    # ---- Part A: Synchronous Grids (IEEE 14, 39, 118) ----
    for n in (14, 39, 118):
        t0 = time.perf_counter()
        log(f'=== Generating R8 Independent Blind Data: IEEE-{n} ===')
        st8 = build_r8_static_sync(n)
        st_path = DATA_DIR / f'static_r8_{n}.npz'
        np.savez(st_path, **st8)

        srcs = select_r8_sources(n, st8)
        log(f'  IEEE-{n} selected {len(srcs)} sources: {srcs.tolist()}')
        Z_bus = np.linalg.inv(st8['Ybus'])
        bus_ids = [int(b) for b in st8['bus_ids']]

        # Per source: 6 events = 2 Mild (op 0,1) + 2 Fault (op 0,1) + 1 Moderate + 1 Transition
        tasks = []
        for s_idx, sb in enumerate(srcs):
            ib = bus_ids.index(int(sb))
            z_diag = float(abs(Z_bus[ib, ib]))
            slot_specs = [
                (0, 0, 0),            # slot 0: op=0 Mild
                (1, 1, 0),            # slot 1: op=1 Mild
                (2, 0, 3),            # slot 2: op=0 Fault
                (3, 1, 3),            # slot 3: op=1 Fault
                (4, s_idx % 2, 1),    # slot 4: Moderate
                (5, 1 - s_idx % 2, 2) # slot 5: Transition
            ]
            for slot_id, op, tier_id in slot_specs:
                tasks.append((
                    n, op, int(sb), slot_id, tier_id, z_diag,
                    st8['pv_bus'], st8['pv_schedule_p'][op], float(st8['load_scales'][op]),
                    st8['bus_ids'], st8['gen_bus'], st8['edge_from'], st8['edge_to'],
                    st8['Yff'], st8['Yft'], st8['Ytf'], st8['Ytt'],
                ))

        with ProcessPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(_worker_sync_event, tasks))

        ev_pack = dict(
            op=np.array([r['op'] for r in results], int),
            source_bus=np.array([r['source_bus'] for r in results], int),
            slot_id=np.array([r['slot_id'] for r in results], int),
            tier_id=np.array([r['tier_id'] for r in results], int),
            dip=np.array([r['dip'] for r in results], float),
            min_v=np.array([r['min_v'] for r in results], float),
            lim_changed=np.array([r['lim_changed'] for r in results], bool),
            g_val=np.array([r['g_val'] for r in results], float),
            b_val=np.array([r['b_val'] for r in results], float),
            V=np.stack([r['V'] for r in results]),
            theta=np.stack([r['theta'] for r in results]),
            Pg=np.stack([r['Pg'] for r in results]),
            Qg=np.stack([r['Qg'] for r in results]),
            I_from=np.stack([r['I_from'] for r in results]),
            I_to=np.stack([r['I_to'] for r in results]),
            t=st8['t'],
        )
        ev_path = DATA_DIR / f'events_r8_{n}.npz'
        np.savez(ev_path, **ev_pack)

        tier_stats = {}
        for tid, cfg in TIER_CFGS.items():
            m = ev_pack['tier_id'] == tid
            dips = ev_pack['dip'][m]
            mvs = ev_pack['min_v'][m]
            tier_stats[cfg['name']] = dict(
                count=int(m.sum()),
                dip_min=float(dips.min()), dip_med=float(np.median(dips)), dip_max=float(dips.max()),
                min_v_min=float(mvs.min()),
            )
            log(f"  IEEE-{n:3d} {cfg['name']:10s} (n={int(m.sum()):2d}): "
                f"dip={dips.min():.4f}..{np.median(dips):.4f}..{dips.max():.4f} | minV={mvs.min():.3f}")

        lock_summary['grids'][f'IEEE_{n}'] = dict(
            n_sources=len(srcs), n_events=len(results),
            sources=srcs.tolist(),
            load_scales=st8['load_scales'].tolist(),
            static_sha256=sha256_raw(st_path),
            events_sha256=sha256_raw(ev_path),
            tiers=tier_stats,
        )
        log(f'  IEEE-{n} completed in {time.perf_counter()-t0:.1f}s ({len(results)} events)')

    # ---- Part B: Real Closed-Loop IEEE 39-IBR30 (12 unseen sources x 3 events = 36 events) ----
    t0 = time.perf_counter()
    log('=== Generating R8 Independent Blind Data: IEEE 39-IBR30 ===')
    st_ibr = build_r8_static_ibr39()
    st_ibr_path = DATA_DIR / 'static_r8_ibr39.npz'
    np.savez(st_ibr_path, **st_ibr)

    used_ibr = set()
    for fn in ('events_ibr39_dev.npz', 'events_ibr39_r6_blind.npz'):
        with np.load(R6 / fn, allow_pickle=False) as z:
            used_ibr |= set(int(x) for x in z['source_bus'])
    slack39 = int(st_ibr['reference_bus'])
    gen39 = set(int(b) for b in st_ibr['gen_bus'])
    cand_ibr = [int(b) for b in st_ibr['bus_ids'] if int(b) not in used_ibr and int(b) != slack39 and int(b) not in gen39]
    idx_ibr = np.rint(np.linspace(0, len(cand_ibr) - 1, 12)).astype(int)
    srcs_ibr = [cand_ibr[i] for i in idx_ibr]
    log(f'  IBR30 selected 12 unseen non-gen sources (disjoint from dev & R6): {srcs_ibr}')

    pv_maps = [
        {int(b): float(p) for b, p in zip(st_ibr['pv_bus'], st_ibr['pv_schedule_p'][op])}
        for op in (0, 1)
    ]
    ibr_tasks = []
    for sb in srcs_ibr:
        # 2 stable faults at op=0 (0.94x) + 1 collapse-pressure fault at op=1 (1.06x)
        ibr_tasks.append((0, sb, 0, 'fault_pulse', float(st_ibr['load_scales'][0]), pv_maps[0], 0.38, -0.95,
                          st_ibr['bus_ids'], st_ibr['gen_bus'], st_ibr['edge_from'], st_ibr['edge_to'],
                          st_ibr['Yff'], st_ibr['Yft'], st_ibr['Ytf'], st_ibr['Ytt']))
        ibr_tasks.append((0, sb, 1, 'step', float(st_ibr['load_scales'][0]), pv_maps[0], 0.28, -0.50,
                          st_ibr['bus_ids'], st_ibr['gen_bus'], st_ibr['edge_from'], st_ibr['edge_to'],
                          st_ibr['Yff'], st_ibr['Yft'], st_ibr['Ytf'], st_ibr['Ytt']))
        ibr_tasks.append((1, sb, 2, 'fault_pulse', float(st_ibr['load_scales'][1]), pv_maps[1], 0.38, -0.95,
                          st_ibr['bus_ids'], st_ibr['gen_bus'], st_ibr['edge_from'], st_ibr['edge_to'],
                          st_ibr['Yff'], st_ibr['Yft'], st_ibr['Ytf'], st_ibr['Ytt']))

    with ProcessPoolExecutor(max_workers=6) as ex:
        ibr_res = list(ex.map(_worker_ibr_event, ibr_tasks))

    ev_ibr = dict(
        op=np.array([r['op'] for r in ibr_res], int),
        source_bus=np.array([r['source_bus'] for r in ibr_res], int),
        slot_id=np.array([r['slot_id'] for r in ibr_res], int),
        kind=np.array([r['kind'] for r in ibr_res]),
        g_val=np.array([r['g_val'] for r in ibr_res], float),
        b_val=np.array([r['b_val'] for r in ibr_res], float),
        dip=np.array([r['dip'] for r in ibr_res], float),
        min_v=np.array([r['min_v'] for r in ibr_res], float),
        V=np.stack([r['V'] for r in ibr_res]),
        theta=np.stack([r['theta'] for r in ibr_res]),
        Pg=np.stack([r['Pg'] for r in ibr_res]),
        Qg=np.stack([r['Qg'] for r in ibr_res]),
        I_from=np.stack([r['I_from'] for r in ibr_res]),
        I_to=np.stack([r['I_to'] for r in ibr_res]),
        t=st_ibr['t'],
    )
    ev_ibr_path = DATA_DIR / 'events_r8_ibr39.npz'
    np.savez(ev_ibr_path, **ev_ibr)

    m0 = ev_ibr['op'] == 0
    m1 = ev_ibr['op'] == 1
    log(f"  IBR30 op=0 (n={int(m0.sum())}): dip={ev_ibr['dip'][m0].min():.3f}..{ev_ibr['dip'][m0].max():.3f}, minV={ev_ibr['min_v'][m0].min():.3f}")
    log(f"  IBR30 op=1 (n={int(m1.sum())}): dip={ev_ibr['dip'][m1].min():.3f}..{ev_ibr['dip'][m1].max():.3f}, minV={ev_ibr['min_v'][m1].min():.3f}")

    lock_summary['grids']['IEEE_39_IBR30'] = dict(
        n_sources=len(srcs_ibr), n_events=len(ibr_res),
        sources=srcs_ibr,
        load_scales=st_ibr['load_scales'].tolist(),
        static_sha256=sha256_raw(st_ibr_path),
        events_sha256=sha256_raw(ev_ibr_path),
        op0_dip_range=[float(ev_ibr['dip'][m0].min()), float(ev_ibr['dip'][m0].max())],
        op1_dip_range=[float(ev_ibr['dip'][m1].min()), float(ev_ibr['dip'][m1].max())],
        op1_collapse_count=int(np.sum(ev_ibr['dip'][m1] >= 0.90)),
    )

    lock_p = DATA_DIR / 'r8_data_lock.json'
    lock_p.write_text(json.dumps(lock_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lock_sha = sha256_lf(lock_p)
    (DATA_DIR / 'r8_data_lock.sha256').write_text(f'{lock_sha}  r8_data_lock.json\n', encoding='utf-8')
    log(f'[LOCKED] R8 independent blind cohort frozen! SHA-256={lock_sha} | total={time.perf_counter()-t_all:.1f}s')


if __name__ == '__main__':
    main()
