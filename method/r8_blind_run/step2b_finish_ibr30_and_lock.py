"""Finish Step 2: Generate R8 IEEE 39-IBR30 (12 unseen non-gen sources x 3 events = 36 events)
and lock ALL 4 grids (14, 39, 118, IBR30) into r8_data_lock.json + r8_data_lock.sha256.
Reuses the already-generated static_r8_{14,39,118}.npz and events_r8_{14,39,118}.npz without modification.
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
sys.path.insert(0, str(R8_RUN_DIR))
import numpy as np
import step2_generate_r8_data as s2

DATA_DIR = s2.DATA_DIR


def _worker_ibr_safe(task):
    (op, src_bus, slot_id, kind, lsc, pv_map, gv0, bv0,
     bus_ids, gen_bus, edge_from, edge_to, Yff, Yft, Ytf, Ytt) = task
    andes = s2._patch_andes()
    t0_grid = s2.ON8 - s2.PRE * s2.DT
    t_eval = t0_grid + np.arange(s2.T_TOTAL) * s2.DT

    # Allow gentle physical amplitude backoff ONLY if ANDES TDS fails to converge (t < tf)
    scales = [1.0, 0.85, 0.72, 0.60] if op == 0 else [1.0, 1.15, 0.85, 0.72]
    last_err = None
    for sc in scales:
        gv, bv = gv0 * sc, bv0 * sc
        try:
            s = andes.load(str(s2.IBR_XLSX), setup=False, no_output=True)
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
            t_off = s2.OFF8_MOD if kind == 'fault_pulse' else None
            s.add('Shunt', dict(idx='PERT_SH', bus=int(src_bus), u=0, g=float(gv), b=float(bv)))
            s.add('Toggle', dict(idx='PERT_ON', model='Shunt', dev='PERT_SH', t=float(s2.ON8)))
            if t_off is not None:
                s.add('Toggle', dict(idx='PERT_OFF', model='Shunt', dev='PERT_SH', t=float(t_off)))
            s.setup()
            s.PV.p0.v[:] = [pv_map[int(b)] for b in s.PV.bus.v]
            s.PQ.p0.v[:] = s.PQ.p0.v * float(lsc)
            s.PQ.q0.v[:] = s.PQ.q0.v * float(lsc)
            if not s.PFlow.run():
                continue
            s.TDS.config.tf = float(t_eval[-1] + 0.04)
            s.TDS.config.tstep = 0.01
            s.TDS.config.fixt = 1
            s.TDS.config.criteria = 0
            s.TDS.init()
            ok = s.TDS.run()
            if not ok or s.dae.t < t_eval[-1] - 1e-6:
                last_err = f'TDS t={s.dae.t:.3f} < {t_eval[-1]:.3f}'
                continue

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

            v0 = V[:s2.PRE].mean(axis=0, keepdims=True)
            dip = float(np.maximum(-(V[s2.PRE:s2.PRE + s2.NT] - v0), 0.0).max())
            min_v = float(V[s2.PRE:s2.PRE + s2.NT].min())
            return dict(
                op=int(op), source_bus=int(src_bus), slot_id=int(slot_id), kind=kind,
                g_val=float(gv), b_val=float(bv), dip=dip, min_v=min_v,
                V=V, theta=Th, Pg=Pg, Qg=Qg, I_from=I_from, I_to=I_to,
            )
        except Exception as exc:
            last_err = repr(exc)
    raise RuntimeError(f'IBR30 failed op={op} src={src_bus} kind={kind}: {last_err}')


def main():
    t0 = time.perf_counter()
    v31_sha, shred_sha = s2.verify_pre_data_locks()

    lock_summary = dict(
        schema='R8-v3.1-Independent-Blind-Data-Lock',
        r8_v31_freeze_sha_lf=v31_sha,
        shred_frozen_models_sha256=shred_sha,
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        frames=dict(pre=s2.PRE, nt=s2.NT, total=s2.T_TOTAL, dt=s2.DT),
        grids={},
    )

    # Audit already-generated sync grids (14, 39, 118)
    for n in (14, 39, 118):
        st_path = DATA_DIR / f'static_r8_{n}.npz'
        ev_path = DATA_DIR / f'events_r8_{n}.npz'
        assert st_path.exists() and ev_path.exists(), f'Missing sync R8 grid {n}'
        with np.load(st_path, allow_pickle=False) as z:
            lsc = z['load_scales'].tolist()
        with np.load(ev_path, allow_pickle=False) as z:
            srcs = sorted(set(int(x) for x in z['source_bus']))
            tids = z['tier_id']
            dips = z['dip']
            mvs = z['min_v']
            ne = len(tids)
        tier_stats = {}
        for tid, cfg in s2.TIER_CFGS.items():
            m = tids == tid
            tier_stats[cfg['name']] = dict(
                count=int(m.sum()),
                dip_min=float(dips[m].min()), dip_med=float(np.median(dips[m])), dip_max=float(dips[m].max()),
                min_v_min=float(mvs[m].min()),
            )
            s2.log(f"  [EXISTING] IEEE-{n:3d} {cfg['name']:10s} (n={int(m.sum()):2d}): "
                   f"dip={dips[m].min():.4f}..{np.median(dips[m]):.4f}..{dips[m].max():.4f} | minV={mvs[m].min():.3f}")
        lock_summary['grids'][f'IEEE_{n}'] = dict(
            n_sources=len(srcs), n_events=ne, sources=srcs, load_scales=lsc,
            static_sha256=s2.sha256_raw(st_path), events_sha256=s2.sha256_raw(ev_path),
            tiers=tier_stats,
        )

    # Generate IBR30 with clean op=0 (0.94x, +0.25*p_diff) stable & op=1 (1.06x, -1.50*p_diff) collapse pressure
    s2.log('=== Generating R8 Independent Blind Data: IEEE 39-IBR30 ===')
    st_ibr = s2.build_r8_static_ibr39()
    # Adjust op=0 to (+0.25, 0.94) and op=1 to (-1.50, 1.06) so op=0 is cleanly stable & op=1 hits collapse!
    andes = s2._patch_andes()
    sys.path.insert(0, str(s2.EXP_ROOT / 'E14'))
    from gls_risk import read_npz
    st4 = read_npz(s2.R4 / 'static_39.npz')
    p0_base = st4['pv_schedule_p'][0].copy()
    p_diff = st4['pv_schedule_p'][1] - st4['pv_schedule_p'][0]
    op_specs = [(+0.25, 0.94), (-1.50, 1.06)]
    pv_sched, load_scales, V0_l, th0_l, Pl_l, Ql_l = [], [], [], [], [], []
    for oi, (coeff, lsc) in enumerate(op_specs):
        p_new = np.maximum(p0_base + coeff * p_diff, 0.05)
        pv_map = {int(b): float(p) for b, p in zip(st4['pv_bus'], p_new)}
        s = andes.load(str(s2.IBR_XLSX), setup=False, no_output=True)
        s.setup()
        s.PV.p0.v[:] = [pv_map[int(b)] for b in s.PV.bus.v]
        s.PQ.p0.v[:] = s.PQ.p0.v * lsc
        s.PQ.q0.v[:] = s.PQ.q0.v * lsc
        assert s.PFlow.run(), f'IBR30 static PFlow failed op={oi}'
        pv_sched.append(p_new); load_scales.append(lsc)
        V0_l.append(np.asarray(s.Bus.v.v, float).copy())
        th0_l.append(np.asarray(s.Bus.a.v, float).copy())
        Pl_l.append(st4['Pload0'][0] * lsc); Ql_l.append(st4['Qload0'][0] * lsc)
    st_ibr['pv_schedule_p'] = np.array(pv_sched)
    st_ibr['load_scales'] = np.array(load_scales)
    st_ibr['V0'] = np.array(V0_l); st_ibr['theta0'] = np.array(th0_l)
    st_ibr['Pload0'] = np.array(Pl_l); st_ibr['Qload0'] = np.array(Ql_l)
    st_ibr_path = DATA_DIR / 'static_r8_ibr39.npz'
    np.savez(st_ibr_path, **st_ibr)

    used_ibr = set()
    for fn in ('events_ibr39_dev.npz', 'events_ibr39_r6_blind.npz'):
        with np.load(s2.R6 / fn, allow_pickle=False) as z:
            used_ibr |= set(int(x) for x in z['source_bus'])
    slack39 = int(st_ibr['reference_bus'])
    gen39 = set(int(b) for b in st_ibr['gen_bus'])
    cand_ibr = [int(b) for b in st_ibr['bus_ids'] if int(b) not in used_ibr and int(b) != slack39 and int(b) not in gen39]
    idx_ibr = np.rint(np.linspace(0, len(cand_ibr) - 1, 12)).astype(int)
    srcs_ibr = [cand_ibr[i] for i in idx_ibr]
    s2.log(f'  IBR30 12 unseen non-gen sources: {srcs_ibr}')

    pv_maps = [{int(b): float(p) for b, p in zip(st_ibr['pv_bus'], st_ibr['pv_schedule_p'][op])} for op in (0, 1)]
    ibr_tasks = []
    for sb in srcs_ibr:
        ibr_tasks.append((0, sb, 0, 'fault_pulse', float(st_ibr['load_scales'][0]), pv_maps[0], 0.30, -0.78,
                          st_ibr['bus_ids'], st_ibr['gen_bus'], st_ibr['edge_from'], st_ibr['edge_to'],
                          st_ibr['Yff'], st_ibr['Yft'], st_ibr['Ytf'], st_ibr['Ytt']))
        ibr_tasks.append((0, sb, 1, 'step', float(st_ibr['load_scales'][0]), pv_maps[0], 0.22, -0.42,
                          st_ibr['bus_ids'], st_ibr['gen_bus'], st_ibr['edge_from'], st_ibr['edge_to'],
                          st_ibr['Yff'], st_ibr['Yft'], st_ibr['Ytf'], st_ibr['Ytt']))
        ibr_tasks.append((1, sb, 2, 'fault_pulse', float(st_ibr['load_scales'][1]), pv_maps[1], 0.35, -0.90,
                          st_ibr['bus_ids'], st_ibr['gen_bus'], st_ibr['edge_from'], st_ibr['edge_to'],
                          st_ibr['Yff'], st_ibr['Yft'], st_ibr['Ytf'], st_ibr['Ytt']))

    with ProcessPoolExecutor(max_workers=6) as ex:
        ibr_res = list(ex.map(_worker_ibr_safe, ibr_tasks))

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
    s2.log(f"  IBR30 op=0 (n={int(m0.sum())}): dip={ev_ibr['dip'][m0].min():.3f}..{ev_ibr['dip'][m0].max():.3f}, minV={ev_ibr['min_v'][m0].min():.3f}")
    s2.log(f"  IBR30 op=1 (n={int(m1.sum())}): dip={ev_ibr['dip'][m1].min():.3f}..{ev_ibr['dip'][m1].max():.3f}, minV={ev_ibr['min_v'][m1].min():.3f}")

    lock_summary['grids']['IEEE_39_IBR30'] = dict(
        n_sources=len(srcs_ibr), n_events=len(ibr_res), sources=srcs_ibr,
        load_scales=st_ibr['load_scales'].tolist(),
        static_sha256=s2.sha256_raw(st_ibr_path), events_sha256=s2.sha256_raw(ev_ibr_path),
        op0_dip_range=[float(ev_ibr['dip'][m0].min()), float(ev_ibr['dip'][m0].max())],
        op1_dip_range=[float(ev_ibr['dip'][m1].min()), float(ev_ibr['dip'][m1].max())],
        op1_collapse_count=int(np.sum(ev_ibr['dip'][m1] >= 0.90)),
    )

    lock_p = DATA_DIR / 'r8_data_lock.json'
    lock_p.write_text(json.dumps(lock_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lock_sha = s2.sha256_lf(lock_p)
    (DATA_DIR / 'r8_data_lock.sha256').write_text(f'{lock_sha}  r8_data_lock.json\n', encoding='utf-8')
    s2.log(f'[LOCKED] All 4 R8 blind cohorts (408 events) frozen! SHA-256={lock_sha} | elapsed={time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()
