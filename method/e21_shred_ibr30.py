"""Standalone SHRED vs 3D-STGW Benchmark on Real Closed-Loop ANDES IEEE 39-IBR30 Dev Set.

Tests BOTH:
  1. SHRED-R4 (zero-shot transfer from synchronous IEEE-39 R4 training)
  2. SHRED-IBR-CV (2-fold unseen-source holdout trained directly on real IBR30 full-grid truth!)
against 3D-STGW(Port), LSE-Graph, and BB on op=0 (fault) & op=1 (1.05 pu collapse).
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
E21 = Path(__file__).resolve().parent
sys.path.insert(0, str(E21))
import numpy as np

import e21_ibr30_benchmark as m
from e21_shred_baseline import GRU_SHRED, ESN_SHRED


def main():
    t0 = time.perf_counter()
    with np.load(m.R4_STATIC_39, allow_pickle=False) as z:
        st39 = {k: z[k] for k in z.files}
    with np.load(m.IBR_DEV_FILE, allow_pickle=False) as z:
        d_ibr = {k: z[k] for k in z.files}
    hybs = {op: {k: z[k] for k in z.files} for op in (0, 1)
            for z in [np.load(m.T4_DIR / f'hybrid_39_0_{op}.npz', allow_pickle=False)]}
    bus_ids = [int(b) for b in st39['bus_ids']]
    si = np.array([bus_ids.index(int(b)) for b in st39['pmu']], dtype=int)
    ui = np.setdiff1d(np.arange(39), si)
    graph = m.graph_operator(st39, si)
    k = len(si)
    ne = len(d_ibr['op'])

    truth = np.empty((ne, m.NT, 39))
    yv = np.empty((ne, m.NT, k))
    ya = np.empty((ne, m.NT, k))
    for i in range(ne):
        rng = np.random.default_rng([20261203, 39, i])
        z_n = rng.standard_normal((m.PRE + m.NT, 2 * k))
        z_n = z_n[m.PRE:] - z_n[:m.PRE].mean(0, keepdims=True)
        v = d_ibr['V'][i, :m.PRE + m.NT]
        a = np.unwrap(d_ibr['theta'][i, :m.PRE + m.NT], axis=0)
        truth[i] = v[m.PRE:] - v[:m.PRE].mean(0)
        ta = a[m.PRE:] - a[:m.PRE].mean(0)
        yv[i] = truth[i][:, si] + z_n[:, :k] * 0.01
        ya[i] = ta[:, si] + z_n[:, k:] * 0.003

    U_all = np.concatenate([yv / 0.01, ya / 0.003], axis=-1)

    # Load R4-trained SHRED models for IEEE-39 (zero-shot transfer)
    cache_path = E21 / 'results' / 'shred_r4_39_cache.npz'
    with np.load(cache_path, allow_pickle=False) as z:
        gru_r4 = GRU_SHRED(2 * k, 39, hidden=40, dec_dim=56)
        gru_r4.u_scale = z['u_scale_gru']
        gru_r4.y_scale = float(z['y_scale_gru'][0])
        for key in list(gru_r4.p.keys()):
            gru_r4.p[key] = z[f'gru_{key}']
        esn_r4 = ESN_SHRED(2 * k, 39, res_dim=240)
        esn_r4.W_in = z['esn_Win']; esn_r4.W_res = z['esn_Wres']
        esn_r4.b_res = z['esn_bres']; esn_r4.alpha = z['esn_alpha']
        esn_r4.W_out = z['esn_Wout']; esn_r4.u_scale = z['esn_uscale']

    preds = dict(
        SHRED_GRU_R4=gru_r4.predict(U_all),
        SHRED_ESN_R4=esn_r4.predict(U_all),
        SHRED_GRU_IBRCV=np.zeros((ne, m.NT, 39)),
        SHRED_ESN_IBRCV=np.zeros((ne, m.NT, 39)),
        BB=np.zeros((ne, m.NT, 39)),
        LSE=np.zeros((ne, m.NT, 39)),
        STGW_Port=np.zeros((ne, m.NT, 39)),
    )

    # 2-fold UNSEEN-SOURCE CV directly on IBR30 (giving SHRED real IBR full-grid truth!)
    uniq_src = sorted(set(d_ibr['source_bus'].tolist()))
    fmap = {s: idx % 2 for idx, s in enumerate(uniq_src)}
    fid = np.array([fmap[int(s)] for s in d_ibr['source_bus']])

    # Augment each training event with 4 independent noisy copies (matching R4 noise structure)
    for f in (0, 1):
        tr = fid != f
        te = fid == f
        tr_idx = np.flatnonzero(tr)
        # Hold out 1 training source for early stopping
        tr_srcs = sorted(set(d_ibr['source_bus'][tr_idx].tolist()))
        va_src = tr_srcs[0]
        m_tr = np.array([tr[i] and int(d_ibr['source_bus'][i]) != va_src for i in range(ne)])
        m_va = np.array([tr[i] and int(d_ibr['source_bus'][i]) == va_src for i in range(ne)])

        def make_aug(mask, reps=6):
            Us, Ys = [], []
            for idx in np.flatnonzero(mask):
                for r in range(reps):
                    rng = np.random.default_rng([20261209, f, int(idx), r])
                    zn = rng.standard_normal((m.PRE + m.NT, 2 * k))
                    zn = zn[m.PRE:] - zn[:m.PRE].mean(0, keepdims=True)
                    v = d_ibr['V'][idx, :m.PRE + m.NT]
                    a = np.unwrap(d_ibr['theta'][idx, :m.PRE + m.NT], axis=0)
                    tr_v = v[m.PRE:] - v[:m.PRE].mean(0)
                    tr_a = a[m.PRE:] - a[:m.PRE].mean(0)
                    yv_r = tr_v[:, si] + zn[:, :k] * 0.01
                    ya_r = tr_a[:, si] + zn[:, k:] * 0.003
                    Us.append(np.concatenate([yv_r / 0.01, ya_r / 0.003], axis=-1))
                    Ys.append(tr_v)
            return np.stack(Us, axis=0), np.stack(Ys, axis=0)

        U_tr, Y_tr = make_aug(m_tr, reps=6)
        U_va, Y_va = make_aug(m_va, reps=4)
        gd = GRU_SHRED(2 * k, 39, hidden=40, dec_dim=56, seed=20261220 + f)
        gd.fit(U_tr, Y_tr, U_va, Y_va, epochs=140, lr=6e-3, weight_decay=3e-4, batch_size=32, seed=20261220 + f)
        ed = ESN_SHRED(2 * k, 39, res_dim=240, seed=20261220 + f)
        ed.fit(U_tr, Y_tr, U_va, Y_va)
        preds['SHRED_GRU_IBRCV'][te] = gd.predict(U_all[te])
        preds['SHRED_ESN_IBRCV'][te] = ed.predict(U_all[te])

    # Compute BB, LSE, 3D-STGW(Port)
    bcache = {}
    for i in range(ne):
        op = int(d_ibr['op'][i]); src = int(d_ibr['source_bus'][i]); sidx = bus_ids.index(src)
        if (op, sidx) not in bcache:
            bcache[(op, sidx)] = m.build_sync_bb_basis(hybs[op], st39, op, sidx)
        bb_full, edf = m.linear_bb_predict(bcache[(op, sidx)], si, yv[i], ya[i])
        preds['BB'][i] = bb_full[:, :39]
        preds['LSE'][i] = yv[i] @ graph.T
        sp = m.StandalonePortSpace(st39, op, src)
        preds['STGW_Port'][i] = m.Wave3DPortSTGW(
            sp, st39, si, lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=edf,
        ).predict(bb_full[None], yv[i:i+1], ya[i:i+1], gate=True)[0][0]

    summary = {}
    for lbl, msk in [('op0_stable_fault_12ev', d_ibr['op'] == 0),
                     ('op1_voltage_collapse_12ev', d_ibr['op'] == 1),
                     ('ALL_24ev', np.ones(ne, dtype=bool))]:
        r = {kname: float(np.sqrt(np.mean((arr[msk][:, :, ui] - truth[msk][:, :, ui]) ** 2)))
             for kname, arr in preds.items()}
        st = r['STGW_Port']
        r['STGW_vs_LSE_pct'] = 100.0 * (st / r['LSE'] - 1.0)
        r['STGW_vs_SHRED_GRU_R4_pct'] = 100.0 * (st / r['SHRED_GRU_R4'] - 1.0)
        r['STGW_vs_SHRED_GRU_IBRCV_pct'] = 100.0 * (st / r['SHRED_GRU_IBRCV'] - 1.0)
        r['STGW_vs_SHRED_ESN_IBRCV_pct'] = 100.0 * (st / r['SHRED_ESN_IBRCV'] - 1.0)
        summary[lbl] = r
        print(f"IBR30 [{lbl:25s}]: BB={r['BB']:.5f} LSE={r['LSE']:.5f} "
              f"GRU(R4)={r['SHRED_GRU_R4']:.5f} GRU(IBRCV)={r['SHRED_GRU_IBRCV']:.5f} "
              f"ESN(IBRCV)={r['SHRED_ESN_IBRCV']:.5f} | "
              f"3D-STGW={st:.5f} ({r['STGW_vs_LSE_pct']:+.1f}%/LSE, "
              f"{r['STGW_vs_SHRED_GRU_IBRCV_pct']:+.1f}%/GRU-IBRCV, "
              f"{r['STGW_vs_SHRED_ESN_IBRCV_pct']:+.1f}%/ESN-IBRCV)", flush=True)

    (E21 / 'results' / 'exp_shred_ibr30_benchmark.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f'IBR30 SHRED benchmark finished in {time.perf_counter() - t0:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
