"""Explicitly Labeled Post-Hoc Diagnostic Audit for R8 v3.1 Blind Execution.
Does NOT modify any frozen code, frozen locks, or R8 blind datasets/verdicts.

Audits:
  1. All 36 R8 IBR30 events: op, source, kind, g_val, b_val, scale_used, dip, min_v,
     end_v (last 10 frames min/mean to verify recovery vs sustained collapse!), and band distribution of H3a (31 events).
  2. Exact post-hoc recomputation of the collapse-anchor trigger condition
     (min(V0[si] + yv) < 0.50 OR base outside [0.20, 1.80]) on all 36 R8 IBR30 events
     (resolving the missing 'collapse_mode' log key in frozen e21_wave3d.py without editing it).
  3. Exact source-bus overlap between R8 IEEE 39 (24 sources) and dev cohorts (R4, D_mis, D_deep).
  4. Exact SHA-256 of step3_eval_r8_oneshot.py and source-cluster 95% bootstrap CIs for Fig. 9 Forest Plot.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

R8_RUN_DIR = Path(__file__).resolve().parent
E21_ROOT = R8_RUN_DIR.parent
REVIEW_ROOT = E21_ROOT.parent
EXP_ROOT = REVIEW_ROOT / 'legacy/core'
DATA_DIR = R8_RUN_DIR / 'data'

sys.path.insert(0, str(R8_RUN_DIR))
import numpy as np
import step3_eval_r8_oneshot as s3

PRE, NT = 48, 128


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def main():
    # 1. Inspect all 36 R8 IBR30 events (recovery vs collapse + backoff scale + H3a bands)
    with np.load(DATA_DIR / 'static_r8_ibr39.npz', allow_pickle=False) as z:
        st_ibr = {k: z[k] for k in z.files}
    with np.load(DATA_DIR / 'events_r8_ibr39.npz', allow_pickle=False) as z:
        ev_ibr = {k: z[k] for k in z.files}

    bus_ids = [int(b) for b in st_ibr['bus_ids']]
    si39 = np.array([bus_ids.index(int(b)) for b in st_ibr['pmu']], dtype=int)
    get_hyb_39 = s3.build_frozen_r4_bb_hybrids(39, st_ibr)
    uniq_ibr = sorted(set(int(s) for s in ev_ibr['source_bus']))
    ibr_src_idx = {s: i for i, s in enumerate(uniq_ibr)}

    # Nominal initial b0 used in step2b_finish_ibr30_and_lock.py
    nom_b = {0: -0.78, 1: -0.42, 2: -0.90}

    basis_cache = {}
    ibr_audit = []
    h3a_bands = {'Mild': 0, 'Moderate': 0, 'Transition': 0, 'Fault': 0}
    h3a_by_op = {0: 0, 1: 0}
    scale_counts = {}

    for i in range(len(ev_ibr['op'])):
        op = int(ev_ibr['op'][i])
        src = int(ev_ibr['source_bus'][i])
        slot = int(ev_ibr['slot_id'][i])
        kind = str(ev_ibr['kind'][i])
        gv = float(ev_ibr['g_val'][i])
        bv = float(ev_ibr['b_val'][i])
        sc = round(bv / nom_b[slot], 2)
        scale_counts[(op, slot, sc)] = scale_counts.get((op, slot, sc), 0) + 1

        v_tr = ev_ibr['V'][i, :PRE + NT]
        a_tr = np.unwrap(ev_ibr['theta'][i, :PRE + NT], axis=0)
        v0 = v_tr[:PRE].mean(0)
        truth_v = v_tr[PRE:] - v0
        truth_a = a_tr[PRE:] - a_tr[:PRE].mean(0)
        dip = float(np.maximum(-truth_v, 0.0).max())
        min_v = float(v_tr[PRE:].min())
        end_min_v = float(v_tr[PRE + NT - 10:].min())
        end_mean_v = float(v_tr[PRE + NT - 10:].mean())
        recovered = bool(end_min_v > 0.70)

        # Recompute exact collapse-anchor trigger condition on the exact 4 frozen noise replicas
        src_idx = bus_ids.index(src)
        key = (op, src)
        if key not in basis_cache:
            hyb = get_hyb_39(op, src_idx)
            basis_cache[key] = s3.build_bb_basis_from_hyb(hyb, st_ibr, op, src_idx)
        X = basis_cache[key]
        zv, za = s3.make_r8_noise(390, ibr_src_idx[src], slot, len(si39))
        yv = truth_v[None, :, si39] + zv
        ya = truth_a[None, :, si39] + za
        bb_full, _ = s3.linear_bb_predict_batch(X, si39, yv, ya)

        v0_op = st_ibr['V0'][op]
        pmu_trig = 0
        base_trig = 0
        any_trig = 0
        min_pmu_v_obs = []
        max_base_v_obs = []
        min_base_v_obs = []
        for rep in range(4):
            v_pmu_min = float(np.min(v0_op[si39][None, :] + yv[rep]))
            base_v = v0_op[None, :] + bb_full[rep, :, :39]
            b_min = float(np.min(base_v))
            b_max = float(np.max(base_v))
            min_pmu_v_obs.append(v_pmu_min)
            min_base_v_obs.append(b_min)
            max_base_v_obs.append(b_max)
            t_pmu = v_pmu_min < 0.50
            t_base = (b_min < 0.20) or (b_max > 1.80)
            pmu_trig += int(t_pmu)
            base_trig += int(t_base)
            any_trig += int(t_pmu or t_base)

        if dip < 0.90:
            h3a_bands[s3.band_of(dip)] += 1
            h3a_by_op[op] += 1

        ibr_audit.append(dict(
            idx=i, op=op, source_bus=src, slot_id=slot, kind=kind,
            g_val=gv, b_val=bv, scale_factor=sc, dip=dip, min_v=min_v,
            end_min_v=end_min_v, end_mean_v=end_mean_v, recovered=recovered,
            deep_dip_ge_090=bool(dip >= 0.90),
            pmu_trig_frac=pmu_trig / 4.0, base_trig_frac=base_trig / 4.0,
            any_collapse_anchor_trig_frac=any_trig / 4.0,
            min_pmu_v=float(min(min_pmu_v_obs)),
            min_base_v=float(min(min_base_v_obs)),
            max_base_v=float(max(max_base_v_obs)),
        ))

    deep5 = [r for r in ibr_audit if r['deep_dip_ge_090']]
    non31 = [r for r in ibr_audit if not r['deep_dip_ge_090']]
    print('=== IBR30 DEEP DIP (>=0.90, n=%d) ===' % len(deep5))
    for r in deep5:
        print('  src=%2d op=%d slot=%d sc=%.2f dip=%.3f minV=%.3f endMinV=%.3f recov=%s | trig(any/pmu/base)=%.2f/%.2f/%.2f | baseV=[%.2f,%.2f] pmuMinV=%.2f' % (
            r['source_bus'], r['op'], r['slot_id'], r['scale_factor'], r['dip'], r['min_v'],
            r['end_min_v'], r['recovered'], r['any_collapse_anchor_trig_frac'], r['pmu_trig_frac'],
            r['base_trig_frac'], r['min_base_v'], r['max_base_v'], r['min_pmu_v']))
    print('=== IBR30 H3a (dip<0.90, n=%d) ===' % len(non31))
    print('  H3a bands:', h3a_bands, 'by_op:', h3a_by_op)
    print('  H3a anchor trig rate:', sum(r['any_collapse_anchor_trig_frac'] for r in non31) / len(non31))
    print('  Scale factor counts (op, slot, sc):', {str(k): v for k, v in sorted(scale_counts.items())})

    # 2. Check IEEE 39 R8 source overlap with dev sets (R4, D_mis, D_deep)
    with np.load(DATA_DIR / 'events_r8_39.npz', allow_pickle=False) as z:
        r8_39_srcs = sorted(set(int(x) for x in z['source_bus']))
    dev_sets = {}
    for cname, p in [
        ('R4', EXP_ROOT / 'E14_dev' / 'R4_dev' / 'events_39.npz'),
        ('D_mis', EXP_ROOT / 'E15' / 'D_mis_dev' / 'events_39.npz'),
        ('D_deep', EXP_ROOT / 'E20' / 'D_deep_dev' / 'events_39.npz'),
    ]:
        with np.load(p, allow_pickle=False) as z:
            dev_sets[cname] = sorted(set(int(x) for x in z['source_bus']))
    union_dev_39 = sorted(set(dev_sets['R4']) | set(dev_sets['D_mis']) | set(dev_sets['D_deep']))
    overlap_all = sorted(set(r8_39_srcs) & set(union_dev_39))
    overlap_deep = sorted(set(r8_39_srcs) & set(dev_sets['D_deep']))
    print('=== IEEE 39 R8 SOURCE OVERLAP ===')
    print('  R8_39 (n=%d):' % len(r8_39_srcs), r8_39_srcs)
    print('  Overlap with R4|D_mis|D_deep (n=%d/%d):' % (len(overlap_all), len(r8_39_srcs)), overlap_all)
    print('  Overlap with D_deep specifically (n=%d/%d):' % (len(overlap_deep), len(r8_39_srcs)), overlap_deep)

    # Also check IEEE 39 H1c_DeepCV separately on SEEN-in-D_deep vs UNSEEN-in-D_deep R8 sources!
    pred_lock = json.loads((R8_RUN_DIR / 'r8_pred_lock.json').read_text(encoding='utf-8'))
    recs39_f = [r for r in pred_lock['records']['IEEE_39'] if r['band'] == 'Fault']
    for label, cond in [('in_dev_union', lambda s: s in union_dev_39), ('unseen_in_dev_union', lambda s: s not in union_dev_39),
                        ('in_D_deep', lambda s: s in dev_sets['D_deep']), ('unseen_in_D_deep', lambda s: s not in dev_sets['D_deep'])]:
        sub = [r for r in recs39_f if cond(int(r['source_bus']))]
        by_s = {}
        for r in sub:
            by_s.setdefault(int(r['source_bus']), []).append(math.log(r['rmse_primary']) - math.log(r['rmse_gru_deep']))
        vals = [float(np.mean(v)) for v in by_s.values()]
        g_pct = 100.0 * (math.exp(float(np.mean(vals))) - 1.0) if vals else float('nan')
        print('  39 Fault subgroup %-20s (n_src=%2d): STGW vs GRU_Deep geom=%+.1f%%' % (label, len(vals), g_pct))

    # 3. Compute 95% source-cluster bootstrap CIs for all R8 hypotheses (for Fig 9 Forest Plot)
    rng = np.random.default_rng(20261221)
    def boot_ci(diffs):
        diffs = np.asarray(diffs, float)
        n = len(diffs)
        pt = 100.0 * (math.exp(float(np.mean(diffs))) - 1.0)
        idx = rng.integers(0, n, size=(10000, n))
        means = diffs[idx].mean(axis=1)
        lo = 100.0 * (math.exp(float(np.percentile(means, 2.5))) - 1.0)
        hi = 100.0 * (math.exp(float(np.percentile(means, 97.5))) - 1.0)
        return dict(n=int(n), geom_pct=pt, ci95_lo=lo, ci95_hi=hi)

    def cluster_vec(recs, filt, num_k, den_k):
        by_s = {}
        for r in recs:
            if not filt(r):
                continue
            by_s.setdefault(int(r['source_bus']), []).append(
                math.log(max(float(r[num_k]), 1e-12)) - math.log(max(float(r[den_k]), 1e-12))
            )
        return [float(np.mean(v)) for _, v in sorted(by_s.items())]

    verdict = json.loads((R8_RUN_DIR / 'r8_v31_final_verdict.json').read_text(encoding='utf-8'))
    forest = []
    for gname, gnum, m_fam in [('IEEE_14', 14, 3), ('IEEE_39', 39, 4), ('IEEE_118', 118, 4)]:
        recs = pred_lock['records'][gname]
        vrep = verdict['sync_confirmation_family'][gname]
        for hid, label, filt, nk, dk, vkey, role in [
            ('H1a', f'IEEE {gnum} H1a: Fault vs BB', lambda r: r['band'] == 'Fault', 'rmse_primary', 'rmse_bb', 'H1a_fault_lt_BB', 'primary'),
            ('H1b', f'IEEE {gnum} H1b: Fault vs LSE', lambda r: r['band'] == 'Fault', 'rmse_primary', 'rmse_lse', 'H1b_fault_lt_LSE', 'primary'),
            ('H1c', f'IEEE {gnum} H1c: Fault vs GRU-Deep', lambda r: r['band'] == 'Fault', 'rmse_primary', 'rmse_gru_deep', 'H1c_fault_lt_SHRED', 'primary' if gnum in (39, 118) else 'secondary'),
            ('H2',  f'IEEE {gnum} H2: Mild vs BB (<=+1%)', lambda r: r['band'] == 'Mild', 'rmse_primary', 'rmse_bb', 'H2_mild_noninf_1pct', 'primary'),
        ]:
            ci = boot_ci(cluster_vec(recs, filt, nk, dk))
            if vkey in vrep:
                ph = vrep[vkey]['p_holm']
                passed = vrep[vkey]['pass']
            else:
                ph = verdict['ieee14_secondary_shred']['H1c_DeepCV_secondary']['p_one_sided']
                passed = None
            forest.append(dict(id=f'{gname}_{hid}', label=label, role=role, p_val=ph, passed=passed, **ci))

    # IBR30 exploratory H3a & H3b
    ibr_recs = pred_lock['records']['IEEE_39_IBR30']
    iv = verdict['ibr30_independent_family']
    for sub_id, sub_lbl, filt, vkey in [
        ('H3a', 'IBR30 H3a (dip<0.90, n=31)', lambda r: not r['collapse'], 'H3a_stable_fault'),
        ('H3b', 'IBR30 H3b (deep dip>=0.90, n=5)', lambda r: r['collapse'], 'H3b_voltage_collapse'),
    ]:
        for cmp_k, dk, vck in [('BB', 'rmse_bb', 'vs_BB'), ('LSE', 'rmse_lse', 'vs_LSE'), ('GRU-IBR', 'rmse_gru_ibr', 'vs_GRU_IBR')]:
            ci = boot_ci(cluster_vec(ibr_recs, filt, 'rmse_primary', dk))
            forest.append(dict(
                id=f'IBR30_{sub_id}_{cmp_k}',
                label=f'{sub_lbl} vs {cmp_k}',
                role='exploratory',
                p_val=iv[vkey][vck]['p_holm_3'],
                passed=iv[vkey][vck]['pass'],
                **ci,
            ))

    step3_sha = sha256_lf(R8_RUN_DIR / 'step3_eval_r8_oneshot.py')
    print('STEP3_SCRIPT_SHA256_LF:', step3_sha)

    # 5. Frame-by-frame Bus 37 (GFM REGCV1) forensic audit on BOTH R8 H3b (5 events) and Dev op=1 (12 events)
    def audit_gfm_b37(npz_path, filter_fn):
        dd = np.load(npz_path, allow_pickle=True)
        V_all, Pg_all, Qg_all, t_arr = dd['V'], dd['Pg'], dd['Qg'], dd['t']
        ops, srcs = dd['op'], dd['source_bus']
        rows = []
        for idx in range(V_all.shape[0]):
            V = V_all[idx]  # (176, 39)
            max_dip = float((V[0] - V).max())
            if not filter_fn(idx, int(ops[idx]), max_dip):
                continue
            b37_hits = np.where(V[:, 36] <= 0.01)[0]
            b25_hits = np.where(V[:, 24] <= 0.01)[0]
            f37 = int(b37_hits[0]) if len(b37_hits) else -1
            f25 = int(b25_hits[0]) if len(b25_hits) else -1
            end10 = V[-10:].mean(axis=0)
            n_end10_lt07 = int((end10 < 0.70).sum())
            n_last_lt07 = int((V[-1] < 0.70).sum())
            rows.append(dict(
                ev_idx=int(idx),
                op=int(ops[idx]),
                source_bus=int(srcs[idx]),
                max_dip=round(max_dip, 4),
                b37_zero_frame=f37,
                b37_zero_t=round(float(t_arr[f37]), 2) if f37 >= 0 else None,
                b37_delay_after_f48_s=round(float(t_arr[f37] - t_arr[48]), 2) if f37 >= 0 else None,
                b37_pre_max_v=round(float(V[:f37, 36].max()), 4) if f37 > 0 else None,
                b37_pre_max_qg=round(float(Qg_all[idx, :f37, 7].max()), 4) if f37 > 0 else None,
                b37_val_at_f0=float(V[f37, 36]) if f37 >= 0 else None,
                b25_zero_frame=f25,
                b25_end_v=round(float(V[-1, 24]), 4),
                end10_buses_lt07=n_end10_lt07,
                last_frame_buses_lt07=n_last_lt07,
                end10_mean_v=round(float(end10.mean()), 4),
                regime='wide_area_collapse_with_b25_zero' if f25 >= 0 else 'local_gfm_b37_zeroing',
            ))
        return rows

    dev_ibr_p = (EXP_ROOT / 'E18' / 'R6' / 'events_ibr39_dev.npz')
    gfm_forensics = dict(
        r8_h3b_5events=audit_gfm_b37(DATA_DIR / 'events_r8_ibr39.npz', lambda i, op, md: md >= 0.90),
        dev_op1_12events=audit_gfm_b37(dev_ibr_p, lambda i, op, md: op == 1),
        mechanism_note=(
            'All 12/12 Dev op=1 events and all 5/5 R8 H3b (op=0) events exhibit post-fault delayed '
            'reactive/overvoltage runaway at GFM Bus 37 (REGCV1) 1.34-2.52 s after fault onset '
            '(well after clearing), followed by single-step clamping of V37 to ~0 (1e-17..1e-11 pu, '
            'Pg37=Qg37=0). In 5/12 Dev and 2/5 R8 (src=2,25), adjacent Bus 25 also drops to ~0 '
            'causing wide-area collapse (24-31 buses <0.70 pu); in 7/12 Dev and 3/5 R8 (src=26,28,29), '
            'only Bus 37 zeroes while the rest of the grid stays near 0.83-1.04 pu. Whether exact '
            'zeroing is a physical GFM trip or ANDES DAE Newton-Raphson trivial V=0 root lock is unconfirmed.'
        ),
    )

    out = dict(
        note='Explicitly post-hoc diagnostic audit; zero modification to frozen code or R8 locks.',
        step3_eval_r8_oneshot_sha256_lf=step3_sha,
        ibr30_scale_counts={str(k): v for k, v in sorted(scale_counts.items())},
        ibr30_h3a_bands=h3a_bands,
        ibr30_h3a_by_op={str(k): v for k, v in h3a_by_op.items()},
        ibr30_deep5_audit=deep5,
        ibr30_non31_anchor_trig_rate=float(sum(r['any_collapse_anchor_trig_frac'] for r in non31) / len(non31)),
        gfm_bus37_forensic_audit=gfm_forensics,
        ieee39_source_overlap=dict(
            r8_sources=r8_39_srcs,
            dev_union_count=len(overlap_all),
            dev_union_buses=overlap_all,
            d_deep_count=len(overlap_deep),
            d_deep_buses=overlap_deep,
        ),
        forest_plot_data=forest,
    )
    out_p = R8_RUN_DIR / 'posthoc_r8_audit.json'
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved', out_p)


if __name__ == '__main__':
    main()
