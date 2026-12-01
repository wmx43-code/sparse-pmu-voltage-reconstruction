"""R8 v3 Pre-Registration One-Shot Evaluator (Frozen BEFORE R8 data generation).

Computes exact source-cluster log-RMSE paired sign-flip tests (one-sided alpha=0.05)
with per-grid Holm-Bonferroni correction across the pre-registered confirmation family:
  - H1a: Fault tier (dip >= 0.15 pu) primary arm 3D-STGW(Port) < BB
  - H1b: Fault tier (dip >= 0.15 pu) primary arm 3D-STGW(Port) < LSE-Graph
  - H2 : Mild tier (dip < 0.02 pu) non-inferiority 3D-STGW(Port) <= 1.01 * BB

Strictly zero tuning, zero post-hoc arm switching, zero event deletion.
"""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path
import numpy as np


def exact_sign_flip_p(diffs: np.ndarray, margin: float = 0.0) -> dict:
    """One-sided paired sign-flip test for H0: E[d] >= margin vs H1: E[d] < margin.

    Exact enumeration for n <= 16; deterministic Monte Carlo (200,000 draws) for n > 16.
    """
    x = np.asarray(diffs, dtype=float) - float(margin)
    n = len(x)
    obs = float(np.mean(x))
    if n == 0:
        return dict(n=0, mean_diff=float('nan'), geom_ratio_pct=float('nan'), p_one_sided=1.0, method='empty')
    if n <= 16:
        tot = 1 << n
        le = 0
        for bits in itertools.product((-1.0, 1.0), repeat=n):
            val = float(np.dot(bits, x)) / n
            if val <= obs + 1e-15:
                le += 1
        p = le / tot
        method = f'exact_2^{n}'
    else:
        rng = np.random.default_rng(20261215)
        n_mc = 200000
        signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
        vals = (signs @ x) / n
        p = float((1 + np.sum(vals <= obs + 1e-15)) / (n_mc + 1))
        method = f'mc_{n_mc}'
    return dict(
        n=int(n),
        mean_diff=obs + float(margin),
        geom_ratio_pct=float(100.0 * (math.exp(obs + float(margin)) - 1.0)),
        sd_source=float(np.std(diffs, ddof=1)) if n > 1 else 0.0,
        p_one_sided=float(p),
        method=method,
    )


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def evaluate_confirmation_family(event_records: list[dict], alpha: float = 0.05) -> dict:
    """Evaluate R8 v3 pre-registered confirmation family from per-event RMSE records.

    Each record must contain:
      grid (int), source_bus (int), band ('Mild'|'Moderate'|'Transition'|'Fault'),
      rmse_bb (float), rmse_lse (float), rmse_primary (float), collapse (bool).
    """
    grids = sorted(set(int(r['grid']) for r in event_records))
    report = {}
    for g in grids:
        g_recs = [r for r in event_records if int(r['grid']) == g]
        # Aggregate log-RMSE diffs per source cluster within each tier (source-equal weight)
        def cluster_diffs(band_name: str, num_key: str, den_key: str) -> np.ndarray:
            by_src = {}
            for r in g_recs:
                if r['band'] != band_name:
                    continue
                d = math.log(max(float(r[num_key]), 1e-12)) - math.log(max(float(r[den_key]), 1e-12))
                by_src.setdefault(int(r['source_bus']), []).append(d)
            return np.array([float(np.mean(v)) for _, v in sorted(by_src.items())], dtype=float)

        d_h1a = cluster_diffs('Fault', 'rmse_primary', 'rmse_bb')
        d_h1b = cluster_diffs('Fault', 'rmse_primary', 'rmse_lse')
        d_h2 = cluster_diffs('Mild', 'rmse_primary', 'rmse_bb')
        has_shred = any('rmse_shred' in r for r in g_recs)

        t_h1a = exact_sign_flip_p(d_h1a, margin=0.0)
        t_h1b = exact_sign_flip_p(d_h1b, margin=0.0)
        t_h2 = exact_sign_flip_p(d_h2, margin=math.log(1.01))

        if has_shred:
            d_h1c = cluster_diffs('Fault', 'rmse_primary', 'rmse_shred')
            t_h1c = exact_sign_flip_p(d_h1c, margin=0.0)
            tests = [t_h1a, t_h1b, t_h1c, t_h2]
        else:
            t_h1c = None
            tests = [t_h1a, t_h1b, t_h2]

        adj = holm_adjust([t['p_one_sided'] for t in tests])
        for rec, p_h in zip(tests, adj):
            rec['p_holm'] = float(p_h)
            rec['pass'] = bool(p_h <= alpha)

        grid_rep = dict(
            H1a_fault_lt_BB=t_h1a,
            H1b_fault_lt_LSE=t_h1b,
            H2_mild_noninf_1pct=t_h2,
        )
        if t_h1c is not None:
            grid_rep['H1c_fault_lt_SHRED'] = t_h1c
        grid_rep['all_confirmed'] = bool(all(t['pass'] for t in tests))
        report[f'IEEE_{g}'] = grid_rep
    return report
