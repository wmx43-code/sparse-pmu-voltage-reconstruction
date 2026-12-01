"""Evaluate public DAE baselines (and DAE-as-target meter gain prediction) on frozen R4 data.

Read-only on R4: does not modify any R4 file, lock, prediction, or score.
Uses exact low-rank (68x68) algebraic identities for noise covariances and scoring
so all three grids (IEEE 14, 39, 118) finish cleanly in seconds with machine precision.
"""
from pathlib import Path
import sys, json, csv
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

_EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_EXP_ROOT / 'E14'))
from gls_risk import *

OUT = Path(__file__).resolve().parent / 'R4_dae_baseline_out'
R4 = _EXP_ROOT / 'E14_dev' / 'R4_dev'


def dae_estimator_context(c_water, Z, R, lam=0.0, need_adds=True):
    """Build a linear estimator context using the 68-dim public DAE dictionary Z.

    Exact GLS/MAP update under pre-event baseline-subtracted covariance
    T = I + (11^T / PRE) x I_nc.
    Because J0 = cov0 @ O^T T^{-1}, Jb = post @ O^T T^{-1}, Je = post @ H^T T_a^{-1},
    all noise covariances reduce identically to 68x68 products with N0 = O^T T^{-1} O
    and Na = H^T T_a^{-1} H.
    """
    ns = c_water['ns']
    nc = 2 * ns
    dim = Z.shape[-1]
    sd = np.repeat([old.SIGMA_V, old.SIGMA_A], ns)
    O = (Z[:, c_water['basecols']] / sd[None, :, None]).reshape(-1, dim)
    L = Z[:, c_water['hidden']].reshape(-1, dim)
    W = L.T @ L / len(L)
    iv = tinv(O, nc)  # T^{-1} O, shape (NT*nc, dim)
    N0 = O.T @ iv
    reg = np.zeros_like(R) if lam == 0.0 else R.copy()
    if lam != 0.0:
        reg[:-4, :-4] *= lam
    cov0 = cho_solve(cho_factor(N0 + reg), np.eye(dim))
    J0 = cov0 @ iv.T
    c_dae = dict(
        X=Z, basecols=c_water['basecols'], hidden=c_water['hidden'],
        specs=c_water['specs'], A=O, iv=iv, N0=N0, cov=cov0, J=J0, L=L, W=W,
        ns=ns, lam=float(lam), dim=dim,
    )
    if not need_adds:
        return c_dae, []
    adds = []
    for _, kind, q, cols in specs_for(c_water):
        na = len(cols)
        H = (Z[:, cols] / np.asarray(old.sigmas(kind, q))[None, :, None]).reshape(-1, dim)
        Hiv = tinv(H, na)  # T_a^{-1} H
        Na = H.T @ Hiv
        post = cho_solve(cho_factor(N0 + Na + reg), np.eye(dim))
        d_cov = post - cov0  # Jb - J0 = d_cov @ iv^T
        # Exact 68x68 noise covariances:
        # J0 T (Jb-J0)^T = cov0 @ N0 @ d_cov
        # (Jb-J0) T (Jb-J0)^T = d_cov @ N0 @ d_cov
        # Je T_a Je^T = post @ Na @ post
        bnoise = -float(np.sum(W * (cov0 @ N0 @ d_cov)))
        extra_var = float(np.sum(W * (post @ Na @ post)))
        hnoise = float(np.sum(W * (d_cov @ N0 @ d_cov))) + extra_var
        adds.append(dict(
            post=post, d_cov=d_cov, Hiv=Hiv, H=H, Na=Na,
            Bnoise=bnoise, Hnoise=hnoise, extra_var=extra_var,
            nominal_gain=float(np.sum(W * (cov0 - post))),
        ))
    return c_dae, adds


def prepare_dae_predictor(c_dae, p_gls, adds, st, op):
    """Precompute fast 68-dim linear + finite-angle Gaussian deconvolution operators.

    Key speedup: for DAE target estimator, J0 = cov0 @ iv^T and Jb - J0 = d_cov @ iv^T,
    while p_gls['J'] = cov_g @ iv^T (since N0 = O^T T^{-1} O and cov_g = N0^{-1}).
    Therefore EVERY operator on y factors through the 68-dim vector mu = y @ J_G^T
    (with noise covariance cov_g = N0^{-1})!
    Specifically:
      y @ iv = (O^T T^{-1} y) = N0 @ mu  (exact!),
      so J0 y = cov0 @ N0 @ mu,
      (Jb - J0) y = d_cov @ N0 @ mu,
      e_proxy = (M - W @ cov0 @ N0) @ mu.
    Wait: check if y @ iv == N0 @ (p_gls['J'] @ y)!
      p_gls['J'] = N0^{-1} O^T T^{-1} = N0^{-1} iv^T => N0 @ p_gls['J'] = iv^T. EXACT!
    So ALL noise contractions reduce to 68x68 algebra with cov_g = N0^{-1}!
    """
    n = len(st['bus_ids']); ng = len(st['gen_bus'])
    oi = int(np.flatnonzero(st['op_ids'] == op)[0])
    Z = p_gls['Z']; N0 = c_dae['N0']; cov_g = p_gls['cov']; W = c_dae['W']
    dim = c_dae['dim']
    # E_mu maps mu -> E_p y = (M - W @ cov0 @ N0) @ mu; since M = W (same Z_hidden!),
    # E_mu = W @ (I - cov0 @ N0)
    E_mu = W @ (np.eye(dim) - c_dae['cov'] @ N0)
    lin_D_mu = []
    lin_trace = np.empty((len(adds), 2))
    finite_channels = {}
    index = {int(b): i for i, b in enumerate(st['bus_ids'])}

    for j, (spec, a) in enumerate(zip(specs_for(c_dae), adds)):
        _, kind, q, cols = spec
        # Linear signal proxy: d_lin(mu) = (d_cov @ N0 + post @ Na) @ mu
        # Wait: H @ Z_cols_scaled is H itself! So Hiv^T @ H = Na!
        D_lin_mu = a['d_cov'] @ N0 + a['post'] @ a['Na']
        lin_D_mu.append(D_lin_mu)
        lin_trace[j, 0] = float(np.sum(E_mu * (D_lin_mu @ cov_g)))
        lin_trace[j, 1] = float(np.sum(W * (D_lin_mu @ cov_g @ D_lin_mu.T)))
        if kind != 'I':
            continue
        edge = cols[0] - (2 * n + ng)
        buses = [index[int(st['edge_from'][edge])], index[int(st['edge_to'][edge])]]
        V = Z[:, buses].reshape(2 * NT, -1)
        A = Z[:, np.array(buses) + n].reshape(2 * NT, -1)
        v0 = np.tile(st['V0'][oi, buses], NT)
        theta0 = np.tile(st['theta0'][oi, buses], NT)
        D_base_mu = a['d_cov'] @ N0  # (dim, dim)
        Je = a['post'] @ a['Hiv'].T  # (dim, 2*NT)
        Jcomplex = (Je.reshape(dim, NT, 2)[:, :, 0] - 1j * Je.reshape(dim, NT, 2)[:, :, 1]) / old.SIGMA_I
        Lam = (Jcomplex[:, :, None] * np.array([st['Yff'][edge], st['Yft'][edge]])).reshape(dim, 2 * NT)
        current0 = st['I_from0'][oi, edge]
        constant = np.real(Jcomplex.sum(1) * current0)
        VV = V @ cov_g @ V.T; AA = A @ cov_g @ A.T; VA = V @ cov_g @ A.T
        av = np.diag(AA); va = np.diag(VA); fac = np.exp(0.5 * av)
        same = (Lam.T @ W @ Lam) * np.exp(0.5 * av[:, None] + 0.5 * av[None, :] + AA)
        diffm = (Lam.T @ W @ Lam.conj()) * np.exp(0.5 * av[:, None] + 0.5 * av[None, :] - AA)
        EV = (E_mu @ cov_g) @ V.T; EA = (E_mu @ cov_g) @ A.T
        DV = (D_base_mu @ cov_g) @ V.T; DA = (D_base_mu @ cov_g) @ A.T
        WLam = W @ Lam
        finite_channels[j] = dict(
            V=V, A=A, v0=v0, theta0=theta0, D_base_mu=D_base_mu, Lam=Lam, WLam=WLam, constant=constant,
            fac=fac, va=va,
            lam_EA=np.sum(Lam * EA, 0), lam_EV=np.sum(Lam * EV, 0),
            wlam_DA=np.sum(WLam * DA, 0), wlam_DV=np.sum(WLam * DV, 0),
            traceB=float(np.sum(E_mu * (D_base_mu @ cov_g))),
            traceH=float(np.sum(W * (D_base_mu @ cov_g @ D_base_mu.T))),
            same=same, same_cross=same * VA.T, same_const=same * (-VA * VA.T - VV),
            diff=diffm, diff_left=diffm * VA, diff_right=diffm * VA.T, diff_const=diffm * (VA * VA.T - VV),
        )
    return dict(E_mu=E_mu, lin_D_mu=np.stack(lin_D_mu), lin_trace=lin_trace, channels=finite_channels)


def predict_dae_fast(c_dae, p_gls, measurement, adds, prep):
    mu = measurement @ p_gls['J'].T  # (B, dim)
    e = mu @ prep['E_mu'].T  # (B, dim)
    W = c_dae['W']
    # Vectorized linear prediction for all candidate meters:
    d_all = np.einsum('bd,mkd->bmk', mu, prep['lin_D_mu'])
    B = np.einsum('bd,bmd->bm', e, d_all) - prep['lin_trace'][None, :, 0] + np.array([a['Bnoise'] for a in adds])[None, :]
    H = np.einsum('bmd,de,bme->bm', d_all, W, d_all) - prep['lin_trace'][None, :, 1] + np.array([a['Hnoise'] for a in adds])[None, :]
    for j, t in prep['channels'].items():
        r = mu @ t['D_base_mu'].T - t['constant']
        v = mu @ t['V'].T + t['v0']
        theta = mu @ t['A'].T + t['theta0']
        phase = np.exp(1j * theta)
        u = v - 1j * t['va']
        xu = phase * u
        pf = phase * t['fac']
        upf = u * pf
        # Exact zero-3D-tensor contraction of Lam * ((e - i EA) u - EV) * pf
        cross_b = np.sum(e * (upf @ t['Lam'].T), 1) - 1j * (upf @ t['lam_EA']) - (pf @ t['lam_EV'])
        cross_h = np.sum(r * (upf @ t['WLam'].T), 1) - 1j * (upf @ t['wlam_DA']) - (pf @ t['wlam_DV'])
        Bj = np.sum(e * r, 1) - t['traceB'] + np.real(cross_b) + adds[j]['Bnoise']
        Hj = np.einsum('bi,ij,bj->b', r, W, r) - t['traceH'] + 2.0 * np.real(cross_h)
        hs = bilinear(xu, t['same'], xu) - 2j * bilinear(xu, t['same_cross'], phase) + bilinear(phase, t['same_const'], phase)
        hd = bilinear(xu, t['diff'], xu.conj()) + 1j * bilinear(phase, t['diff_left'], xu.conj()) - 1j * bilinear(xu, t['diff_right'], phase.conj()) + bilinear(phase, t['diff_const'], phase.conj())
        Hj += 0.5 * np.real(hs + hd) + adds[j]['Hnoise']
        B[:, j] = Bj; H[:, j] = Hj
    gain = 2 * B - H
    alpha = np.where(H > 0, np.divide(B, H, out=np.zeros_like(B), where=H > 0).clip(0, 1), (gain > 0).astype(float))
    return dict(gain=gain, B=B, H=H, alpha=alpha)


def score_dae_event_fast(c_dae, obs, raw, truth, adds):
    """Exact 68-dim scoring using W = L^T L / m and g_truth = L^T truth / m."""
    y = obs['yc'][None] + obs['z']
    W = c_dae['W']; L = c_dae['L']; m = len(L)
    t_norm2 = float(np.mean(truth ** 2))
    g_truth = (L.T @ truth) / m  # (dim,)
    # Base coefficients for noisy records and clean record:
    iv_y = y @ c_dae['iv']  # (NREPS, dim)
    iv_yc = obs['yc'] @ c_dae['iv']  # (dim,)
    c0 = iv_y @ c_dae['cov'].T  # (NREPS, dim)
    c0_c = c_dae['cov'] @ iv_yc  # (dim,)
    # base_mse = ||truth - L c0||^2 / m = t_norm2 - 2 g_truth^T c0 + c0^T W c0
    base_mse = t_norm2 - 2.0 * (c0 @ g_truth) + np.einsum('bi,ij,bj->b', c0, W, c0)
    # e^T L / m = g_truth - W c0
    e_proj = g_truth[None, :] - c0 @ W  # (NREPS, dim)
    e_proj_c = g_truth - W @ c0_c  # (dim,)

    bh = np.empty((len(y), len(adds), 2))
    exact = np.empty(len(adds))
    for j, (spec, a) in enumerate(zip(specs_for(c_dae), adds)):
        _, kind, q, cols = spec
        ya = (diff(raw[:, cols]) / old.sigmas(kind, q)).ravel()
        je_ya = a['post'] @ (a['Hiv'].T @ ya)  # (dim,)
        dc = iv_y @ a['d_cov'].T + je_ya[None, :]  # (NREPS, dim)
        bh[:, j, 0] = np.sum(e_proj * dc, 1)
        bh[:, j, 1] = np.einsum('bi,ij,bj->b', dc, W, dc) + a['extra_var']
        dc_c = a['d_cov'] @ iv_yc + je_ya
        exact[j] = float(2.0 * np.dot(e_proj_c, dc_c) - dc_c @ (W @ dc_c) + 2.0 * a['Bnoise'] - a['Hnoise'])
    return bh, base_mse, exact


def evaluate_grid(n):
    st = read_npz(R4 / f'static_{n}.npz')
    data = read_npz(R4 / f'events_{n}.npz')
    ds = {}
    last = None
    zero_mse = []
    water_mse = []
    dae_mses = {lam: [] for lam in (0.0, 1.0, 10.0)}
    dae_target = {lam: dict(pred=[], bh=[], base=[], exact=[]) for lam in (0.0, 10.0)}

    for i, source in enumerate(data['source_bus']):
        op = int(data['op'][i]); source = int(source); key = (op, source)
        if op not in ds:
            ds[op], _ = public_descriptor(st, op)
        if key != last:
            c_w, _ = context(st, op, source)
            Z, R, _ = response_design(c_w, st, op, source, ds[op], width=4, substeps=4)
            p_gls, _ = gls_posterior(c_w, Z)
            c_daes = {}; adds_daes = {}; preps_daes = {}
            for lam in (0.0, 1.0, 10.0):
                need = lam in dae_target
                cd, ad = dae_estimator_context(c_w, Z, R, lam=lam, need_adds=need)
                c_daes[lam] = cd; adds_daes[lam] = ad
                if need:
                    preps_daes[lam] = prepare_dae_predictor(cd, p_gls, ad, st, op)
            last = key

        raw = old.channel_array(data, i)
        obs = observe(c_w, raw[:, c_w['basecols']], [20261129, 11440, n, i])
        y = obs['yc'][None] + obs['z']
        truth = diff(data['V'][i][:, c_w['hidden']]).ravel()
        t_norm2 = float(np.mean(truth ** 2))
        zero_mse.append(np.full(len(y), t_norm2))
        water_mse.append(np.mean((truth[None, :] - obs['fields']) ** 2, 1))

        for lam in (0.0, 1.0, 10.0):
            cd = c_daes[lam]
            if lam in dae_target:
                pr = predict_dae_fast(cd, p_gls, y, adds_daes[lam], preps_daes[lam])
                bh, bmse, ex = score_dae_event_fast(cd, obs, raw, truth, adds_daes[lam])
                dae_mses[lam].append(bmse)
                dae_target[lam]['pred'].append(pr)
                dae_target[lam]['bh'].append(bh)
                dae_target[lam]['base'].append(bmse)
                dae_target[lam]['exact'].append(ex)
            else:
                g_truth = (cd['L'].T @ truth) / len(cd['L'])
                c0 = (y @ cd['iv']) @ cd['cov'].T
                bmse = t_norm2 - 2.0 * (c0 @ g_truth) + np.einsum('bi,ij,bj->b', c0, cd['W'], c0)
                dae_mses[lam].append(bmse)

    baseline_row = dict(
        grid=n,
        zero_rmse=float(np.sqrt(np.mean(zero_mse))),
        water_base_rmse=float(np.sqrt(np.mean(water_mse))),
        dae_gls_rmse=float(np.sqrt(np.mean(dae_mses[0.0]))),
        dae_ridge1_rmse=float(np.sqrt(np.mean(dae_mses[1.0]))),
        dae_ridge10_rmse=float(np.sqrt(np.mean(dae_mses[10.0]))),
    )

    cat = specs_for(c_w)
    sign = lambda z: np.where(z > TOL, 1, np.where(z < -TOL, -1, 0))
    target_rows = []
    for lam in (0.0, 10.0):
        pred_gain = np.stack([r['gain'] for r in dae_target[lam]['pred']])
        pred_alpha = np.stack([r['alpha'] for r in dae_target[lam]['pred']])
        bh = np.stack(dae_target[lam]['bh'])
        base = np.stack(dae_target[lam]['base'])
        exact = np.stack(dae_target[lam]['exact'])
        rawgain = 2 * bh[:, :, :, 0] - bh[:, :, :, 1]
        corrected = 2 * pred_alpha * bh[:, :, :, 0] - pred_alpha ** 2 * bh[:, :, :, 1]
        for kind, q in [('V', .05), ('I', .05), ('Q', .05), ('Q', .01)]:
            ids = [j for j, r in enumerate(cat) if r[1] == kind and r[2] == q]
            pp = pred_gain[:, :, ids].mean((0, 1))
            aa = exact[:, ids].mean(0)
            acc = float(np.mean(sign(pp) == sign(aa)))
            rho = float(spearmanr(pp, aa).statistic)
            risk = base[:, :, None] - corrected[:, :, ids]
            target_rows.append(dict(
                grid=n, target_estimator=f'DAE_lam{int(lam)}', kind=kind, q_sigma=q, meters=len(ids),
                actual_negative_meters=int(np.sum(aa < -TOL)),
                predicted_negative_meters=int(np.sum(pp < -TOL)),
                sign_accuracy=acc, spearman=rho, passes=bool(acc >= 0.8 and rho >= 0.5),
                event_mean_sign_accuracy=float(np.mean(sign(pred_gain[:, :, ids].mean(1)) == sign(exact[:, ids]))),
                record_realized_sign_accuracy=float(np.mean(sign(pred_gain[:, :, ids]) == sign(rawgain[:, :, ids]))),
                base_rmse=float(np.sqrt(base.mean())),
                full_rmse=float(np.sqrt((base[:, :, None] - rawgain[:, :, ids]).mean())),
                corrected_rmse=float(np.sqrt(risk.mean())),
                corrected_rmse_improvement=float(1 - np.sqrt(risk.mean() / base.mean())),
                harmful_correction_record_fraction=float(np.mean(corrected[:, :, ids] < -TOL)),
            ))
    print(f'Grid {n} done:', json.dumps(baseline_row), flush=True)
    return baseline_row, target_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    baselines = []
    targets = []
    for n in (14, 39, 118):
        b, t = evaluate_grid(n)
        baselines.append(b)
        targets.extend(t)
    write_csv(OUT / 'r4_dae_baselines.csv', baselines)
    write_csv(OUT / 'r4_dae_as_target_metrics.csv', targets)
    write_json(OUT / 'r4_dae_summary.json', dict(baselines=baselines, dae_as_target=targets))
    print('\n=== BASELINE RMSE COMPARISON (x1e-3 pu) ===')
    for b in baselines:
        print(f"IEEE {b['grid']:3d}: zero={b['zero_rmse']*1e3:.3f} | water={b['water_base_rmse']*1e3:.3f} | "
              f"DAE-GLS={b['dae_gls_rmse']*1e3:.3f} | DAE-R1={b['dae_ridge1_rmse']*1e3:.3f} | DAE-R10={b['dae_ridge10_rmse']*1e3:.3f}")
    for est in ('DAE_lam0', 'DAE_lam10'):
        sub = [r for r in targets if r['target_estimator'] == est and (r['kind'] != 'Q' or abs(r['q_sigma'] - 0.05) < 1e-12)]
        passed = sum(r['passes'] for r in sub)
        print(f'\n--- Gain predictor applied to {est} ({passed}/9 primary pass) ---')
        for r in sub:
            print(f"  IEEE {r['grid']:3d} {r['kind']}: sign={r['sign_accuracy']*100:5.1f}%, rho={r['spearman']:.3f}, "
                  f"neg(act/pred)={r['actual_negative_meters']}/{r['predicted_negative_meters']} of {r['meters']}, "
                  f"RMSE {r['base_rmse']*1e3:.3f} -> full {r['full_rmse']*1e3:.3f} -> gated {r['corrected_rmse']*1e3:.3f} "
                  f"({r['corrected_rmse_improvement']*100:+.2f}%) [{'PASS' if r['passes'] else 'FAIL'}]")


if __name__ == '__main__':
    main()
