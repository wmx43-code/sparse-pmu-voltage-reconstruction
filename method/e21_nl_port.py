"""E21 Strong Nonlinear Black-Box Local Port (Lur'e-NLPort).

Upgrades the 2nd-order linear Q->V impedance/droop & P-admittance local port
with physically monotone saturation & LVRT/current-circle switching nonlinearities:
  - Phase-shift gauge invariance preserved (b_PA,0 = 0, b_VA,0 = 0)
  - Hurwitz asymptotic stability enforced by exp-reparameterization
  - Global Index-1 Schur-pivot non-singularity guaranteed by Theorem 1:
      b_VQ,2 <= 0, c_q+ >= 0, c_q- >= 0, 0 <= gamma_v <= gamma_max < 1
  - Reduces smoothly to the linear port at small signals
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares


def softplus(x: np.ndarray, kappa: float = 10.0) -> np.ndarray:
    """Numerically stable C^infty softplus (1/kappa)*log(1 + exp(kappa*x))."""
    z = kappa * np.asarray(x, dtype=float)
    return np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -40.0, 30.0)))) / kappa


def sigmoid(x: np.ndarray, kappa: float = 10.0) -> np.ndarray:
    z = np.clip(kappa * np.asarray(x, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _simulate_2nd_order_observable(a1: float, a0: float, b2: float, b1: float, b0: float,
                                   u: np.ndarray, dt: float = 0.02) -> np.ndarray:
    """Exact trapezoidal integration of observable canonical form:
       z1' = z2 + (b1 - a1*b2)*u
       z2' = -a0*z1 - a1*z2 + (b0 - a0*b2)*u
       y   = z1 + b2*u
    Vectorized over batch of trajectories: u shape (B, T) -> y shape (B, T).
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    B, T = u.shape
    beta1 = b1 - a1 * b2
    beta0 = b0 - a0 * b2
    # 2x2 continuous-time A = [[0, 1], [-a0, -a1]], b = [beta1, beta0]
    h = dt / 2.0
    # Trapezoid step: (I - h A) z_{k+1} = (I + h A) z_k + h b (u_k + u_{k+1})
    # M = [[1, -h], [h*a0, 1 + h*a1]]
    det = 1.0 + h * a1 + (h * h) * a0
    m00 = (1.0 + h * a1) / det
    m01 = h / det
    m10 = -(h * a0) / det
    m11 = 1.0 / det
    # P = I + h A = [[1, h], [-h*a0, 1 - h*a1]]
    ad00 = m00 - m01 * h * a0
    ad01 = m00 * h + m01 * (1.0 - h * a1)
    ad10 = m10 - m11 * h * a0
    ad11 = m10 * h + m11 * (1.0 - h * a1)
    bd0 = h * (m00 * beta1 + m01 * beta0)
    bd1 = h * (m10 * beta1 + m11 * beta0)

    z1 = np.zeros(B, dtype=float)
    z2 = np.zeros(B, dtype=float)
    y = np.empty((B, T), dtype=float)
    y[:, 0] = b2 * u[:, 0]
    for t in range(T - 1):
        us = u[:, t] + u[:, t + 1]
        nz1 = ad00 * z1 + ad01 * z2 + bd0 * us
        nz2 = ad10 * z1 + ad11 * z2 + bd1 * us
        z1, z2 = nz1, nz2
        y[:, t + 1] = z1 + b2 * u[:, t + 1]
    return y


def _simulate_qv_linear(params: np.ndarray, dQ: np.ndarray, dtheta: np.ndarray,
                        dt: float = 0.02) -> np.ndarray:
    """2nd-order linear Q->V port (paper Eq. 4) with Hurwitz & b_VQ,2 <= 0."""
    eta1, eta0, eta_q2, bq1, bq0, ba2, ba1 = params
    a1 = float(np.exp(np.clip(eta1, -6.0, 5.0)))
    a0 = float(np.exp(np.clip(eta0, -6.0, 6.0)))
    bq2 = -float(np.exp(np.clip(eta_q2, -10.0, 3.0)))
    yq = _simulate_2nd_order_observable(a1, a0, bq2, bq1, bq0, dQ, dt)
    ya = _simulate_2nd_order_observable(a1, a0, ba2, ba1, 0.0, dtheta, dt)
    return yq + ya


def _solve_dv_nl_implicit(rhs: np.ndarray, gamma_v: float, v_db: float,
                          kappa_v: float = 25.0) -> np.ndarray:
    """Solve dV + gamma_v * softplus(-dV - v_db; kappa_v) = rhs for dV.
    Monotone strictly increasing LHS (derivative >= 1 - gamma_v > 0),
    so 4 damped Newton steps converge to machine precision (<1e-13).
    """
    if gamma_v <= 1e-12:
        return rhs
    dv = rhs.copy()
    for _ in range(6):
        sp = softplus(-dv - v_db, kappa_v)
        sg = sigmoid(-dv - v_db, kappa_v)
        f = dv + gamma_v * sp - rhs
        df = 1.0 - gamma_v * sg
        step = f / np.maximum(df, 1e-4)
        dv -= step
        if float(np.max(np.abs(step))) < 1e-12:
            break
    return dv


class LinearQVPort:
    """Baseline 2nd-order linear Q->V port (paper Eq. 4)."""

    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self.params = None

    def fit(self, dQ: np.ndarray, dtheta: np.ndarray, dV: np.ndarray,
            max_nfev: int = 120) -> 'LinearQVPort':
        dQ = np.atleast_2d(np.asarray(dQ, dtype=float))
        dtheta = np.atleast_2d(np.asarray(dtheta, dtype=float))
        dV = np.atleast_2d(np.asarray(dV, dtype=float))
        # Rough static droop init
        q_norm = float(np.sum(dQ ** 2)) + 1e-8
        slope = min(-1e-3, float(np.sum(dQ * dV)) / q_norm)
        p0 = np.array([
            np.log(3.0), np.log(4.0), np.log(max(abs(slope), 1e-3)),
            slope * 3.0, slope * 4.0, 0.0, 0.0,
        ])
        lb = np.array([-5.0, -5.0, -9.0, -50.0, -200.0, -10.0, -50.0])
        ub = np.array([4.5, 5.5, 2.5, 50.0, 200.0, 10.0, 50.0])

        def resid(p):
            pred = _simulate_qv_linear(p, dQ, dtheta, self.dt)
            return (pred - dV).ravel()

        res = least_squares(resid, np.clip(p0, lb + 1e-4, ub - 1e-4),
                            bounds=(lb, ub), max_nfev=max_nfev)
        self.params = res.x.copy()
        return self

    def predict(self, dQ: np.ndarray, dtheta: np.ndarray) -> np.ndarray:
        return _simulate_qv_linear(self.params, dQ, dtheta, self.dt)

    def schur_pivot_bound(self, J_qv_min: float = 1.0) -> float:
        bq2 = -float(np.exp(self.params[2]))
        return float(bq2 * J_qv_min - 1.0)


class LureNonlinearQVPort:
    """E21 Lur'e Monotone-Impedance + LVRT/Saturation Nonlinear Q->V Port.

    Algebraic equation (Eq. 2.3):
        z_{V,1}(t) + b_{VQ,2}*dQ + psi_imp(dQ) + b_{VA,2}*dtheta
            - dV - psi_LVRT(dV) = 0
    where:
        psi_imp(dQ) = -c_q+ * softplus(dQ - q_sat+, kq)
                      + c_q- * softplus(-dQ - q_sat-, kq)
                      + c_q2_quad (optional asymmetric curvature via softplus)
        psi_LVRT(dV) = gamma_v * softplus(-dV - v_db, kv)
    Cone constraints (Theorem 1):
        b_{VQ,2} <= 0,  c_q+ >= 0,  c_q- >= 0,  0 <= gamma_v <= 0.65 < 1.
    """

    def __init__(self, dt: float = 0.02, kappa_q: float = 12.0, kappa_v: float = 25.0,
                 gamma_max: float = 0.65):
        self.dt = dt
        self.kappa_q = kappa_q
        self.kappa_v = kappa_v
        self.gamma_max = gamma_max
        self.lin_params = None
        self.nl_params = None  # [c_qp, c_qm, q_sat_p, q_sat_m, gamma_v, v_db, c_dyn_sat]
        self.active_nl = False

    def _forward(self, lin_p: np.ndarray, nl_p: np.ndarray,
                 dQ: np.ndarray, dtheta: np.ndarray) -> np.ndarray:
        c_qp, c_qm, q_sp, q_sm, gamma_v, v_db, c_dyn = nl_p
        # Nonlinear monotone impedance increment psi_imp(dQ)
        psi_q = (
            -c_qp * softplus(dQ - q_sp, self.kappa_q)
            + c_qm * softplus(-dQ - q_sm, self.kappa_q)
        )
        # Dynamic saturation input enters the 2nd-order filter softly as effective Q_eff
        dQ_eff = dQ + c_dyn * (softplus(dQ - q_sp, self.kappa_q) - softplus(-dQ - q_sm, self.kappa_q))
        y_lin = _simulate_qv_linear(lin_p, dQ_eff, dtheta, self.dt)
        rhs = y_lin + psi_q
        return _solve_dv_nl_implicit(rhs, float(gamma_v), float(v_db), self.kappa_v)

    def fit(self, dQ: np.ndarray, dtheta: np.ndarray, dV: np.ndarray,
            excitation_v_thresh: float = 0.04, max_nfev: int = 160,
            reg_nl: float = 1e-4) -> 'LureNonlinearQVPort':
        dQ = np.atleast_2d(np.asarray(dQ, dtype=float))
        dtheta = np.atleast_2d(np.asarray(dtheta, dtype=float))
        dV = np.atleast_2d(np.asarray(dV, dtype=float))

        # Stage 1: Linear backbone
        lin_port = LinearQVPort(self.dt).fit(dQ, dtheta, dV, max_nfev=120)
        self.lin_params = lin_port.params.copy()

        # Excitation sufficiency gate (Section 2.4)
        max_dip = float(np.max(-dV))
        q_p75 = float(np.percentile(np.abs(dQ), 75)) + 1e-4
        if max_dip < excitation_v_thresh:
            self.nl_params = np.array([0.0, 0.0, q_p75, q_p75, 0.0, 0.10, 0.0])
            self.active_nl = False
            return self

        self.active_nl = True
        v_p75 = float(np.clip(np.percentile(np.maximum(-dV, 0.0), 75), 0.02, 0.25))
        # Joint refinement of [lin_params (7), nl_params (7)] with cone constraints
        p0 = np.concatenate([
            self.lin_params,
            np.array([0.05, 0.02, q_p75, q_p75, 0.10, v_p75, 0.0]),
        ])
        lb = np.array([
            -5.0, -5.0, -9.0, -50.0, -200.0, -10.0, -50.0,
            0.0, 0.0, 0.01 * q_p75, 0.01 * q_p75, 0.0, 0.01, -0.5,
        ])
        ub = np.array([
            4.5, 5.5, 2.5, 50.0, 200.0, 10.0, 50.0,
            10.0, 10.0, 5.0 * max(q_p75, 0.2), 5.0 * max(q_p75, 0.2),
            self.gamma_max, 0.40, 2.0,
        ])
        p0 = np.clip(p0, lb + 1e-6, ub - 1e-6)
        n_data = dV.size
        reg_scale = np.sqrt(reg_nl * n_data)

        def resid(p):
            pred = self._forward(p[:7], p[7:], dQ, dtheta)
            r_data = (pred - dV).ravel()
            # Mild anchor on nonlinear gains to prevent overfitting
            r_reg = reg_scale * np.array([p[7], p[8], p[11], p[13]])
            return np.concatenate([r_data, r_reg])

        res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=max_nfev)
        self.lin_params = res.x[:7].copy()
        self.nl_params = res.x[7:].copy()
        return self

    def predict(self, dQ: np.ndarray, dtheta: np.ndarray) -> np.ndarray:
        return self._forward(self.lin_params, self.nl_params, dQ, dtheta)

    def audit_index1(self, dQ_grid: np.ndarray, dV_grid: np.ndarray,
                     J_qv_min: float = 1.0) -> dict:
        """Verify Theorem 1 global Index-1 Schur-pivot negativity across all states."""
        bq2 = -float(np.exp(self.lin_params[2]))
        c_qp, c_qm, q_sp, q_sm, gamma_v, v_db, _ = self.nl_params
        dpsi_dq = (
            -c_qp * sigmoid(dQ_grid - q_sp, self.kappa_q)
            - c_qm * sigmoid(-dQ_grid - q_sm, self.kappa_q)
        )
        dpsi_dv = -gamma_v * sigmoid(-dV_grid - v_db, self.kappa_v)
        pivots = (bq2 + dpsi_dq) * J_qv_min - (1.0 + dpsi_dv)
        bound = -(1.0 - self.gamma_max) - abs(bq2) * J_qv_min
        return dict(
            max_pivot=float(np.max(pivots)),
            min_pivot=float(np.min(pivots)),
            theorem1_upper_bound=float(bound),
            strictly_nonsingular=bool(np.max(pivots) < -1e-3),
            active_nl=bool(self.active_nl),
            b_vq2=float(bq2),
            c_qp=float(c_qp),
            c_qm=float(c_qm),
            gamma_v=float(gamma_v),
        )


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-15)


def synthetic_gfl_lvrt_benchmark(seed: int = 20261201, n_train: int = 12, n_test: int = 12,
                                 T: int = 128, dt: float = 0.02) -> dict:
    """Physics-grounded GFL inverter with LVRT deadzone & circular current saturation.

    Simulates realistic grid-following IBR port response under mild, moderate, and deep
    fault voltage dips (0.02 - 0.38 pu), with:
      - Deadband |dV| < 0.08 pu: weak reactive control
      - LVRT zone 0.08 <= -dV <= 0.25 pu: fast reactive current injection Iq = K_lvrt*(-dV - 0.08)
      - Current ceiling: |I| <= I_max = 1.10 pu -> Q_g saturates at V_b * I_q_max!
      - Realistic PMU noise (sigma_V = 0.001, sigma_Q = 0.004) in offline recordings.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T) * dt
    V0 = 1.0
    P0 = 0.70
    Q0 = 0.05
    I_max = 1.10
    v_db = 0.08
    K_lvrt = 4.5
    tau_q = 0.045  # 45 ms inverter current-loop lag

    def gen_events(n_ev, dips):
        dV_arr = np.zeros((n_ev, T))
        dQ_arr = np.zeros((n_ev, T))
        da_arr = np.zeros((n_ev, T))
        for i in range(n_ev):
            dip = dips[i]
            t_on = rng.uniform(0.04, 0.20)
            dur = rng.uniform(0.18, 0.45)
            # Voltage trajectory: fault dip + damped post-fault oscillation
            env = np.where((t >= t_on) & (t <= t_on + dur), -dip, 0.0)
            post = np.where(t > t_on + dur,
                            -0.25 * dip * np.exp(-3.0 * (t - t_on - dur)) * np.cos(7.5 * (t - t_on - dur)),
                            0.0)
            # Smooth 1-frame ramp for numerical realism
            dv = env + post
            da = 0.4 * dip * np.sin(4.2 * np.maximum(0.0, t - t_on)) * np.exp(-1.2 * np.maximum(0.0, t - t_on))
            V = np.maximum(0.55, V0 + dv)
            # Target LVRT reactive current with circular limit
            iq_ref = Q0 / V0 + K_lvrt * np.maximum(0.0, -dv - v_db)
            id_pref = P0 / V
            # Reactive-priority circular current saturation
            iq_sat = np.clip(iq_ref, -I_max, I_max)
            q_ref = V * iq_sat
            # 1st-order inverter control lag + grid-impedance coupling
            q = np.zeros(T)
            q[0] = Q0
            alpha = dt / (tau_q + dt)
            for k in range(T - 1):
                q[k + 1] = (1.0 - alpha) * q[k] + alpha * q_ref[k + 1]
            # Add mild impedance feedback to V so Q->V is strictly physical & causal
            dv_eff = dv - 0.03 * (q - Q0) + 0.015 * da
            dV_arr[i] = dv_eff
            dQ_arr[i] = q - Q0
            da_arr[i] = da
        return dQ_arr, da_arr, dV_arr

    train_dips = np.linspace(0.03, 0.36, n_train)
    test_dips = np.linspace(0.04, 0.38, n_test)
    dQ_tr, da_tr, dV_tr = gen_events(n_train, train_dips)
    dQ_te, da_te, dV_te = gen_events(n_test, test_dips)

    # Add offline PMU noise (0.1% V, 0.4% Q) to training recordings
    dV_tr_n = dV_tr + rng.normal(0.0, 0.001, dV_tr.shape)
    dQ_tr_n = dQ_tr + rng.normal(0.0, 0.004, dQ_tr.shape)
    da_tr_n = da_tr + rng.normal(0.0, 0.001, da_tr.shape)

    lin = LinearQVPort(dt).fit(dQ_tr_n, da_tr_n, dV_tr_n)
    nl = LureNonlinearQVPort(dt).fit(dQ_tr_n, da_tr_n, dV_tr_n)

    pred_lin = lin.predict(dQ_te, da_te)
    pred_nl = nl.predict(dQ_te, da_te)

    # Split test into shallow (<0.15) vs deep LVRT/saturation (>=0.15)
    deep_mask = test_dips >= 0.15
    audit = nl.audit_index1(dQ_te, dV_te)
    return dict(
        r2_lin_all=r2_score(dV_te, pred_lin),
        r2_nl_all=r2_score(dV_te, pred_nl),
        r2_lin_deep=r2_score(dV_te[deep_mask], pred_lin[deep_mask]),
        r2_nl_deep=r2_score(dV_te[deep_mask], pred_nl[deep_mask]),
        rmse_lin_deep=float(np.sqrt(np.mean((dV_te[deep_mask] - pred_lin[deep_mask]) ** 2))),
        rmse_nl_deep=float(np.sqrt(np.mean((dV_te[deep_mask] - pred_nl[deep_mask]) ** 2))),
        index1_audit=audit,
    )
