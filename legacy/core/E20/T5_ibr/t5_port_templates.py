"""Unfitted low-order port primitives. Not a drop-in validated grid estimator.
No old data loaded, no global optimizer, and no risk-debiasing guarantee for nonlinear arms.
All angles are relative to the nominal synchronous rotating frame; powers use S=V*conj(I).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def legacy_channel_matrices(a1, a0, b10, b11, b12, ba1, ba2):
    """Exact algebraic realization used by E17; does not refit any coefficients."""
    A = np.array([[-a1, 1.], [-a0, 0.]])
    B = np.array([[b11-a1*b12, ba1-a1*ba2], [b10-a0*b12, -a0*ba2]])
    C = np.array([[1., 0.]])
    D = np.array([[b12, ba2]])
    return A, B, C, D


def route_by_type(device_types, legacy_callable, ibr_callable, *args, **kwargs):
    """SG path directly returns the unchanged callback result, without copying/recomputing it.
    A correct production integration must additionally freeze that callable and every input.
    """
    kinds = tuple(device_types)
    if not kinds or any(k not in ('SG', 'GFL', 'GFM') for k in kinds):
        raise ValueError('Known, nonempty public device types are required')
    if all(k == 'SG' for k in kinds):
        return legacy_callable(*args, **kwargs)
    return ibr_callable(*args, **kwargs)


def project_circle(command, limit):
    command = np.asarray(command, dtype=float)
    if command.shape != (2,) or limit <= 0:
        raise ValueError('One dq vector and a positive fixed current radius are required')
    norm = np.linalg.norm(command)
    return command * min(1., limit/max(norm, 1e-30))


def normal_cone_gap(command, feasible_current, limit, feasibility_tol=1e-12):
    """VI gap >= squared distance to projection, ONLY for feasible_current in the fixed circle.
    This is a deterministic command-level diagnostic, not a hidden-state accuracy certificate.
    """
    a, i = np.asarray(command, float), np.asarray(feasible_current, float)
    if np.linalg.norm(i) > limit + feasibility_tol:
        raise ValueError('Actual current is infeasible; normal-cone gap bound does not apply')
    d = a - i
    return float(limit*np.linalg.norm(d)-d@i)


@dataclass(frozen=True)
class GFLParameters:
    tau_i: float = 0.03
    kp: float = 2*np.pi*60*0.10
    ki: float = 2*np.pi*60*1.0
    i_max: float = 1.1
    v_floor: float = 0.15
    v_dip: float = 0.85
    lvrt_gain: float = 0.0  # separate planned ablation; do not bundle it into the four basic arms


def gfl_rhs(state, voltage, p_ref, q_ref, params=GFLParameters(), arm='pll_limit'):
    """A1 implicit I/V with ideal angle; A2 +circle; A3 +SRF-PLL.
    state=[id,iq,relative_PLL_angle,integrator]. Non-PLL angles are ideal visible voltage angles.
    Current tracking is in the chosen controller dq frame, not a full L-filter EMT equation.
    Dynamic current is not simultaneously constrained by a second algebraic KKT equality.
    """
    if arm not in ('implicit', 'limit', 'pll_limit'):
        raise ValueError('Unknown arm')
    if params.tau_i <= 0 or params.v_floor <= 0:
        raise ValueError('Positive time constant and low-voltage regularizer required')
    x = np.asarray(state, float)
    vm = abs(voltage)
    angle = x[2] if arm == 'pll_limit' else np.angle(voltage)
    vp = voltage * np.exp(-1j*angle)
    q_target = q_ref + params.lvrt_gain*max(0., params.v_dip-vm)
    # Standard aligned-dq power command, not a general exact PQ inversion at nonzero vq.
    command = np.array([p_ref, -q_target])/max(vm, params.v_floor)
    limited = command if arm == 'implicit' else project_circle(command, params.i_max)
    dx = np.zeros(4)
    dx[:2] = (limited-x[:2])/params.tau_i
    if arm == 'pll_limit':
        dx[2] = params.kp*vp.imag + params.ki*x[3]
        dx[3] = vp.imag
    current = complex(x[0],x[1])*np.exp(1j*angle)
    info = {'command': command, 'limited_command': limited,
            'limit_active': bool(np.linalg.norm(command) > params.i_max) if arm != 'implicit' else False,
            'low_voltage_regularized': bool(vm < params.v_floor), 'v_q_pll': vp.imag}
    return dx, current, info


@dataclass(frozen=True)
class GFMParameters:
    inertia: float = 6.0
    damping: float = 15.0
    tau_e: float = 0.05
    q_droop: float = 0.02
    resistance: float = 0.01
    reactance: float = 0.15
    i_max: float = 1.3
    antiwindup: float = 0.0


def gfm_rhs(state, voltage, p_ref, q_ref, e_ref, params=GFMParameters(), current_limit=False):
    """Three-state VSG port with optional algebraic current limit, not stock REGCV1 replication.
    M=0 droop is a separate algebraic model and is deliberately not divided by zero here.
    """
    if params.inertia <= 0 or params.tau_e <= 0:
        raise ValueError('Use a separate algebraic-droop implementation for zero inertia')
    delta, omega, amplitude = np.asarray(state, float)
    source = amplitude*np.exp(1j*delta)
    impedance = complex(params.resistance,params.reactance)
    raw = (source-voltage)/impedance
    if current_limit:
        limited = project_circle([raw.real,raw.imag],params.i_max)
        current = complex(*limited)
    else:
        current = raw
    power = voltage*np.conj(current)
    equivalent_source = voltage+impedance*current
    aw = params.antiwindup*((equivalent_source-source)*np.exp(-1j*delta)).real
    dx = np.array([omega, (p_ref-power.real-params.damping*omega)/params.inertia,
                   (e_ref-amplitude-params.q_droop*(power.imag-q_ref)+aw)/params.tau_e])
    return dx, current


def effective_information(jacobian, nuisance=None, noise_std=1.0):
    """White independent-noise illustration. Full correlated covariance must be whitened upstream.
    Returned information is for parameters whose target does not depend on the nuisance.
    """
    scale = np.asarray(noise_std,float)
    if scale.ndim == 1:
        scale = scale[:,None]
    if np.any(scale <= 0):
        raise ValueError('Noise standard deviations must be positive')
    A = np.asarray(jacobian,float)/scale
    if nuisance is None:
        projected = A
    else:
        B = np.asarray(nuisance,float)/scale
        projected = A-B@(np.linalg.pinv(B)@A)
    F = projected.T@projected
    s = np.linalg.svd(projected,compute_uv=False)
    tol = np.finfo(float).eps*max(projected.shape)*(s[0] if len(s) else 0.)
    return {'F': F, 'singular_values': s, 'rank': int(np.count_nonzero(s>tol)), 'rank_tol': tol}
