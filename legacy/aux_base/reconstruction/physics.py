"""Positive-sequence differential-algebraic benchmark and its nominal AC tangent."""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent

DT, NT, PRE = .02, 128, 48


class Grid:
    def __init__(self, size, shifted=False):
        sys.path.insert(0, str(ROOT.parent / "ieee_cases"))
        from ieee_cases import PowerFlow
        case = PowerFlow(size)
        if shifted:
            sys.path.insert(0, str(ROOT.parent / "operating_points"))
            from grids import operating_point
            bus = int(case.ids[case.targets[0]])
            case = operating_point(case, bus, 1.015 * abs(case.v0[case.ix[bus]]), .02)
        gen = np.array(case.gen_buses)
        reference = gen[case.bus[gen, 1] == 3].item()
        eligible = gen[np.isin(gen, case.eligible)]
        self._set_network(case.ids, case.y, case.v0, case.load, case.ids[gen],
                          case.gen_s[gen], case.rating[gen], case.ids[reference],
                          case.ids[eligible[::3]], .25)

    @classmethod
    def from_network(cls, *, bus_ids, ybus, voltage, load_power, generator_ids,
                     generator_power, ratings, reference_id, gfm_ids, reactance=.25):
        """Build the same model on a solved network with arbitrary unique bus IDs.

        ybus excludes the constant-impedance loads represented by load_power.
        voltage and positive-consumption load_power follow bus_ids. Positive-injection
        generator_power and positive ratings follow generator_ids, one equivalent per
        generator bus. Powers/ratings use the common system base. reactance is scalar
        or per-generator on each device base. The reference has fixed internal voltage.
        """
        grid = cls.__new__(cls)
        grid._set_network(bus_ids, ybus, voltage, load_power, generator_ids, generator_power,
                          ratings, reference_id, gfm_ids, reactance)
        return grid

    def _set_network(self, bus_ids, ybus, voltage, load_power, generator_ids, generator_power,
                     ratings, reference_id, gfm_ids, reactance):
        self.ids = np.asarray(bus_ids)
        self.n = len(self.ids)
        self.y = np.asarray(ybus, dtype=complex)
        self.v0 = np.asarray(voltage, dtype=complex)
        loads = np.asarray(load_power, dtype=complex)
        ids = np.asarray(generator_ids)
        gfm_ids = np.atleast_1d(gfm_ids)
        rate = np.asarray(ratings, dtype=float)
        power = np.asarray(generator_power, dtype=complex)
        x = np.broadcast_to(np.asarray(reactance, dtype=float), ids.shape)
        if (self.ids.ndim != 1 or len(np.unique(self.ids)) != self.n or
                self.y.shape != (self.n, self.n) or self.v0.shape != self.ids.shape or loads.shape != self.ids.shape):
            raise ValueError("Ybus, voltages and loads must follow the same unique bus IDs.")
        if (ids.ndim != 1 or len(ids) < 2 or len(np.unique(ids)) != len(ids) or
                rate.shape != ids.shape or power.shape != ids.shape or not np.isin(ids, self.ids).all() or
                reference_id not in ids or reference_id in gfm_ids or not np.isin(gfm_ids, ids).all()):
            raise ValueError("Supply generator powers and ratings for each distinct port, one reference and valid GFM IDs.")
        if (not all(np.isfinite(a).all() for a in (self.y, self.v0, loads, rate, power, x)) or
                (abs(self.v0) == 0).any() or (rate <= 0).any() or (x <= 0).any()):
            raise ValueError("Require finite electrical data, nonzero voltage, and positive device ratings and reactances.")
        index = {bus: i for i, bus in enumerate(self.ids)}
        self.gen = np.array([index[bus] for bus in ids], dtype=int)
        self.yg = rate / (1j * x)
        self.adm = self.y + np.diag(loads.conj() / abs(self.v0)**2)
        self.adm[self.gen, self.gen] += self.yg
        self.z = np.linalg.inv(self.adm)
        self.w = self.z[:, self.gen] * self.yg
        current = (power / self.v0[self.gen]).conj()
        self.e0 = self.v0[self.gen] + current / self.yg
        self.dyn = np.flatnonzero(ids != reference_id)
        self.bus_dyn = self.gen[self.dyn]
        self.a0 = abs(self.e0[self.dyn])
        self.theta0 = np.angle(self.e0[self.dyn])
        self.rat = rate[self.dyn]
        self.s0 = self.e0[self.dyn] * current[self.dyn].conj() / self.rat
        self.ng = len(self.dyn)
        self.gfm = np.isin(ids[self.dyn], gfm_ids)
        self.m = np.where(self.gfm, .033, .055)
        self.damp = np.where(self.gfm, .30, .25)
        self.tau = np.where(self.gfm, .23, 2.4)
        self.gain = np.where(self.gfm, .19, .66)
        self.init_error = float(np.max(abs(self.w @ self.e0 - self.v0)))
        if self.init_error > 1e-6:
            raise ValueError(f"Bus phasors disagree with the supplied power-flow solution by {self.init_error:.3g} pu.")

    def internal(self, state):
        e = np.broadcast_to(self.e0, (len(state), len(self.gen))).copy()
        e[:, self.dyn] = state[:, 2] * np.exp(1j * state[:, 0])
        return e

    def network(self, state, sources, admittance, full=False, constant_power=False):
        e = self.internal(state)
        base_source = np.einsum("bi,bi->b", e, self.w[sources])
        if constant_power:
            # admittance carries conjugate complex power in this mode. Choose the
            # high-voltage root, continuous at zero injection, of the local PQ equation.
            t = self.z[sources, sources] * admittance
            b = abs(base_source)**2 - 2*t.real
            discriminant = b*b - 4*abs(t)**2
            if (discriminant < 0).any() or (b <= 0).any():
                raise ValueError("No high-voltage PQ solution for this load change.")
            admittance = admittance / ((b + np.sqrt(discriminant))/2)
        correction = admittance * base_source / (1 + admittance * self.z[sources, sources])
        if full:
            return e @ self.w.T - correction[:, None] * self.z[:, sources].T
        vt = e @ self.w[self.bus_dyn].T - correction[:, None] * self.z[self.bus_dyn][:, sources].T
        current = (e[:, self.dyn] - vt) * self.yg[self.dyn]
        return e[:, self.dyn] * current.conj() / self.rat

    def rhs(self, state, source, admittance, pars, constant_power=False):
        m, damp, tau, gain, h = pars
        s = self.network(state, source, admittance, constant_power=constant_power)
        a = state[:, 2]
        excitation = self.s0.imag / self.a0 - s.imag / a
        control = (self.s0.imag - s.imag) / a**h
        da = (self.a0 - a + gain * np.where(self.gfm, control, excitation)) / tau
        acc = (self.s0.real - s.real - damp * state[:, 1]) / m
        return np.stack((state[:, 1], acc, da), axis=1)

    def tangent(self, coupled=True):
        """Linearize with fixed nominal device coefficients; independent of event labels."""
        k, n = self.ng, self.n
        e = self.e0[self.dyn]
        de = np.block([np.diag(1j * e), np.zeros((k, k)), np.diag(e / self.a0)])
        vx = self.w[:, self.dyn] @ de
        shunt = -self.z * self.v0[None, :]
        vu = np.column_stack((shunt, -1j * shunt))
        yg = self.yg[self.dyn, None]
        i0 = self.yg[self.dyn] * (e-self.v0[self.bus_dyn])
        sx = (de*i0.conj()[:, None] + e[:, None]*(yg*(de-vx[self.bus_dyn])).conj()) / self.rat[:, None]
        su = e[:, None]*(-yg*vu[self.bus_dyn]).conj() / self.rat[:, None]
        p, q = sx.real.copy(), sx.imag.copy()
        if not coupled:
            p[:, 2*k:] = 0
            q[:, :k] = 0
        negq = -self.gain / self.tau / np.where(self.gfm, 1., self.a0)
        restoring = (-1 + np.where(self.gfm, 0., self.gain*self.s0.imag/self.a0**2)) / self.tau
        A = np.zeros((3*k, 3*k))
        A[:k, k:2*k] = np.eye(k)
        A[k:2*k] = -p / self.m[:, None]
        A[k:2*k, k:2*k] -= np.diag(self.damp / self.m)
        A[2*k:] = negq[:, None] * q
        A[2*k:, 2*k:] += np.diag(restoring)
        B = np.vstack((np.zeros((k, 2*n)), -su.real/self.m[:, None], negq[:, None]*su.imag))
        def measure(v):
            ratio = v / self.v0[:, None]
            return np.vstack((abs(self.v0)[:, None]*ratio.real, ratio.imag))
        return A, B, measure(vx), measure(vu)


def event_batch(grid, count, seed, dt=.01, sources=None, fixed_power_pu=None, timing=False, nominal=False):
    """Independent source, pulse, direction and hidden device coefficients in every event."""
    rng = np.random.default_rng(seed)
    n, k = grid.n, grid.ng
    src = rng.integers(n, size=count)
    if sources is not None:
        src=np.asarray(sources,dtype=int)
        if src.shape!=(count,) or ((src<0)|(src>=n)).any():
            raise ValueError("Supply one valid source bus index for every independent event.")
    onset = rng.uniform(.18, .46, count)
    hold = rng.uniform(.38, 1.02, count)
    ramp = rng.uniform(.07, .23, count)
    strength = rng.uniform(.012, .045, count)
    mix = rng.uniform(.08, .82, count)
    amp = rng.choice([-1., 1.], count) * strength / abs(grid.z[src, src]*grid.v0[src])
    remod = rng.uniform(-.25, .25, count)
    pq = fixed_power_pu is not None
    if pq:
        fixed_power_pu=np.broadcast_to(np.asarray(fixed_power_pu,dtype=float),(count,))
        if not np.isfinite(fixed_power_pu).all() or (fixed_power_pu<=0).any():
            raise ValueError("The switched apparent power must be positive.")
        amp = np.sign(amp)*fixed_power_pu
        remod = np.zeros_like(remod)
    def forcing(t):
        def smooth(x):
            x = np.clip(x, 0, 1)
            return x*x*(3-2*x)
        pulse = smooth((t-onset)/ramp) - smooth((t-onset-hold)/ramp)
        return amp*(mix-1j*np.sqrt(1-mix**2))*pulse*(1+remod*np.sin(2*np.pi*(t-onset)/hold))
    params = [p * rng.uniform(.8, 1.2, (count, k)) for p in (grid.m, grid.damp, grid.tau, grid.gain)]
    params.append(rng.integers(2, size=(count, k)))
    if nominal:
        params=[np.broadcast_to(p,(count,k)) for p in (grid.m,grid.damp,grid.tau,grid.gain,np.zeros(k))]
    x = np.broadcast_to(np.array([grid.theta0, np.zeros(k), grid.a0]), (count, 3, k)).copy()
    stride = round(DT/dt)
    out = np.empty((count, NT+2, 2*n), dtype=np.float32)
    bound = 0.
    for i in range((NT+1)*stride+1):
        t = i*dt
        a = forcing(t)
        if i % stride == 0:
            v = grid.network(x, src, a, True, pq)
            out[:, i//stride, :n] = abs(v)
            out[:, i//stride, n:] = np.angle(v/grid.v0) + np.angle(grid.v0)
            if i % (12*stride)==0:
                residual = v@grid.adm.T
                vs = v[np.arange(count),src]
                residual[np.arange(count),src] += a/vs.conj() if pq else a*vs
                residual[:,grid.gen] -= grid.internal(x)*grid.yg
                bound=max(bound,float(np.max(abs(residual))))
        if i < (NT+1)*stride:
            amid = forcing(t+dt/2)
            k1=grid.rhs(x,src,a,params,pq)
            k2=grid.rhs(x+.5*dt*k1,src,amid,params,pq)
            k3=grid.rhs(x+.5*dt*k2,src,amid,params,pq)
            k4=grid.rhs(x+dt*k3,src,forcing(t+dt),params,pq)
            x += dt*(k1+2*k2+2*k3+k4)/6
    assert bound<1e-8 and np.isfinite(out).all() and (out[:,:,:n]>.60).all()
    return (out, src, bound, onset+hold+ramp) if timing else (out, src, bound)
