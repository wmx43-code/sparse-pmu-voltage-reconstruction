"""R9 WECC 243-Bus + Real Physical Field PMU Noise (DOE LBNL) Common Module.

Uses:
  - Official NREL/PNNL/IEEE-NASPI 243-bus WECC dynamic model (243 buses, 451 lines,
    109 GENROU + 109 SEXS + 37 TGOV1 + 47 GAST + 25 HYGOV + 10 IEEEST + 37 REGCA1 IBRs)
  - Realistic Mixed ZIP loads: 30% P + 40% I + 30% Z (active), 20% Q + 30% I + 50% Z (reactive)
  - Real physical field PMU noise bank from 65 DOE LBNL CSV files (195 phase channels,
    AR(1) rho1 ~ 0.78/0.88, Corr(V,theta) ~ 0.63, non-Gaussian kurtosis)
  - Untouched frozen E21 solvers from e21_wave3d.py and e21_shred_baseline.py
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import null_space, solve, lu_factor, lu_solve
from scipy.fft import dct

sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
E21_ROOT = Path(__file__).resolve().parent.parent
if str(E21_ROOT) not in sys.path:
    sys.path.insert(0, str(E21_ROOT))

import andes
import kvxopt
import e21_wave3d as w3d

R9_ROOT = Path(__file__).resolve().parent
CASES_DIR = R9_ROOT / 'cases'
NOISE_BANK_PATH = R9_ROOT / 'real_pmu_noise' / 'lbnl_noise_bank.npz'
RAW_V33 = CASES_DIR / 'wecc240_v33_clean.raw'
DYR_ANDES = CASES_DIR / 'wecc240_andes.dyr'

PRE = 48
NT = 128
DT = 0.02
SIGMA_V = 0.01
SIGMA_A = 0.003
K_PMU = 50  # 50 / 243 = 20.6% sparse PMU deployment

ZIP_CFG = dict(pq2z=1, p2p=0.3, p2i=0.4, p2z=0.3, q2q=0.2, q2i=0.3, q2z=0.5)
OP_SCALES = {0: 1.00, 1: 0.95, 2: 1.04}  # op=0 Dev nominal; op=1,2 R9 shifted operating points
BANDS = ('Mild', 'Moderate', 'Transition', 'Fault')


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def build_andes_wecc240(op: int = 0, fault_bus: int | None = None,
                        rf: float = 0.01, xf: float = 0.05,
                        tf: float = 0.96, tc: float = 1.18):
    """Build WECC 243-bus ANDES system with Mixed ZIP loads and proportional load/gen scaling."""
    lscale = OP_SCALES[int(op)]
    ss = andes.load(str(RAW_V33), addfile=str(DYR_ANDES), setup=False, no_output=True)
    ss.SEXS.EMAX.v = [max(float(v), 4.5) for v in ss.SEXS.EMAX.v]
    if lscale != 1.0:
        ss.PQ.p0.v = [float(v) * lscale for v in ss.PQ.p0.v]
        ss.PQ.q0.v = [float(v) * lscale for v in ss.PQ.q0.v]
        ss.PV.p0.v = [float(v) * lscale for v in ss.PV.p0.v]
    for k, v in ZIP_CFG.items():
        setattr(ss.PQ.config, k, v)
    if fault_bus is not None:
        ss.add('Fault', dict(bus=int(fault_bus), tf=float(tf), tc=float(tc),
                             rf=float(rf), xf=float(xf)))
    ss.setup()
    ss.PFlow.run()
    return ss


def extract_ybus_from_andes(ss) -> tuple[np.ndarray, np.ndarray]:
    """Build exact complex Ybus_line and Ybus (including shunts) directly from ANDES Line.build_y()."""
    Y_line = np.array(kvxopt.matrix(ss.Line.build_y()), dtype=np.complex128)
    bus_idx_list = [int(b) for b in ss.Bus.idx.v]
    b2i = {b: i for i, b in enumerate(bus_idx_list)}
    Y_bus = Y_line.copy()
    if hasattr(ss, 'Shunt') and ss.Shunt.n > 0:
        for k in range(ss.Shunt.n):
            if int(ss.Shunt.u.v[k]) == 0:
                continue
            i = b2i[int(ss.Shunt.bus.v[k])]
            Y_bus[i, i] += complex(float(ss.Shunt.g.v[k]), float(ss.Shunt.b.v[k]))
    if hasattr(ss, 'ShuntSw') and ss.ShuntSw.n > 0:
        for k in range(ss.ShuntSw.n):
            if int(ss.ShuntSw.u.v[k]) == 0:
                continue
            i = b2i[int(ss.ShuntSw.bus.v[k])]
            Y_bus[i, i] += complex(float(ss.ShuntSw.g.v[k]), float(ss.ShuntSw.b.v[k]))
    return Y_line, Y_bus


def extract_static_wecc240(ops=(0, 1, 2)) -> dict:
    """Extract public static network descriptor across operating points (zero internal DAE params!)."""
    V0_list, th0_list, Pnet_list, Qnet_list = [], [], [], []
    bus_ids = gen_bus = area_ids = vn_kv = gen_sn = None
    Y_line = Y_bus = None

    for op in ops:
        ss = build_andes_wecc240(op=op)
        assert ss.PFlow.converged, f'WECC240 PFlow failed at op={op}'
        if bus_ids is None:
            bus_ids = np.array([int(b) for b in ss.Bus.idx.v], dtype=int)
            area_ids = np.array([int(a) for a in ss.Bus.area.v], dtype=int)
            vn_kv = np.array([float(v) for v in ss.Bus.Vn.v], dtype=float)
            b2i = {int(b): i for i, b in enumerate(bus_ids)}
            # Active generating buses (public static PV + Slack + nameplate capacity Sn)
            sn_by_bus = {}
            for mdl in (ss.PV, ss.Slack):
                for k in range(mdl.n):
                    if int(mdl.u.v[k]) == 0:
                        continue
                    b = int(mdl.bus.v[k])
                    sn_by_bus[b] = sn_by_bus.get(b, 0.0) + max(float(mdl.Sn.v[k]) / 100.0, 1.0)
            gen_bus = np.array(sorted(sn_by_bus.keys()), dtype=int)
            gen_sn = np.array([sn_by_bus[int(b)] for b in gen_bus], dtype=float)
            Y_line, Y_bus = extract_ybus_from_andes(ss)

        v0 = np.array(ss.Bus.v.v, dtype=float)
        a0 = np.array(ss.Bus.a.v, dtype=float)
        u0 = v0 * np.exp(1j * a0)
        i0 = Y_bus @ u0
        s0 = u0 * np.conj(i0)  # net injection into network
        V0_list.append(v0)
        th0_list.append(a0)
        Pnet_list.append(s0.real)
        Qnet_list.append(s0.imag)

    # Select K_PMU=50 sparse core PMUs purely from public static topology via frozen weighted Q-DEIM!
    st_tmp = dict(
        bus_ids=bus_ids,
        gen_bus=gen_bus,
        area_ids=area_ids,
        vn_kv=vn_kv,
        gen_sn=gen_sn,
        op_ids=np.array(ops, dtype=int),
        Ybus_line=Y_line,
        Ybus=Y_bus,
        V0=np.stack(V0_list, axis=0),
        theta0=np.stack(th0_list, axis=0),
        Pnet0=np.stack(Pnet_list, axis=0),
        Qnet0=np.stack(Qnet_list, axis=0),
        Pload0=np.maximum(-np.stack(Pnet_list, axis=0), 0.0),
        Qload0=np.maximum(-np.stack(Qnet_list, axis=0), 0.0),
    )
    pmu_idx = np.array(sorted(w3d.q_deim_wave_placement(st_tmp, op=0, k_max=K_PMU, weighted=True)), dtype=int)
    st_tmp['pmu_idx'] = pmu_idx
    st_tmp['pmu_bus'] = bus_ids[pmu_idx]
    return st_tmp


def choose_disjoint_sources(st: dict, n_dev: int = 24, n_blind: int = 24, seed: int = 20261201):
    """Deterministically partition non-generator, non-PMU buses into strictly disjoint Dev & R9 Blind source sets."""
    bus_ids = st['bus_ids']
    area_ids = st['area_ids']
    gen_set = set(int(b) for b in st['gen_bus'])
    pmu_set = set(int(b) for b in st['pmu_bus'])
    # Prefer transmission/subtransmission buses (>= 115 kV) that are neither gen nor PMU
    cands = [int(b) for i, b in enumerate(bus_ids)
             if int(b) not in gen_set and int(b) not in pmu_set and st['vn_kv'][i] >= 115.0]
    rng = np.random.default_rng(seed)
    # Stratified draw across areas so both Dev and R9 cover all 4 WECC areas evenly
    b2a = {int(b): int(a) for b, a in zip(bus_ids, area_ids)}
    by_area = {}
    for b in cands:
        by_area.setdefault(b2a[b], []).append(b)
    ordered = []
    for a in sorted(by_area.keys()):
        arr = np.array(by_area[a], dtype=int)
        rng.shuffle(arr)
        by_area[a] = list(arr)
    # Round-robin across areas
    while any(by_area.values()):
        for a in sorted(by_area.keys()):
            if by_area[a]:
                ordered.append(int(by_area[a].pop(0)))
    assert len(ordered) >= n_dev + n_blind, f'Not enough candidate buses: {len(ordered)}'
    dev_sources = sorted(ordered[:n_dev])
    blind_sources = sorted(ordered[n_dev:n_dev + n_blind])
    assert len(set(dev_sources) & set(blind_sources)) == 0
    return dev_sources, blind_sources


class WeccPortSpace:
    """Complex phasor KCL harmonic manifold space compatible with frozen e21_wave3d.py
    (supports both exact-KCL Port-STGW and soft-KCL Full-STGW under mixed ZIP loads).
    """

    def __init__(self, st: dict, op: int, source: int):
        self.n = len(st['bus_ids'])
        oi = list(st['op_ids']).index(int(op))
        self.v0 = st['V0'][oi].copy()
        self.a0 = st['theta0'][oi].copy()
        self.u0 = self.v0 * np.exp(1j * self.a0)
        self.phase = np.exp(1j * self.a0)
        self.tscale = SIGMA_A * self.v0
        ports = set(int(b) for b in st['gen_bus']) | {int(source)}
        self.interior = np.array([i for i, b in enumerate(st['bus_ids']) if int(b) not in ports], dtype=int)
        self.ports = [int(b) for b in st['bus_ids'] if int(b) in ports]

        # Exact steady-state effective load admittance on passive interior buses: y_l = -I0 / U0
        i0 = st['Ybus'] @ self.u0
        yl = np.zeros(self.n, dtype=np.complex128)
        yl[self.interior] = -i0[self.interior] / self.u0[self.interior]
        Y_tot = st['Ybus'] + np.diag(yl)
        self.K = Y_tot[self.interior]
        err = float(np.max(np.abs(self.K @ self.u0))) if len(self.interior) else 0.0
        if err > 1e-7:
            raise ValueError(f'Steady-state KCL residual too large: {err}')

        T = np.concatenate([np.diag(SIGMA_V * self.phase), np.diag(1j * self.tscale * self.phase)], axis=1)
        KT = self.K @ T
        C = np.concatenate([KT.real, KT.imag], axis=0)
        norms = np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-15)
        self.C = C / norms
        self.U = null_space(self.C, rcond=1e-10)
        self.audit = dict(port_count=len(ports), nullity=int(self.U.shape[1]), steady_kcl=err)

    def to_x(self, u: np.ndarray, indices=None) -> np.ndarray:
        ix = np.arange(self.n) if indices is None else np.asarray(indices)
        z = (u - self.u0[ix]) * self.phase[ix].conj()
        return np.concatenate([z.real / SIGMA_V, z.imag / self.tscale[ix]], axis=-1)

    def to_u(self, x: np.ndarray) -> np.ndarray:
        z = SIGMA_V * x[..., :self.n] + 1j * self.tscale * x[..., self.n:]
        return self.u0 + self.phase * z

    def base_x(self, base: np.ndarray) -> np.ndarray:
        return self.to_x((self.v0 + base[..., :self.n]) * np.exp(1j * (self.a0 + base[..., self.n:])))

    def observed_x(self, yv: np.ndarray, ya: np.ndarray, si: np.ndarray, bias_correct: bool = True) -> np.ndarray:
        corr = np.exp(0.5 * SIGMA_A ** 2 * (1.0 + 1.0 / PRE)) if bias_correct else 1.0
        u = (self.v0[si] + yv) * np.exp(1j * (self.a0[si] + ya)) * corr
        return self.to_x(u, si)


class RealLBNLNoiseInjector:
    """Real physical field PMU noise injector using 195 DOE LBNL channels (zero Gaussian RNG)."""

    def __init__(self, bank_path: Path = NOISE_BANK_PATH):
        d = np.load(bank_path, allow_pickle=True)
        self.rv_unit = d['rv_unit']      # (C, 48)
        self.ra_unit = d['ra_unit']      # (C, 48)
        self.sv_native = d['sv_native']  # (C,)
        self.sa_native = d['sa_native']  # (C,)
        self.C, self.W = self.rv_unit.shape

    def sample_real_noise(self, n_pmu: int, n_total: int, rng: np.random.Generator,
                          sigma_v: float = SIGMA_V, sigma_a: float = SIGMA_A,
                          native_scale: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Draw (n_total, n_pmu) paired real LBNL V & theta noise trajectories via block bootstrap."""
        n_blocks = (n_total + self.W - 1) // self.W
        nv = np.empty((n_total, n_pmu), dtype=float)
        na = np.empty((n_total, n_pmu), dtype=float)
        for j in range(n_pmu):
            # Pick a real physical LBNL channel group and concatenate real 48-frame blocks
            ch_seq = rng.integers(0, self.C, size=n_blocks)
            shifts = rng.integers(0, self.W, size=n_blocks)
            signs = rng.choice([-1.0, 1.0], size=n_blocks)
            bv, ba = [], []
            for ch, sh, sgn in zip(ch_seq, shifts, signs):
                # Same channel, same circular shift, same sign for V and theta -> preserves exact Corr(V,theta) & AR(1)!
                sv_k = self.sv_native[ch] if native_scale else sigma_v
                sa_k = self.sa_native[ch] if native_scale else sigma_a
                bv.append(sgn * np.roll(self.rv_unit[ch], int(sh)) * sv_k)
                ba.append(sgn * np.roll(self.ra_unit[ch], int(sh)) * sa_k)
            nv[:, j] = np.concatenate(bv)[:n_total]
            na[:, j] = np.concatenate(ba)[:n_total]
        return nv, na

    def observe_pre_subtracted(self, V_true: np.ndarray, A_true: np.ndarray, si: np.ndarray,
                               rng: np.random.Generator, mode: str = 'lbnl_scaled') -> tuple[np.ndarray, np.ndarray]:
        """Return (NT, k) pre-window-subtracted noisy PMU increments (yv, ya)."""
        n_tot = PRE + NT
        if mode == 'lbnl_scaled':
            nv, na = self.sample_real_noise(len(si), n_tot, rng, SIGMA_V, SIGMA_A, native_scale=False)
        elif mode == 'lbnl_native':
            nv, na = self.sample_real_noise(len(si), n_tot, rng, native_scale=True)
        elif mode == 'gaussian_ctrl':
            nv = rng.normal(0.0, SIGMA_V, size=(n_tot, len(si)))
            na = rng.normal(0.0, SIGMA_A, size=(n_tot, len(si)))
        else:
            raise ValueError(f'Unknown noise mode: {mode}')

        # Full 176-frame noisy stream on PMUs; subtract 48-frame pre-window mean (exact paper protocol!)
        v_obs = V_true[:n_tot, si] + nv
        a_obs = A_true[:n_tot, si] + na
        yv = v_obs[PRE:PRE + NT] - v_obs[:PRE].mean(axis=0, keepdims=True)
        ya = a_obs[PRE:PRE + NT] - a_obs[:PRE].mean(axis=0, keepdims=True)
        return yv, ya


class WeccCalBGBackbone:
    """36-coefficient reduced-order electromechanical-voltage playback (Eq. 1) on WECC 243-bus.

    5D shared background constants psi_bg = (X_d, m, d, tau_v, K_v) calibrated ONLY via
    low-frequency LOO-PMU on Dev (zero hidden bus ground truth).
    """

    def __init__(self, st: dict, psi_bg: tuple[float, float, float, float, float] = (0.25, 0.08, 0.04, 0.80, 1.50),
                 ridge: float = 0.25):
        self.st = st
        self.n = len(st['bus_ids'])
        self.b2i = {int(b): i for i, b in enumerate(st['bus_ids'])}
        self.gen_idx = np.array([self.b2i[int(b)] for b in st['gen_bus']], dtype=int)
        self.ng = len(self.gen_idx)
        self.sn = st['gen_sn'].copy()
        self.psi_bg = tuple(float(x) for x in psi_bg)
        self.ridge = float(ridge)

        # 16 shifted triangular basis (spacing 8 frames = 160 ms) for P & Q + 4 Legendre angle basis
        t = np.arange(NT, dtype=float)
        centers = np.linspace(0.0, NT - 1.0, 16)
        width = 8.0
        self.tri = np.maximum(0.0, 1.0 - np.abs(t[:, None] - centers[None, :]) / width)  # (128, 16)
        s = np.linspace(-1.0, 1.0, NT)
        self.leg = np.column_stack([np.ones_like(s), s, 0.5 * (3 * s ** 2 - 1), 0.5 * (5 * s ** 3 - 3 * s)])  # (128, 4)

        self._op_cache = {}
        self._basis_cache = {}

    def _get_op_matrices(self, op: int):
        op = int(op)
        if op in self._op_cache:
            return self._op_cache[op]
        oi = list(self.st['op_ids']).index(op)
        v0 = self.st['V0'][oi]
        a0 = self.st['theta0'][oi]
        u0 = v0 * np.exp(1j * a0)
        Y = self.st['Ybus']
        i0 = Y @ u0
        s0 = u0 * np.conj(i0)
        P0, Q0 = s0.real, s0.imag

        # Linearized AC power flow Jacobian J = [[H, N], [J_qp, L]] around (a0, v0)
        # dP/da_j, dP/dV_j, dQ/da_j, dQ/dV_j (exact analytical!)
        n = self.n
        G, B = Y.real, Y.imag
        da = a0[:, None] - a0[None, :]
        cos_da = np.cos(da)
        sin_da = np.sin(da)
        vv = v0[:, None] * v0[None, :]
        H = vv * (G * sin_da - B * cos_da)
        np.fill_diagonal(H, -Q0 - B.diagonal() * (v0 ** 2))
        N = v0[:, None] * (G * cos_da + B * sin_da)
        np.fill_diagonal(N, P0 / v0 + G.diagonal() * v0)
        Jqp = -vv * (G * cos_da + B * sin_da)
        np.fill_diagonal(Jqp, P0 - G.diagonal() * (v0 ** 2))
        L = v0[:, None] * (G * sin_da - B * cos_da)
        np.fill_diagonal(L, Q0 / v0 - B.diagonal() * v0)

        # Add constant-Z + constant-I linearized load sensitivities on non-gen buses:
        # P_load(V) ~ P_l0 (p_z (V/V0)^2 + p_i (V/V0) + p_p) -> dP_load/dV = P_l0/V0 * (2*p_z + p_i)
        # Note: P_net = P_g - P_load -> d(P_net + P_load)/dV = N + diag(dP_load/dV)
        # Approximate using steady-state net load on non-gen buses (public static info only!)
        non_g = np.ones(n, dtype=bool)
        non_g[self.gen_idx] = False
        pl0 = np.where(non_g, np.maximum(-P0, 0.0), 0.0)
        ql0 = np.where(non_g, np.maximum(-Q0, 0.0), 0.0)
        dp_dv = (pl0 / v0) * (2.0 * ZIP_CFG['p2z'] + ZIP_CFG['p2i'])
        dq_dv = (ql0 / v0) * (2.0 * ZIP_CFG['q2z'] + ZIP_CFG['q2i'])
        N_tot = N + np.diag(dp_dv)
        L_tot = L + np.diag(dq_dv)

        # Build generator linearized Norton admittance (1 / (j X_d / Sn)) coupling internal (delta, E') to bus (a, V)
        X_d, m_c, d_c, tau_v, K_v = self.psi_bg
        bg = self.sn / max(X_d, 1e-3)  # susceptance per generator bus
        # dP_g = bg * v0_g * (d_delta - d_a_g)  (approx E'0 ~ v0_g)
        # dQ_g = bg * (d_E' - d_V_g)
        # Substituting into network balance (dP_net - dP_g = dP_ext, dQ_net - dQ_g = dQ_ext):
        H_aug = H.copy()
        L_aug = L_tot.copy()
        for k, gi in enumerate(self.gen_idx):
            H_aug[gi, gi] += bg[k] * v0[gi]
            L_aug[gi, gi] += bg[k]

        J_net = np.block([[H_aug, N_tot], [Jqp, L_aug]]) + 1e-7 * np.eye(2 * n)
        lu_net = lu_factor(J_net)
        M_g = m_c * self.sn
        D_g = d_c * self.sn
        omega0 = 2.0 * np.pi * 60.0

        # Precompute sensitivity of bus (a, V) to generator internal states (delta, E'):
        # RHS_delta has +bg_k * v0_g at row gi (active balance); RHS_Ep has +bg_k at row n+gi (reactive balance)
        rhs_int = np.zeros((2 * n, 2 * self.ng), dtype=float)
        for k, gi in enumerate(self.gen_idx):
            rhs_int[gi, k] = bg[k] * v0[gi]
            rhs_int[n + gi, self.ng + k] = bg[k]
        S_int = lu_solve(lu_net, rhs_int)  # (2n, 2*ng) maps [delta; E'] -> [a; V]

        # Build continuous-time state matrix A_c on x = [delta (ng), dw (ng), Ep (ng)] (size 3*ng = 168)
        # dP_e = bg * v0_g * (delta - a_g) = bg*v0_g*delta - bg*v0_g*(S_int[gen_idx] @ [delta; Ep] + a_ext_g)
        # tau_v * dEp/dt = -Ep - K_v * dV_g  (AVR negative feedback: voltage drop boosts E'!)
        ng = self.ng
        S_ag = S_int[self.gen_idx, :]          # (ng, 2*ng)
        S_vg = S_int[n + self.gen_idx, :]      # (ng, 2*ng)
        bv = bg * v0[self.gen_idx]

        # A_c (3ng x 3ng)
        Ac = np.zeros((3 * ng, 3 * ng), dtype=float)
        Ac[:ng, ng:2 * ng] = omega0 * np.eye(ng)
        # M d(dw)/dt = -D dw - bv*(delta - a_g)
        Ac[ng:2 * ng, :ng] = (bv[:, None] * S_ag[:, :ng] - np.diag(bv)) / M_g[:, None]
        Ac[ng:2 * ng, ng:2 * ng] = -np.diag(D_g / M_g)
        Ac[ng:2 * ng, 2 * ng:] = (bv[:, None] * S_ag[:, ng:]) / M_g[:, None]
        # dEp/dt = (-Ep - K_v * V_g) / tau_v
        Ac[2 * ng:, :ng] = (-K_v * S_vg[:, :ng]) / tau_v
        Ac[2 * ng:, 2 * ng:] = (-np.eye(ng) - K_v * S_vg[:, ng:]) / tau_v

        # Trapezoidal (Crank-Nicolson) discrete propagator (unconditionally stable for stiff modes!)
        I3 = np.eye(3 * ng)
        lhs_trap = lu_factor(I3 - 0.5 * DT * Ac)
        rhs_trap = I3 + 0.5 * DT * Ac

        res = dict(lu_net=lu_net, S_int=S_int, bv=bv, M_g=M_g, K_v=K_v, tau_v=tau_v,
                   lhs_trap=lhs_trap, rhs_trap=rhs_trap)
        self._op_cache[op] = res
        return res

    def build_basis(self, op: int, source_bus: int) -> np.ndarray:
        """Return (36, NT, 2*n) basis tensor mapping 36 coeffs -> [dV (n), dA (n)] across NT=128 frames."""
        key = (int(op), int(source_bus))
        if key in self._basis_cache:
            return self._basis_cache[key]

        opm = self._get_op_matrices(op)
        n, ng = self.n, self.ng
        si_bus = self.b2i[int(source_bus)]

        # Unit active/reactive injection at source bus -> static network response (2n, 2)
        rhs_src = np.zeros((2 * n, 2), dtype=float)
        rhs_src[si_bus, 0] = 1.0
        rhs_src[n + si_bus, 1] = 1.0
        S_src = lu_solve(opm['lu_net'], rhs_src)  # (2n, 2): col0=P_src, col1=Q_src
        a_src_g = S_src[self.gen_idx, :]          # (ng, 2)
        v_src_g = S_src[n + self.gen_idx, :]      # (ng, 2)

        # Input matrix B_c (3ng, 2) for [dP_src, dQ_src]
        Bc = np.zeros((3 * ng, 2), dtype=float)
        Bc[ng:2 * ng, :] = (opm['bv'][:, None] * a_src_g) / opm['M_g'][:, None]
        Bc[2 * ng:, :] = (-opm['K_v'] * v_src_g) / opm['tau_v']

        # Propagate all 32 triangular basis inputs simultaneously in one vectorized loop!
        # U_in: (NT, 32, 2) -> first 16 are P_src, next 16 are Q_src
        U_in = np.zeros((NT, 32, 2), dtype=float)
        U_in[:, :16, 0] = self.tri
        U_in[:, 16:, 1] = self.tri

        X_state = np.zeros((3 * ng, 32), dtype=float)
        basis = np.zeros((36, NT, 2 * n), dtype=float)
        S_int = opm['S_int']
        lhs_trap, rhs_trap = opm['lhs_trap'], opm['rhs_trap']

        for t_i in range(NT):
            u_cur = U_in[t_i].T  # (2, 32)
            if t_i > 0:
                u_prev = U_in[t_i - 1].T
                rhs_x = rhs_trap @ X_state + 0.5 * DT * (Bc @ (u_prev + u_cur))
                X_state = lu_solve(lhs_trap, rhs_x)
            # Bus response [dA; dV] = S_int @ [delta; Ep] + S_src @ u_cur
            de_ep = np.vstack([X_state[:ng], X_state[2 * ng:]])  # (2ng, 32)
            av = S_int @ de_ep + S_src @ u_cur                   # (2n, 32)
            # Store as [dV, dA] to match e21_wave3d base_one convention!
            basis[:32, t_i, :n] = av[n:, :].T
            basis[:32, t_i, n:] = av[:n, :].T

        # 4 Legendre common-mode angle basis columns (voltage channel identically zero)
        for j in range(4):
            basis[32 + j, :, n:] = self.leg[:, j:j + 1]

        self._basis_cache[key] = basis
        return basis

    def solve_one(self, op: int, source_bus: int, si: np.ndarray,
                  yv: np.ndarray, ya: np.ndarray) -> np.ndarray:
        """Fit 36 coeffs from sparse PMUs (yv, ya) and return (NT, 2*n) [dV, dA] playback trajectory."""
        basis = self.build_basis(op, source_bus)  # (36, NT, 2n)
        n = self.n
        # Extract whitened observation design matrix A (2*k*NT, 36)
        Av = basis[:, :, si] / SIGMA_V       # (36, NT, k)
        Aa = basis[:, :, n + si] / SIGMA_A   # (36, NT, k)
        A = np.concatenate([Av.reshape(36, -1), Aa.reshape(36, -1)], axis=1).T  # (2kT, 36)
        y = np.concatenate([(yv / SIGMA_V).ravel(), (ya / SIGMA_A).ravel()])
        # Ridge penalty on 32 dynamic coeffs (tiny penalty on 4 common-mode angle coeffs)
        R = np.diag([self.ridge] * 32 + [1e-4] * 4)
        theta = solve(A.T @ A + R, A.T @ y, assume_a='pos')
        pred = np.tensordot(theta, basis, axes=(0, 0))  # (NT, 2n)
        return pred


def solve_lse_graph(Lb: np.ndarray, si: np.ndarray, yv: np.ndarray, lam: float = 0.05) -> np.ndarray:
    """Frame-by-frame static electrical graph Laplacian interpolation (LSE-Graph)."""
    n = Lb.shape[0]
    P = np.zeros(n, dtype=float)
    P[si] = 1.0
    H = np.diag(P) + lam * (Lb + 1e-6 * np.eye(n))
    lu = lu_factor(H)
    RHS = np.zeros((n, yv.shape[0]), dtype=float)
    RHS[si, :] = yv.T
    return lu_solve(lu, RHS).T  # (NT, n)
