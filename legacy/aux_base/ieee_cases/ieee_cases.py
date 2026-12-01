"""Positive-sequence, quasi-steady dynamic overlay on the two unmodified MATPOWER cases."""
import hashlib
import re
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
DIGESTS = {39: "440833f998d1d8768c620477dacb6afd4e03f25f394bb0d200524513ad3fdc3c",
           57: "2218325a6e8fe6c7b8b28202f523670459268075a6fd41b4959d66f17d47d28b",
           118: "bc2e6f22b4b9e776572885ee4b50e4f4ab2ee0c5577e9126e86d906f14c4b5f7"}


class PowerFlow:
    def __init__(self, size):
        self.size = size
        raw = (OUT/"data"/f"case{size}.m").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == DIGESTS[size]
        src = re.sub(r"%[^\n]*", "", raw.decode("ascii"))
        base = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)",src)[1])
        self.base = base

        def matrix(name):
            body = re.search(rf"mpc\.{name}\s*=\s*\[([^\]]*)\]", src)[1]
            return np.array([list(map(float,r.split())) for r in body.split(";") if r.strip()])

        bus, gen, branches = (matrix(s) for s in ("bus","gen","branch"))
        self.gen = gen = gen[gen[:,7]>0]
        self.bus = bus
        self.ids = bus[:,0].astype(int)
        ix = self.ix = {b:i for i,b in enumerate(self.ids)}
        y = np.zeros((size,size),complex)
        self.nbranches = 0
        for br in branches:
            if br[10] <= 0:
                continue
            i,j = ix[int(br[0])],ix[int(br[1])]
            ys = 1/complex(br[2],br[3])
            tap = (br[8] or 1)*np.exp(1j*np.deg2rad(br[9]))
            charged = ys+1j*br[4]/2
            y[i,i] += charged/abs(tap)**2
            y[j,j] += charged
            y[i,j] -= ys/np.conj(tap)
            y[j,i] -= ys/tap
            self.nbranches += 1
        self.y = y
        y[np.diag_indices(size)] += (bus[:,4]+1j*bus[:,5])/base
        self.load = (bus[:,2]+1j*bus[:,3])/base
        sched = -self.load.copy()
        vm,va = bus[:,7].copy(),np.deg2rad(bus[:,8])
        pg = np.zeros(size)
        pmax = np.zeros(size)
        for unit in gen:
            k = ix[int(unit[0])]
            sched[k] += complex(unit[1],unit[2])/base
            pg[k] += unit[1]/base
            pmax[k] += unit[8]/base
            vm[k] = unit[5]
        pq = np.flatnonzero(bus[:,1]==1)
        free = np.flatnonzero(bus[:,1]!=3)
        for it in range(20):
            v = vm*np.exp(1j*va)
            current = y@v
            injection = v*current.conj()
            mis = injection-sched
            mismatch = np.r_[mis.real[free],mis.imag[pq]]
            if max(abs(mismatch)) < 1e-10:
                break
            s_theta = 1j*(np.diag(injection)-v[:,None]*(y*v).conj())
            s_vm = np.diag((v/vm)*current.conj())+v[:,None]*(y*(v/vm)).conj()
            jac = np.block([[s_theta.real[np.ix_(free,free)],s_vm.real[np.ix_(free,pq)]],
                            [s_theta.imag[np.ix_(pq,free)],s_vm.imag[np.ix_(pq,pq)]]])
            step = np.linalg.solve(jac,-mismatch)
            va[free] += step[:len(free)]
            vm[pq] += step[len(free):]
        else:
            raise ValueError("AC power flow did not converge")
        self.v0 = v
        self.pf_error = max(abs(mismatch))
        self.gen_s = injection+self.load
        self.rating = np.maximum.reduce([np.ones(size),pmax,abs(self.gen_s)])
        self.gen_buses = sorted({ix[int(g[0])] for g in gen})
        self.eligible = [i for i in self.gen_buses if pg[i]>0 and bus[i,1]==2]
        self.targets = [self.eligible[k*(len(self.eligible)-1)//4] for k in (1,3)]


class MixedCase:
    def __init__(self, case, site):
        self.case = case
        target = self.target = case.targets[site]
        n = case.size
        sg = [i for i in case.eligible if i!=target][::2]
        ng = self.ng = len(sg)
        external = [k for k in case.gen_buses if k not in [target,*sg]]
        self.n_external = len(external)
        dyn = [target,*range(n,n+ng)]
        fixed = [*dyn,*external]
        passive = sorted(set(range(n+ng))-set(fixed))
        y = np.zeros((n+ng,n+ng),complex)
        y[:n,:n] = case.y
        y[np.arange(n),np.arange(n)] += case.load.conj()/abs(case.v0)**2
        vd = [case.v0[target]]
        for k,term in enumerate(sg):
            src = n+k
            zs = .25j/case.rating[term]
            y[src,src] += 1/zs
            y[term,term] += 1/zs
            y[src,term] -= 1/zs
            y[term,src] -= 1/zs
            i_g = np.conj(case.gen_s[term]/case.v0[term])
            vd.append(case.v0[term]+zs*i_g)
        self.yd = y[np.ix_(passive,passive)]
        self.yls = y[np.ix_(passive,fixed)]
        self.lv = -np.linalg.solve(self.yd,self.yls)
        reduced = y[np.ix_(fixed,fixed)] + y[np.ix_(fixed,passive)]@self.lv
        self.ydyn = reduced[:1+ng,:1+ng]
        self.vext = case.v0[external]
        self.forcing = reduced[:1+ng,1+ng:]@self.vext
        self.e0 = np.array(vd)
        self.rating = case.rating[[target,*sg]]
        i0 = self.ydyn@self.e0+self.forcing
        self.s0 = self.e0*i0.conj()/self.rating
        self.init_error = max(max(abs((self.lv@np.r_[self.e0,self.vext])-case.v0[passive])),
                              abs(self.s0[0]-case.gen_s[target]/self.rating[0]))
        assert self.init_error<1e-8
        self.efd = abs(self.e0[1:])+.90*self.s0[1:].imag/abs(self.e0[1:])
        hidden = np.random.default_rng([32911,n,int(case.ids[target])])
        self.tau = hidden.uniform(.13,.21)
        self.droop = hidden.uniform(.18,.26)

    def simulate(self, events, h, dt=.001, reference=None, tail_samples=0, *, voltage_filter=None, sample_dt=.005):
        """reference(t) is an optional known local voltage command increment, in pu."""
        depth,duration = np.array(events).T
        amp0 = abs(self.e0)
        state = np.tile(np.array([np.angle(self.e0),np.zeros_like(amp0),amp0]),(len(events),1,1))
        if voltage_filter is not None:
            if voltage_filter <= 0:
                raise ValueError("The denominator filter time constant must be positive.")
            state = np.concatenate((state, state[:, 2:3].copy()), axis=1)
        stride=round(sample_dt/dt)
        if stride < 1 or not np.isclose(stride*dt,sample_dt) or not np.isclose(round(2/sample_dt)*sample_dt,2.):
            raise ValueError("The output spacing must divide two seconds and be a multiple of the simulation step.")
        outputs = round(2/sample_dt)+1+tail_samples
        trace = np.empty((len(events),2,outputs))
        worst_kcl = peak_current = 0.
        m = np.r_[.018, np.full(self.ng,.028)]
        d = np.r_[.16, np.full(self.ng,.18)]

        def power(t,x,check=False):
            down = np.clip((t-.5)/.06,0,1)
            up = np.clip((t-.56-duration)/.06,0,1)
            scale = 1-depth*(down**2*(3-2*down)-up**2*(3-2*up))
            vd = x[:,2]*np.exp(1j*x[:,0])
            current = vd@self.ydyn.T + scale[:,None]*self.forcing
            kcl = 0.
            if check:
                fs = np.column_stack([vd,scale[:,None]*self.vext])
                vl = fs@self.lv.T
                kcl = np.max(abs(vl@self.yd.T+fs@self.yls.T))
            return vd*current.conj()/self.rating, kcl, abs(current[:,0])/self.rating[0]

        def rhs(t,x):
            s,_,_ = power(t,x)
            amp = x[:,2]
            da = np.empty_like(amp)
            denominator = amp[:,0] if voltage_filter is None else x[:,3,0]
            da[:,0] = (amp0[0]-amp[:,0]+self.droop*(self.s0[0].imag-s[:,0].imag)/denominator**h)/self.tau
            if reference is not None:
                da[:,0] += reference(t)/self.tau
            da[:,1:] = (self.efd-amp[:,1:]-.90*s[:,1:].imag/amp[:,1:])/3.
            acc = (self.s0.real-s.real-d*x[:,1])/m
            rates = [x[:,1],acc,da]
            if voltage_filter is not None:
                rates.append((amp-x[:,3])/voltage_filter)
            return np.stack(rates,axis=1)

        assert np.max(abs(rhs(.4,state)))<1e-9
        final_step=(outputs-1)*stride
        for k in range(final_step+1):
            t = .4+k*dt
            if k%stride==0:
                s,res,ip = power(t,state,k%(50*stride)==0)
                trace[:,0,k//stride] = state[:,2,0]
                trace[:,1,k//stride] = s[:,0].imag
                worst_kcl = max(worst_kcl,res)
                peak_current = max(peak_current,max(ip))
            if k<final_step:
                k1=rhs(t,state)
                k2=rhs(t+dt/2,state+dt*k1/2)
                k3=rhs(t+dt/2,state+dt*k2/2)
                k4=rhs(t+dt,state+dt*k3)
                state += dt*(k1+2*k2+2*k3+k4)/6
        assert np.isfinite(trace).all() and worst_kcl<1e-9 and trace[:,0].min()>0
        return trace,worst_kcl,peak_current
