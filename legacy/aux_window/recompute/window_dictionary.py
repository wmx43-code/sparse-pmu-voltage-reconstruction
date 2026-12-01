"""Paper-2 known-source dictionary with device-terminal Q31 and sending I31->6.

No target event trajectories are read. Channel order is in each return value.
All design/output maps are unwhitened physical perturbations on the system base.
"""
from functools import lru_cache
from os import PathLike
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/"aux_base/reconstruction"))
from physics import Grid, NT, PRE, DT
from reconstruct import kernel

PMU=np.array([16,38,39,12,37,31,36,32,30,34])
METER=31
NEIGHBOR=6
PHASE=np.polynomial.legendre.legvander(np.linspace(-1,1,NT),3)
Dt=np.diff(np.eye(16),axis=0)
R=np.zeros((36,36))
R[:32,:32]=np.kron(np.eye(2),.35*np.eye(16)+5*Dt.T@Dt)
R[32:,32:]=1.e-6*np.eye(4)


@lru_cache(maxsize=1)
def _paper_grid():
    return Grid(39)


def _bus(grid,number):
    matches=np.flatnonzero(grid.ids==number)
    if len(matches)!=1: raise ValueError(f"Missing or duplicate physical bus {number}")
    return int(matches[0])


def operating_grid(st,op):
    """Reload the public steady state; keep the published paper-2 nominal device surrogate."""
    if not np.array_equal(st["pmu"],PMU):raise ValueError("Unexpected PMU configuration")
    paper=_paper_grid()
    pgen=paper.ids[paper.gen]
    if not np.array_equal(st["gen_bus"],pgen):raise ValueError("Unexpected generator ordering")
    ix=np.flatnonzero(st["op_ids"]==op)
    if len(ix)!=1:raise ValueError(f"Public operating point {op} absent")
    o=int(ix[0])
    paper_ref=np.setdiff1d(pgen,paper.ids[paper.bus_dyn])
    if len(paper_ref)!=1:raise ValueError("Expected one fixed internal phase reference")
    grid=Grid.from_network(bus_ids=st["bus_ids"],ybus=st["Ybus"],voltage=st["V0"][o]*np.exp(1j*st["theta0"][o]),
          load_power=st["Pload0"][o]+1j*st["Qload0"][o],generator_ids=pgen,
          generator_power=st["Pg0"][o]+1j*st["Qg0"][o],ratings=.25*abs(paper.yg),
          reference_id=int(paper_ref[0]),gfm_ids=paper.ids[paper.bus_dyn][paper.gfm],reactance=.25)
    return grid,o


def port_rows(grid,st):
    """Differentiate the terminal power and both coordinates of the branch current.

    Return (C_extra, D_extra, I0, edge_index, network end, generator index).
    Positive generator output is power delivered by the device to the bus.
    """
    _,_,C,D=grid.tangent(coupled=True)
    n=grid.n
    def complex_voltage(matrix):
        return grid.v0[:,None]*(matrix[:n]/abs(grid.v0[:,None])+1j*matrix[n:])
    Cv=complex_voltage(C);Dv=complex_voltage(D)
    i,j=_bus(grid,METER),_bus(grid,NEIGHBOR)
    dev=np.flatnonzero(grid.gen==i)
    if len(dev)!=1:raise ValueError("Expected one generator at bus 31")
    dev=int(dev[0]); dev_dyn=np.flatnonzero(grid.dyn==dev)
    d_internal=np.zeros(C.shape[1],dtype=complex)
    if len(dev_dyn):
        h=int(dev_dyn[0])
        d_internal[h]=1j*grid.e0[dev]; d_internal[2*grid.ng+h]=grid.e0[dev]/abs(grid.e0[dev])
    yg=grid.yg[dev]
    ig0=yg*(grid.e0[dev]-grid.v0[i])
    Cq=(Cv[i]*ig0.conj()+grid.v0[i]*(yg*(d_internal-Cv[i])).conj()).imag
    Dq=(Dv[i]*ig0.conj()+grid.v0[i]*(-yg*Dv[i]).conj()).imag
    forward=(st["edge_from"]==METER)&(st["edge_to"]==NEIGHBOR)
    reverse=(st["edge_from"]==NEIGHBOR)&(st["edge_to"]==METER)
    hit=np.flatnonzero(forward|reverse)
    if len(hit)!=1: raise ValueError("Expected a unique 31-6 transformer")
    e=int(hit[0])
    if forward[e]:
        c1,c2=st["Yff"][e],st["Yft"][e];end="from"
    else:
        c1,c2=st["Ytt"][e],st["Ytf"][e];end="to"
    I0=c1*grid.v0[i]+c2*grid.v0[j]
    ci=c1*Cv[i]+c2*Cv[j]
    di=c1*Dv[i]+c2*Dv[j]
    return np.stack((Cq,ci.real,ci.imag)),np.stack((Dq,di.real,di.imag)),I0,e,end,dev


class _Outputs:
    """Present additional outputs to the exact published triangle/RK4 kernel."""
    def __init__(self,mats):self.mats=mats
    def tangent(self,coupled=True):
        if not coupled:raise ValueError("The known-source coupled arm is required")
        return self.mats


def _prepare(static,op):
    grid,idx=operating_grid(static,op)
    A,B,_,_=grid.tangent(coupled=True)
    Ce,De,i0,line,side,gen=port_rows(grid,static)
    if not np.isclose(i0,static["I_from0" if side=="from" else "I_to0"][idx,line],atol=1e-10):
        raise ArithmeticError("Current baseline differs from the public steady state")
    k=kernel(grid,coupled=True)
    extra=kernel(_Outputs((A,B,Ce,De)),coupled=True)
    return grid,k,extra,i0,line,side,gen


@lru_cache(maxsize=4)
def _cached(path,op):
    with np.load(path,allow_pickle=False) as data:
        return _prepare(data,op)


def _shifted(grid,source,k):
    idx=_bus(grid,source)
    scale=.04/abs(grid.z[idx,idx]*grid.v0[idx])
    design=np.zeros((NT,k.shape[1],36))
    for part in range(2):
        for a,delay in enumerate(range(0,NT,8)):
            design[delay:,:,16*part+a]=k[:NT-delay,:,part*grid.n+idx].astype(np.float64)*scale
    return design


def _base(grid,source,k):
    X=_shifted(grid,source,k)
    sensor=np.array([_bus(grid,b) for b in PMU])
    hidden=np.setdiff1d(np.arange(grid.n),sensor)
    X0=X[:,np.r_[sensor,grid.n+sensor]].copy()
    X0[:,len(sensor):,32:]=PHASE[:,None,:]
    return dict(X0=X0,L=X[:,hidden].copy(),R=R.copy(),pmu_bus=PMU.copy(),hidden_bus=grid.ids[hidden].copy(),
                pmu_index=sensor,hidden_index=hidden,source_bus=int(source),
                t=DT*np.arange(NT),t_record=DT*(PRE+np.arange(NT)))


def build_dictionary(static_path_or_mapping,op,source_bus):
    """Return X0[128,20,36], XQ[128,1,36], XI[128,2,36], L[128,29,36] and R[36,36].

    X0 stores all PMU magnitudes then all PMU angles in PMU order. XI uses real,
    imaginary in the common phasor frame. Each measured component subtracts its own
    48-pre-frame baseline. L is the hidden magnitude perturbation sorted by ID.
    """
    if isinstance(static_path_or_mapping,(str,PathLike)):
        prepared=_cached(str(Path(static_path_or_mapping).resolve()),int(op))
    else:
        prepared=_prepare(static_path_or_mapping,int(op))
    grid,k,extra,i0,line,side,gen=prepared
    out=_base(grid,source_bus,k)
    extra_basis=_shifted(grid,source_bus,extra)
    extra_basis[:,1,32:]=-i0.imag*PHASE
    extra_basis[:,2,32:]= i0.real*PHASE
    out.update(XQ=extra_basis[:,:1].copy(),XI=extra_basis[:,1:].copy(),I0=i0,
               edge_index=line,gen_index=gen,current_end=side)
    return out


@lru_cache(maxsize=1)
def _original_kernel():
    return kernel(_paper_grid(),coupled=True)


def original_voltage_dictionary(source_bus):
    """Original paper-2 MATPOWER nominal known-source arm for regression on its archived 72."""
    return _base(_paper_grid(),source_bus,_original_kernel())

