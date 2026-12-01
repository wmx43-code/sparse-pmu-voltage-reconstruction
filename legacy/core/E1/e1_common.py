"""Frozen whole-window, all-meter E1 experiment. Gains are MSE reductions."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
RUNTIME=PROJECT.parent/"tmp/review4/runtime"
sys.path.insert(0,str(RUNTIME))
sys.path.insert(0,str(PROJECT/"aux_window/recompute"))
sys.path.insert(0,str(PROJECT/"aux_mixed/recompute"))
import numpy as np
from scipy.linalg import cho_factor,cho_solve
import window_dictionary as wd
import mixed_andes_data as md
from reconstruct import kernel

ARCHIVE=PROJECT/"aux_mixed/recompute"
OLD_W=PROJECT/"aux_base/sparse_pmu/review/andes_bus_steps.npz"
OLD_Q=PROJECT/"aux_channel/recompute/transport_old_q.npz"
PRE,NT=48,128
SOURCES=(2,6,12,20,30,31,32,33,35,37,38,39)
EVENTS=(("hold",.30),("pulse",.65),("pulse",1.10))
SHIFT={30:.30,32:-.22,35:.08,38:-.16}
TOL=1e-12
SIGMA_V,SIGMA_A,SIGMA_I=.010,.003,.010
Q_LEVELS=(.050,.010)
MAPPINGS=("terminal","net_as_terminal")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_npz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def write_csv(path,rs):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def write_json(path,d):
    Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def configure_generation():
    md.MW_SHIFT[39]=SHIFT.copy()
    md.ON,md.OFF=1.19,1.83

def job_list():
    return [(39,op,b,"E1_new_dispatch",k,kind,g) for op in (0,1) for b in SOURCES for k,(kind,g) in enumerate(EVENTS)]

def diff(a):
    return a[PRE:]-a[:PRE].mean(axis=0)

def prepare(st,op):
    grid,oi=wd.operating_grid(st,op)
    A,B,C,D=grid.tangent(coupled=True)
    def complex_rows(M):
        return grid.v0[:,None]*(M[:grid.n]/abs(grid.v0[:,None])+1j*M[grid.n:])
    Cv,Dv=complex_rows(C),complex_rows(D)
    Cq,Dq=[],[]
    for dev,i in enumerate(grid.gen):
        internal=np.zeros(C.shape[1],complex)
        dyn=np.flatnonzero(grid.dyn==dev)
        if len(dyn):
            j=int(dyn[0])
            internal[j]=1j*grid.e0[dev]
            internal[2*grid.ng+j]=grid.e0[dev]/abs(grid.e0[dev])
        yg=grid.yg[dev];ig=yg*(grid.e0[dev]-grid.v0[i])
        Cq.append((Cv[i]*ig.conj()+grid.v0[i]*(yg*(internal-Cv[i])).conj()).imag)
        Dq.append((Dv[i]*ig.conj()+grid.v0[i]*(-yg*Dv[i]).conj()).imag)
    fr=np.array([wd._bus(grid,x) for x in st["edge_from"]])
    to=np.array([wd._bus(grid,x) for x in st["edge_to"]])
    Ci=st["Yff"][:,None]*Cv[fr]+st["Yft"][:,None]*Cv[to]
    Di=st["Yff"][:,None]*Dv[fr]+st["Yft"][:,None]*Dv[to]
    i0=st["Yff"]*grid.v0[fr]+st["Yft"]*grid.v0[to]
    Y=st["Ybus_line"];in0=Y@grid.v0
    Cn=(Cv*in0.conj()[:,None]+grid.v0[:,None]*(Y@Cv).conj()).imag[grid.gen]
    Dn=(Dv*in0.conj()[:,None]+grid.v0[:,None]*(Y@Dv).conj()).imag[grid.gen]
    Ce=np.concatenate([C,np.array(Cq),Ci.real,Ci.imag,Cn])
    De=np.concatenate([D,np.array(Dq),Di.real,Di.imag,Dn])
    extended=kernel(wd._Outputs((A,B,Ce,De)),True)
    return grid,extended,i0,(Ce,De),oi

def dictionary(prepared,source,st):
    grid,k,i0,_,_=prepared
    X=wd._shifted(grid,source,k)
    n,ng,ne=grid.n,len(grid.gen),len(i0)
    X[:,n:2*n,32:]=wd.PHASE[:,None,:]
    X[:,2*n+ng:2*n+ng+ne,32:]=-i0.imag[None,:,None]*wd.PHASE[:,None,:]
    X[:,2*n+ng+ne:2*n+ng+2*ne,32:]=i0.real[None,:,None]*wd.PHASE[:,None,:]
    s=np.array([wd._bus(grid,b) for b in wd.PMU])
    u=np.setdiff1d(np.arange(n),s)
    specs=[]
    for j in u:specs.append((f"V{grid.ids[j]}","V",[j,n+j],[j,n+j]))
    for j,(a,b) in enumerate(zip(st["edge_from"],st["edge_to"])):
        lab=f"I{a}-{b}"
        if np.sum((st["edge_from"]==a)&(st["edge_to"]==b))>1:lab+="@"+str(st["edge_ids"][j])
        cols=[2*n+ng+j,2*n+ng+ne+j]
        specs.append((lab,"I",cols,cols))
    for j,b in enumerate(st["gen_bus"]):specs.append((f"Q{b}","Q",[2*n+j],[2*n+ng+2*ne+j]))
    assert len(specs)==85 and len(u)==29
    return X,np.r_[s,n+s],u,specs

def channel_array(data,event):
    V=data["V"][event];theta=np.unwrap(data["theta"][event],axis=0)
    I=data["I_from"][event];Q=data["Qg"][event]
    # Last net columns are only used in dictionary diagnostics. Measurements always use terminal Q.
    return np.column_stack((V,theta,Q,I.real,I.imag))

def old_data():
    w,q=read_npz(OLD_W),read_npz(OLD_Q)
    st=read_npz(ARCHIVE/"mixed_static_old39.npz")
    assert sha(OLD_W)=="10ba15d2677369e58195be085bf7a766a7a2fb331a9483c590ba8900d38174ca"
    assert str(q["archive_sha256"])==sha(OLD_W)
    np.testing.assert_array_equal(w["bus"],q["bus"])
    V,th=w["wave"][:,:,:39],w["wave"][:,:,39:]
    ph=V*np.exp(1j*th)
    fr=np.array([list(st["bus_ids"]).index(b) for b in st["edge_from"]])
    to=np.array([list(st["bus_ids"]).index(b) for b in st["edge_to"]])
    I=st["Yff"]*ph[:,:,fr]+st["Yft"]*ph[:,:,to]
    data=dict(V=V,theta=th,Qg=q["qe"],I_from=I,source_bus=w["bus"],op=np.full(len(V),-1),
              event_id=np.array([f"old_{i}" for i in range(len(V))]))
    return st,data

def sigmas(kind,qsd):
    return {"V":[SIGMA_V,SIGMA_A],"I":[SIGMA_I,SIGMA_I],"Q":[qsd]}[kind]

def noise_cov(J,channels):
    Jt=J.reshape(36,NT,channels)
    summ=Jt.sum(axis=1)
    return J@J.T+summ@summ.T/PRE

def fit_base(X,base,u):
    A=(X[:,base]/np.repeat([SIGMA_V,SIGMA_A],10)[None,:,None]).reshape(-1,36)
    P=A.T@A+wd.R
    cov=cho_solve(cho_factor(P),np.eye(36))
    J=cov@A.T
    L=X[:,u].reshape(-1,36)
    W=L.T@L/len(L)
    return A,cov,J,L,W

def candidate(base,X,columns,sd):
    A,cov,J,L,W=base
    H=(X[:,columns]/np.asarray(sd)[None,:,None]).reshape(-1,36)
    P=A.T@A+H.T@H+wd.R
    post=cho_solve(cho_factor(P),np.eye(36))
    # Keep PMU and added-channel blocks separate to avoid changing their noise identity.
    Jbase=post@A.T;Jextra=post@H.T
    covnoise=noise_cov(Jbase,20)+noise_cov(Jextra,len(sd))
    nominal=float(np.sum(W*(cov-post)))
    var=float(np.sum(W*covnoise))
    res=np.linalg.norm(P@post-np.eye(36),ord=np.inf)
    return Jbase,Jextra,var,nominal,res

def lock_check():
    lock=json.loads((HERE/"E1_lock.json").read_text(encoding="utf-8"))
    for name,digest in lock["locked_files"].items():
        if sha(HERE/name)!=digest:raise RuntimeError(f"Locked file changed: {name}")
    for path,digest in lock["external_inputs"].items():
        if sha(path)!=digest:raise RuntimeError(f"Source changed: {path}")
    return lock
