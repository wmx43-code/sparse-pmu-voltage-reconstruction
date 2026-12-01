"""AC operating points and distinct physical weak events; no simulator data enter the public estimator."""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np

OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/"ieee_cases"
sys.path.insert(0,str(PREVIOUS))
from ieee_cases import MixedCase,PowerFlow

CACHE=OUT/"data"
SITES=[(39,33),(39,37),(118,31),(118,80)]
SCALES=(.5,.75,1.,1.5,2.,3.)
NMAX=1024
PHASES=8
SCHEDULES=("fixed","voltage","reactive","daily")


def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def schedule(name,phase):
    angle=2*np.pi*phase/PHASES
    span=.01 if name=="narrow" else .04
    v=1+(span*np.sin(angle) if name in ("daily","voltage","narrow") else 0.)
    q=.08*np.cos(angle) if name in ("daily","reactive","narrow") else 0.
    return v,q


def operating_point(base,bus,vc,qoffset):
    case=copy(base)
    k=base.ix[bus]
    target_vm=vc/abs(base.v0[k])
    pv=np.array(base.gen_buses)
    free=np.flatnonzero(base.bus[:,1]!=3)
    pq=np.flatnonzero(base.bus[:,1]==1)
    vm,va=abs(base.v0).copy(),np.angle(base.v0).copy()
    vm[pv]*=target_vm
    scheduled=base.v0*(base.y@base.v0).conj()
    for _ in range(20):
        v=vm*np.exp(1j*va)
        current=base.y@v
        s=v*current.conj()
        delta=s-scheduled
        mis=np.r_[delta.real[free],delta.imag[pq]]
        if max(abs(mis))<1e-10:
            break
        dang=1j*(np.diag(s)-v[:,None]*(base.y*v).conj())
        dvm=np.diag(v/vm*current.conj())+v[:,None]*(base.y*(v/vm)).conj()
        jac=np.block([[dang.real[np.ix_(free,free)],dvm.real[np.ix_(free,pq)]],
                      [dang.imag[np.ix_(pq,free)],dvm.imag[np.ix_(pq,pq)]]])
        step=np.linalg.solve(jac,-mis)
        va[free]+=step[:len(free)]
        vm[pq]+=step[len(free):]
    else:
        raise RuntimeError("Operating point failed to converge")
    case.v0=v
    case.load=base.load.copy()
    target_q=base.gen_s[k].imag+qoffset*base.rating[k]
    case.load[k]+=1j*(target_q-(s[k]+case.load[k]).imag)
    case.gen_s=s+case.load
    case.pf_error=max(abs(mis))
    return case


def events(count=NMAX,seed=8820631):
    rng=np.random.default_rng(seed)
    # Every eight records visit all working points. Severity and duration are independent of phase.
    u=rng.random((count,2))
    depth=.045+.05*u[:,0]
    hold=.35+.51*u[:,1]
    if seed==8820631:
        depth[0],hold[0]=.075,.65
    phases=np.concatenate([rng.permutation(8) for _ in range(count//8)])
    # The voltage-scored main record uses the central voltage reference at phase zero.
    j=np.flatnonzero(phases[:8]==0)[0]
    phases[0],phases[j]=int(phases[j]),int(phases[0])
    return depth,hold,phases


def path(key,schedule_name,scale):
    return CACHE/f"g{key[0]}b{key[1]}h{key[2]}_{schedule_name}_s{scale:g}.npz"


def make(job):
    g,b,h,name=job
    tag=next((t for t in ("_extra","_holdout") if name.endswith(t)),"")
    if tag:
        name=name.removesuffix(tag)
    base=PowerFlow(g)
    site=list(base.ids[base.targets]).index(b)
    depth,hold,phases=(events(3072,8820632) if tag=="_extra" else
                       events(4096,9841102) if tag=="_holdout" else events())
    scales=SCALES if name in ("fixed","daily") and not tag else (1.,)
    rows=[]
    for scale in scales:
        trace=np.empty((len(depth),2,401),np.float32)
        points=np.array([schedule(name,p) for p in phases]).round(10)
        peak,kcl,init,pf=0.,0.,0.,0.
        qcenters=np.zeros(len(depth))
        for vc,qo in np.unique(points,axis=0):
            case=operating_point(base,b,vc,qo)
            net=MixedCase(case,site)
            ids=np.flatnonzero((points[:,0]==vc)&(points[:,1]==qo))
            for block in np.array_split(ids, max(1,(len(ids)+127)//128)):
                tr,res,ip=net.simulate(np.c_[scale*depth[block],hold[block]],h,.005)
                tr[:,0]-=1.
                trace[block]=tr
                qcenters[block]=net.s0[0].imag
                peak=max(peak,ip)
                kcl=max(kcl,res)
            init=max(init,net.init_error)
            pf=max(pf,case.pf_error)
        fine=MixedCase(operating_point(base,b,*points[0]),site)
        tr,_,_=fine.simulate([[scale*depth[0],hold[0]]],h,.001)
        dv=float(max(abs(1.+trace[0,0].astype(float)-tr[0,0])))
        assert dv<3e-6
        np.savez_compressed(path((g,b,h),name+tag,scale),trace=trace)
        local=trace[:,0]-trace[:,0,:1]
        rows.append(dict(grid=g,bus=b,h=h,schedule=name,scale=scale,events=len(depth),
                         rms_local=float(np.sqrt(np.mean(local**2))),rms_peak=float(np.sqrt(np.mean(local.min(axis=1)**2))),
                         vc_min=float(points[:,0].min()),vc_max=float(points[:,0].max()),vc_sd=float(points[:,0].std()),
                         q_min=float(qcenters.min()),q_max=float(qcenters.max()),current_max=peak,
                         pf_mismatch=pf,kcl=kcl,init=init,main_step_check=dv))
    return rows


def make_main(job):
    g,b,h,name=job
    base=PowerFlow(g)
    site=list(base.ids[base.targets]).index(b)
    scales=SCALES if name in ("fixed","daily") else (1.,)
    out=np.empty((len(scales),8,2,401),np.float32)
    settings=np.array([schedule(name,p) for p in range(8)]).round(10)
    for vc,qo in np.unique(settings,axis=0):
        case=operating_point(base,b,vc,qo)
        system=MixedCase(case,site)
        tr,_,_=system.simulate([(.075*s,.65) for s in scales],h,.005)
        tr[:,0]-=1
        out[:,(settings==[vc,qo]).all(axis=1)]=tr[:,None,:,:]
    np.savez_compressed(CACHE/f"main_{g}_{b}_{h}_{name}.npz",trace=out)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--main-only",action="store_true")
    ap.add_argument("--extend",action="store_true")
    ap.add_argument("--holdout",action="store_true")
    a=ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    jobs=[(g,b,h,n) for n in ("daily","fixed","voltage","reactive","narrow") for g,b in SITES for h in (0,1)]
    if a.extend:
        jobs=[(g,b,h,n+"_extra") for n in ("daily","fixed") for g,b in SITES for h in (0,1)]
    if a.holdout:
        jobs=[(g,b,h,"daily_holdout") for g,b in SITES for h in (0,1)]
    with ProcessPoolExecutor(a.workers) as pool:
        if a.main_only:
            list(pool.map(make_main,jobs))
        else:
            rows=[]
            for block in pool.map(make,jobs):
                rows+=block
                write("independent_schedule_operating_points.csv" if a.holdout else "supplementary_operating_points.csv" if a.extend else "operating_points_table.csv",rows)
