"""Synthetic invariant/contract tests; no grid accuracy metrics or parameter fitting."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t5_port_templates as p


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'unit_run_001')
    args=ap.parse_args(); out=args.out.resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise ValueError('Only new T5 subdirectory allowed')
    out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng([20261201,205,771])
    worst=dict(transfer=0.,kkt=0.,firm=0.,gap_bound=0.,gfl_gauge=0.,gfm_gauge=0.,fisher=0.)
    for _ in range(1000):
        a1,a0=rng.uniform(.1,3,2); b10,b11,b12,ba1,ba2=rng.normal(size=5)
        A,B,C,D=p.legacy_channel_matrices(a1,a0,b10,b11,b12,ba1,ba2)
        s=complex(rng.uniform(.2,3),rng.uniform(.2,4))
        direct=np.array([(b12*s*s+b11*s+b10)/(s*s+a1*s+a0),
                         (ba2*s*s+ba1*s)/(s*s+a1*s+a0)])
        actual=(C@np.linalg.solve(s*np.eye(2)-A,B)+D)[0]
        worst['transfer']=max(worst['transfer'],float(np.max(np.abs(actual-direct))))
        a,b=rng.normal(size=(2,2))*3; radius=rng.uniform(.1,3.)
        pa,pb=p.project_circle(a,radius),p.project_circle(b,radius)
        multiplier=max(0.,np.linalg.norm(a)/radius-1)
        worst['kkt']=max(worst['kkt'],float(np.linalg.norm(pa-a+multiplier*pa)))
        worst['firm']=max(worst['firm'],float((pa-pb)@(pa-pb)-(pa-pb)@(a-b)))
        feasible=p.project_circle(rng.normal(size=2),radius)*rng.uniform(0,1)
        gap=p.normal_cone_gap(a,feasible,radius)
        dist2=float((feasible-pa)@(feasible-pa))
        worst['gap_bound']=max(worst['gap_bound'],dist2-gap)
        assert abs(p.normal_cone_gap(a,pa,radius)) < 1e-10
        angle=rng.uniform(-3,3); rotation=np.exp(1j*angle)
        voltage=rng.uniform(.2,1.3)*np.exp(1j*rng.uniform(-1,1))
        x=np.r_[rng.normal(size=2)*.3,rng.uniform(-1,1),rng.normal()*.01]
        for arm in ('implicit','limit','pll_limit'):
            dx,i,_=p.gfl_rhs(x,voltage,.6,.1,arm=arm)
            xr=x.copy(); xr[2]+=angle
            dxr,ir,_=p.gfl_rhs(xr,voltage*rotation,.6,.1,arm=arm)
            worst['gfl_gauge']=max(worst['gfl_gauge'],float(np.linalg.norm(dx-dxr)),abs(ir-i*rotation))
        xg=np.array([rng.uniform(-1,1),rng.normal()*.01,rng.uniform(.5,1.2)])
        dxg,ig=p.gfm_rhs(xg,voltage,.7,.1,1.,current_limit=True)
        xgr=xg.copy();xgr[0]+=angle
        dxgr,igr=p.gfm_rhs(xgr,voltage*rotation,.7,.1,1.,current_limit=True)
        worst['gfm_gauge']=max(worst['gfm_gauge'],float(np.linalg.norm(dxg-dxgr)),abs(igr-ig*rotation))
        J=rng.normal(size=(18,4));N=rng.normal(size=(18,2));sd=rng.uniform(.5,2,18)
        ans=p.effective_information(J,N,sd); JW=J/sd[:,None];NW=N/sd[:,None]
        schur=JW.T@JW-JW.T@NW@np.linalg.solve(NW.T@NW,NW.T@JW)
        worst['fisher']=max(worst['fisher'],float(np.linalg.norm(ans['F']-schur)))
    sentinel=object(); calls=[]
    def old(*args,**kwargs): calls.append(('old',args,kwargs));return sentinel
    def new(*args,**kwargs): raise AssertionError('IBR branch must not execute on pure SG')
    assert p.route_by_type(['SG','SG'],old,new,17,flag=True) is sentinel
    assert calls == [('old',(17,),{'flag':True})]
    invalid_types_rejected=False
    try:p.route_by_type(['unknown'],old,new)
    except ValueError:invalid_types_rejected=True
    assert invalid_types_rejected
    J=np.column_stack([np.arange(6),np.arange(6)])
    assert p.effective_information(J)['rank']==1
    J=np.column_stack([np.arange(6),np.ones(6)])
    assert p.effective_information(J,np.ones((6,1)))['rank']==1
    assert max(worst.values())<1e-9,worst
    results={'status':'PASS','random_trials':1000,'max_residuals':worst,
             'SG_callback_exact_object_and_arguments':True,'unknown_type_rejected':True,
             'Fisher_rank_deficiency_detected':True,
             'scope':'synthetic algebra/route contracts only; NOT actual 39/118 regression or IBR accuracy validation'}
    (out/'unit_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
