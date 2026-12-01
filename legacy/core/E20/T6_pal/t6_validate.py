"""Auditable acceptance, no parameter changes. --preflight uses synthetic data only."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t6_common import *
from t6_score import paired,dependencies_ok
from t6_pal import CONFIGS
import argparse,csv

def preflight():
    for p in OUT.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    n=12;src=np.arange(n)
    for scale in (1.,1e-8,1e-20):
        a=np.zeros(n);b=np.full(n,scale)
        assert paired(a,a,src)['p_one_sided']==1.
        assert paired(a,b,src)['p_one_sided']==1/2**n
        assert paired(b,a,src)['p_one_sided']==1.
    print('preflight: code syntax and sign-flip boundaries passed',flush=True)

def validate():
    preflight()
    lock=readj(OUT/'T6_frozen_config.json');sc=readj(OUT/'score_complete.json')
    assert sc['freeze_sha']==sha(OUT/'T6_frozen_config.json')
    for name,h in lock['commits'].items():assert sha(OUT/name)==h
    for name,h in lock['code_sha'].items():assert sha(OUT/name)==h
    checks=[]
    for cohort in lock['cohorts']:
        for n in (14,39,118):
            comp=readj(OUT/f'{cohort}_complete_{n}.json')
            st,d=load(cohort,n);ff,mp=folds(n,d)
            with np.load(OUT/f'{cohort}_predictions_{n}.npz') as z:pred={k:z[k] for k in z.files}
            with np.load(OUT/f'{cohort}_loo_{n}.npz') as z:loo={k:z[k] for k in z.files}
            ne=len(d['op']);assert comp['events']==ne;assert comp['replicas']==4
            assert all(x.shape==(ne,4,NT,n) and np.isfinite(x).all() for x in pred.values())
            assert all(x.shape==(ne,3) and np.isfinite(x).all() for x in loo.values())
            ns=len(st['pmu']);assert comp['holds']==(list(range(ns)) if ns<=10 else np.rint(np.linspace(0,ns-1,10)).astype(int).tolist())
            assert len(comp['diagnostics'])==2*ne
            for choice in comp['choices']:
                fold=choice['fold'];tr=choice['train_events'];te=choice['heldout_events']
                assert set(map(int,d['source_bus'][tr])).isdisjoint(set(map(int,d['source_bus'][te])))
                assert list(np.flatnonzero(ff==fold))==te
                cfg=tuple(choice['selected'])
                if cohort=='D_deep':
                    r4=readj(OUT/f'R4_complete_{n}.json')['choices'][fold]
                    assert choice['selected']==r4['selected'];assert choice['inner_scores'] is None
                else:
                    vals=[choice['inner_scores'][str(x)] for x in CONFIGS]
                    assert cfg==CONFIGS[min(range(len(CONFIGS)),key=lambda j:(vals[j],j))]
                for model,key in [('N01-PAL','selected'),('N01-PAL-R4-fixed','R4_fixed')]:
                    if choice[key][0]==0:
                        assert np.array_equal(pred[model][te],pred['BB-PMU'][te])
                        assert np.allclose(loo[model][te],loo['BB-PMU'][te],rtol=1e-10,atol=1e-15)
            active=[x for x in comp['diagnostics'] if not x['off'] and not x['fallback']]
            assert all(x['kcl_max']<1e-7 for x in active)
            assert all(x['hidden_nullity']==x['nullity']-x['observable_rank'] for x in active)
            checks.append(dict(cohort=cohort,grid=n,events=ne,holds=len(comp['holds']),replicas=4,active=len(active),fallbacks=len(comp['fallbacks']),source_isolated=True,selected_visible_only=True,off_exact=True))
    integrity=dependencies_ok()
    report=OUT/'T6_pal.md';assert report.exists()
    save('T6_acceptance.json',dict(passed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),freeze_sha=sc['freeze_sha'],checks=checks,old_integrity=integrity,report_sha=sha(report)))
    log('all T6 acceptance checks passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args();preflight() if a.preflight else validate()
