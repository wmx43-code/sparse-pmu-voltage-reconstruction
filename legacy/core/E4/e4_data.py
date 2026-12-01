"""Expanded development only, with no meter-ID features or per-meter fit."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'E3'))
from e3_model import *
from e2_data import score_event
import json
HERE4=ROOT

def original_features(c,obs):
    a=obs['features'].copy();a[:,0]/=max(c['basevar'],1e-15)
    return a

def dataset_plan():
    E1=ROOT.parent/'E1';E2=ROOT.parent/'E2';E3=ROOT.parent/'E3'
    st,olddata=old.old_data()
    return [('old',st,olddata,32),('E1',read_npz(E1/'E1_new_static.npz'),read_npz(E1/'E1_new_events.npz'),72),
        ('E2',read_npz(E2/'E2_new_static.npz'),read_npz(E2/'E2_new_events.npz'),72),
        ('E3primary',read_npz(E3/'E3_new_static.npz'),read_npz(E3/'E3_new_events.npz'),72)]

def main():
    feats=[];targets=[];evfeats=[];source=[];schedule=[];eid=[];base=[];meta=[];known=[]
    for dataset,st,data,count in dataset_plan():
        last=None
        for i in range(count):
            op=int(data['op'][i]);s=int(data['source_bus'][i]);key=(op,s)
            if key!=last:
                c,adds=get_context(st,op,s);S,_=spatial(st,op);p=prepare_posterior(c,S,8,.01);last=key
            raw=old.channel_array(data,i)
            seed={'old':[20261129,2002,0,i],'E1':[20261129,4000,1,i],'E2':[20261129,2002,1,i],'E3primary':[20261129,3003,i]}[dataset]
            obs=e2.base_observe(c,raw[:,c['basecols']],seed)
            f=predict_components(c,p,obs['yc'][None]+obs['z'],adds)
            truth=diff(data['V'][i][:,c['hidden']]).ravel();bh,nn,b,err=score_event(c,obs,raw,truth,adds)
            feats.append(f);targets.append(bh);evfeats.append(original_features(c,obs));base.append(b)
            source.extend([s]*NREPS);schedule.extend([dataset+'_'+str(op)]*NREPS);eid.extend([len(meta)]*NREPS)
            meta.append(dict(dataset=dataset,event=i,source=s,op=op))
            print('develop data',dataset,i+1,'/',count,flush=True)
        known.extend([dict(dataset=dataset,source=int(s)) for s in np.unique(data['source_bus'][:count])])
    np.savez_compressed(ROOT/'E4_development.npz',features=np.concatenate(feats),target=np.concatenate(targets),event_features=np.concatenate(evfeats),
        source=source,schedule=np.array(schedule),event=eid,base_mse=np.concatenate(base))
    write_json(ROOT/'E4_development_manifest.json',dict(events=len(meta),records=len(source),noise_repeats=NREPS,event_manifest=meta,
        source_union=sorted(set(source)),previous_confirmations_reclassified_as_development=['E1','E2','E3primary'],E3_broad_excluded=True))
if __name__=='__main__':main()
