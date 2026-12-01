"""Multi-scale Kirchhoff posterior moments; no new-meter observations or target values."""
from pathlib import Path
import sys
HERE6=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE6.parent/'E4'))
from e4_fit import *
SCALES=(.01,.1,1.)

def augment_energy(c,p):
    ln=p['Z'][:,c['hidden']].reshape(-1,p['Z'].shape[-1])
    p['energy_gram']=ln.T@ln/len(ln)
    p['energy_variance']=float(np.sum(p['energy_gram']*p['cov']))
    return p

def error_energy(c,p,measurement):
    """Posterior-model mean squared error relative to original replay, not true error."""
    mu=measurement@p['J'].T;coef=measurement@c['J'].T
    energy=(np.einsum('bi,ij,bj->b',mu,p['energy_gram'],mu)
        -2*np.sum((mu@p['M'].T)*coef,axis=1)
        +np.einsum('bi,ij,bj->b',coef,c['W'],coef)+p['energy_variance'])
    if np.min(energy)<-1e-12:raise ArithmeticError('Negative posterior energy')
    return np.maximum(energy,0)

def multiscale_features(c,posteriors,measurement,adds):
    # Also accept a generator, so large grids need not retain all three bases at once.
    features=[];energies=[]
    for p in posteriors:
        features.append(predict_components(c,p,measurement,adds))
        energies.append(error_energy(c,p,measurement))
    return np.concatenate(features,axis=-1),np.stack(energies,axis=-1)

def single_energy_features(c,posteriors,measurement,adds):
    """Exactly the retained 15 inputs: candidate moments only at first scale.
    The other scales contribute record-level energies; their candidate moments were
    discarded by inputs6 during training and need not be formed during inference.
    """
    features=None;energies=[]
    for index,p in enumerate(posteriors):
        if index==0:features=predict_components(c,p,measurement,adds)
        energies.append(error_energy(c,p,measurement))
        del p
    if features is None:raise ValueError('At least one posterior is required')
    return features,np.stack(energies,axis=-1)

def posterior_general(c,S,k,scale):
    """Same GLS model as E3, with arbitrary original PMU count."""
    ns=len(c['basecols'])//2;tb=temporal(k)/(1+np.arange(k)**2)[None,:]**.5
    R=(np.einsum('tc,of->tofc',tb,S)*scale).reshape(NT,S.shape[0],-1)
    Z=np.concatenate([c['X'][:,:S.shape[0]],R],axis=2)
    sd=np.repeat([old.SIGMA_V,old.SIGMA_A],ns)
    O=(Z[:,c['basecols']]/sd[None,:,None]).reshape(-1,Z.shape[-1]);iv=tinv(O,2*ns)
    cov=cho_solve(cho_factor(O.T@iv+block_diag(wd.R,np.eye(R.shape[-1]))),np.eye(O.shape[1]))
    J=cov@iv.T;M=c['L'].T@Z[:,c['hidden']].reshape(-1,Z.shape[-1])/len(c['L'])
    return augment_energy(c,dict(Z=Z,J=J,cov=cov,M=M,MC=M@cov))

def main():
    baseline=read_npz(HERE4/'E4_development.npz');features=[];energies=[];basevars=[];sources=[];maxdiff=0.;at=0
    for dataset,st,data,count in dataset_plan():
        last=None
        for i in range(count):
            op=int(data['op'][i]);source=int(data['source_bus'][i]);key=(op,source)
            if key!=last:
                c,adds=get_context(st,op,source);S,_=spatial(st,op)
                ps=[posterior_general(c,S,8,scale) for scale in SCALES];last=key
            raw=old.channel_array(data,i)
            seed={'old':[20261129,2002,0,i],'E1':[20261129,4000,1,i],'E2':[20261129,2002,1,i],'E3primary':[20261129,3003,i]}[dataset]
            obs=e2.base_observe(c,raw[:,c['basecols']],seed);measurement=obs['yc'][None]+obs['z']
            f,energy=multiscale_features(c,ps,measurement,adds)
            error=float(np.max(abs(f[:,:,:8]-baseline['features'][at:at+NREPS])))
            maxdiff=max(maxdiff,error);assert error<1e-15,error
            features.append(f);energies.append(energy);basevars.extend([c['basevar']]*NREPS);sources.extend([source]*NREPS);at+=NREPS
            print('E6 features',dataset,i+1,'/',count,'base_match',error,flush=True)
    assert at==len(baseline['features']) and np.array_equal(sources,baseline['source'])
    np.savez_compressed(HERE6/'E6_features.npz',features=np.concatenate(features),energy=np.concatenate(energies),basevar=basevars)
    write_json(HERE6/'E6_feature_audit.json',dict(events=at//NREPS,records=at,scales=SCALES,first_scale_max_error=maxdiff,
        development_sha256=sha(HERE4/'E4_development.npz'),original_development_manifest_sha256=sha(HERE4/'E4_development_manifest.json'),
        features_sha256=sha(HERE6/'E6_features.npz'),new_confirmation_data_used=False,target_or_added_meter_reading_used_in_features=False))
if __name__=='__main__':main()
