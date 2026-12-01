"""Noise-averaged event-risk estimate from a public physical response proxy.
An analytic noise correction is not a posterior conditional-risk guarantee.
"""
from port_risk import *
sys.path.insert(0,str(RISK11.parent/'E8'))
import e8_features as ef

def coefficients(c,p,measurement,adds,noise=None):
    f=predict_components(c,p,measurement,adds)
    nn=ef.moment_noise(c,p,adds) if noise is None else noise
    B=f[:,:,0]-nn[None,:,0]+f[:,:,5]
    H=f[:,:,2]-nn[None,:,1]+f[:,:,6]
    gain=2*B-H
    # Optimize the estimated quadratic on [0,1], including indefinite estimates.
    alpha=np.divide(B,H,out=np.zeros_like(B),where=H>0).clip(0,1)
    alpha=np.where(H>0,alpha,(gain>0).astype(float))
    return dict(gain=gain,B=B,H=H,alpha=alpha)

def main():
    st,data=old.old_data();d,err=public_descriptor(st,-1);configs=[(w,l) for w in (8,4) for l in (1.,10.,100.)]
    pred={k:[] for k in configs};post={k:[] for k in configs};actual=read_npz(RISK11/'E11_old32_predictions.npz')['exact_gain'];last=None
    for i,source in enumerate(data['source_bus']):
        source=int(source)
        if source!=last:
            c,adds=context(st,-1,source);ps={};ns={}
            for width in (8,4):
                Z,R,_=response_design(c,st,-1,source,d,width=width)
                for lam in (1.,10.,100.):
                    p=conditional_posterior(c,Z,R,lam);ps[(width,lam)]=p;ns[(width,lam)]=ef.moment_noise(c,p,adds)
            last=source
        raw=old.channel_array(data,i);obs=observe(c,raw[:,c['basecols']],[20261129,2002,0,i]);meas=obs['yc'][None]+obs['z']
        for cfg,p in ps.items():
            pred[cfg].append(coefficients(c,p,meas,adds,ns[cfg])['gain']);post[cfg].append(predict(c,p,meas,adds)['gain'])
        print('Noise corrected old',i+1,flush=True)
    rows=[];cat=specs_for(c)
    for method,all_values in [('noise_corrected',pred),('posterior',post)]:
        for (width,lam),vals in all_values.items():
            vv=np.array(vals)
            for kind,q in [('V',.05),('I',.05),('Q',.05),('Q',.01)]:
                ix=[j for j,r in enumerate(cat) if r[1]==kind and r[2]==q];p=vv[:,:,ix].mean((0,1));a=actual[:,ix].mean(0)
                acc=float(np.mean(np.sign(p)==np.sign(a)));rho=float(spearmanr(p,a).statistic)
                rows.append(dict(method=method,width=width,prior_multiplier=lam,kind=kind,q_sigma=q,sign_accuracy=acc,spearman=rho,passes=acc>=.8 and rho>=.5,
                    normalized_mse=float(np.mean((p-a)**2)/np.mean(a**2))))
    write_csv(RISK11/'E11_old32_noise_corrected_metrics.csv',rows)
    np.savez_compressed(RISK11/'E11_old32_noise_corrected_predictions.npz',**{f'{m}_{i}':np.array(v) for m,z in [('nu',pred),('bayes',post)] for i,v in enumerate(z.values())})
    print(json.dumps(rows,indent=2),flush=True)
if __name__=='__main__':main()
