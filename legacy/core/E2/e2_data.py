"""Shared moment construction. Predictions must be made before calling score_event."""
from e2_core import *

def specs_for(c):
    return [(lab,kind,q,cols) for lab,kind,cols,_ in c['specs']
            for q in (QLEVELS if kind=='Q' else (.05,))]

def added_all(c):
    return [added_context(c,cols,old.sigmas(kind,q)) for _,kind,q,cols in specs_for(c)]

def score_event(c,obs,raw,truth,adds):
    # Only called AFTER prediction. Extra-meter noise is analytically averaged.
    err=truth[None,:]-obs['fields']
    base=np.mean(err**2,axis=1)
    B=[];H=[];noise_terms=[];identity=0.
    for spec,a in zip(specs_for(c),adds):
        lab,kind,q,cols=spec
        extra=(diff(raw[:,cols])/old.sigmas(kind,q)).ravel()
        plus=((obs['yc'][None]+obs['z'])@a['Jb'].T+extra@a['Je'].T)@c['L'].T
        delta=plus-obs['fields']
        b=np.mean(err*delta,axis=1)
        h=np.mean(delta**2,axis=1)+a['extra_var']
        full=np.mean((truth[None]-plus)**2,axis=1)+a['extra_var']
        identity=max(identity,float(np.max(abs(base-full-(2*b-h)))))
        B.append(b);H.append(h);noise_terms.append([a['Bnoise'],a['Hnoise']])
    assert identity<1e-15,identity
    return np.stack([np.array(B).T,np.array(H).T],axis=-1),np.array(noise_terms),base,identity

def feature_scale(x):return np.maximum(np.sqrt(np.mean(x*x,axis=0)),1e-16)

def fit(x,y,alpha):
    sc=feature_scale(x);v=x/sc
    b=np.linalg.solve(v.T@v/len(v)+alpha*np.eye(v.shape[1]),v.T@y.reshape(len(y),-1)/len(v))
    return sc,b.reshape((3,)+y.shape[1:])

def predict(features,scale,beta,noise_terms):
    bh=np.einsum('rf,fcj->rcj',features/scale,beta)+noise_terms
    bh[:,:,1]=np.maximum(0,bh[:,:,1])
    return 2*bh[:,:,0]-bh[:,:,1]
