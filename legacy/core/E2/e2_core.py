"""Conditional signed-risk prediction before using an added meter."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
E1=HERE.parent/"E1"
sys.path.insert(0,str(E1))
import e1_common as old
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from e1_common import PRE,NT,PROJECT,ARCHIVE,OLD_W,OLD_Q,wd,md,sha,read_npz,read_csv,write_csv,write_json,diff

NREPS=32
SOURCES=(2,6,12,20,30,31,32,33,35,37,38,39)
SHIFT={30:.25,33:-.20,37:.20,38:-.25}
EVENTS=(("hold",.25),("pulse",.55),("pulse",1.05))
QLEVELS=(.05,.01)
ALPHAS=(.001,.01,.1,1.,10.,100.)
TOL=1e-12
FEATURES=("predicted_hidden_energy","voltage_fit_residual","angle_fit_residual")

def config():
    md.MW_SHIFT[39]=SHIFT.copy()
    md.ON,md.OFF=1.23,1.97

def jobs():
    return [(39,op,s,"E2_new_dispatch",lev,kind,g) for op in (0,1) for s in SOURCES for lev,(kind,g) in enumerate(EVENTS)]

def noise(seed):
    a=np.random.default_rng(seed).standard_normal((NREPS,PRE+NT,20))
    return (a[:,PRE:]-a[:,:PRE].mean(1,keepdims=True)).reshape(NREPS,-1)

def covariance(a,b,channels):
    av=a.reshape(36,NT,channels);bv=b.reshape(36,NT,channels)
    return a@b.T+av.sum(1)@bv.sum(1).T/PRE

def base_context(prepared,source,st):
    X,bc,u,specs=old.dictionary(prepared,source,st)
    A,cov,J,L,W=old.fit_base(X,bc,u)
    Jt=J.reshape(36,NT,20)
    coeffcov=old.noise_cov(J,20)
    basevar=float(np.sum(W*coeffcov))
    # Noise energy of (I-AJ)y on each physical channel block. Includes baseline subtraction.
    noise_res=[]
    for start in (0,10):
        ac=A.reshape(NT,20,36)[:,start:start+10].reshape(-1,36)
        cross=0.
        for t in range(NT):
            for c in range(start,start+10):
                cross+=A[t*20+c]@(Jt[:,t,c]+Jt[:,:,c].sum(1)/PRE)
        noise_res.append(float((NT*10*(1+1/PRE)-2*cross+np.sum((ac.T@ac)*coeffcov))/(NT*10)))
    return dict(X=X,basecols=bc,hidden=u,specs=specs,A=A,cov=cov,J=J,L=L,W=W,
                basevar=basevar,feature_noise=np.r_[basevar,noise_res])

def base_observe(context,base_values,seed):
    # This function accepts only the original 20 channels.
    A,J,L=context["A"],context["J"],context["L"]
    z=noise(seed)
    yc=(diff(base_values)/np.repeat([old.SIGMA_V,old.SIGMA_A],10)).ravel()
    measured=yc[None]+z
    coeff=measured@J.T
    fields=coeff@L.T
    residual=(measured-coeff@A.T).reshape(NREPS,NT,20)
    features=np.column_stack((np.mean(fields**2,axis=1),np.mean(residual[:,:,:10]**2,axis=(1,2)),
                              np.mean(residual[:,:,10:]**2,axis=(1,2))))-context["feature_noise"]
    return dict(yc=yc,z=z,coeff=coeff,fields=fields,features=features)

def added_context(context,cols,sd):
    A,J,L,W=context["A"],context["J"],context["L"],context["W"]
    H=(context["X"][:,cols]/np.asarray(sd)[None,:,None]).reshape(-1,36)
    post=cho_solve(cho_factor(A.T@A+H.T@H+wd.R),np.eye(36))
    Jb=post@A.T;Je=post@H.T
    delta=Jb-J
    Bn=-float(np.sum(W*covariance(J,delta,20)))
    Hn=float(np.sum(W*(old.noise_cov(delta,20)+old.noise_cov(Je,len(sd)))))
    extra_var=float(np.sum(W*old.noise_cov(Je,len(sd))))
    return dict(Jb=Jb,Je=Je,Bnoise=Bn,Hnoise=Hn,extra_var=extra_var,
                nominal_gain=float(np.sum(W*(context["cov"]-post))))

def coefficient(beta,features,scale):
    return (features/scale)@beta

def classify(pred,margin):
    return np.where(pred-margin>TOL,1,np.where(pred+margin<-TOL,-1,0))

def load_lock():
    d=__import__("json").loads((HERE/"E2_lock.json").read_text(encoding="utf-8"))
    for key,value in d["files"].items():
        assert sha(HERE/key)==value,key
    for key,value in d["dependencies"].items():assert sha(key)==value,key
    return d
