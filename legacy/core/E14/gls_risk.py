"""Unregularized GLS physical proxy plus finite-angle Gaussian deconvolution.

The identical SVD rule is used for every network, source and meter. An unresolved
physical input direction raises rather than silently inheriting a prior.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'E13'))
from exact_phase_risk import *

def inverse_sqrt_noise(x,nc):
    v=x.reshape((NT,nc)+x.shape[1:])
    return (v+(np.sqrt(PRE/(PRE+NT))-1)*v.mean(axis=0,keepdims=True)).reshape(x.shape)

def gls_posterior(c,Z):
    ns=c['ns'];nc=2*ns;dim=Z.shape[-1]
    O=(Z[:,c['basecols']]/np.repeat([old.SIGMA_V,old.SIGMA_A],ns)[None,:,None]).reshape(-1,dim)
    Ow=inverse_sqrt_noise(O,nc);U,s,Vh=np.linalg.svd(Ow,full_matrices=False)
    tolerance=np.finfo(float).eps*max(Ow.shape)*s[0]
    rank=int(np.sum(s>tolerance))
    if rank!=dim:raise ArithmeticError(('Unidentifiable public response coefficients',rank,dim,s[-1],tolerance))
    J=inverse_sqrt_noise(((Vh.T/s)@U.T).T,nc).T
    cov=(Vh.T/s**2)@Vh;M=c['L'].T@Z[:,c['hidden']].reshape(-1,dim)/len(c['L'])
    left_inverse_error=float(abs(J@O-np.eye(dim)).max())
    if left_inverse_error>1e-6:raise ArithmeticError(('Numerically unresolved GLS inverse',left_inverse_error))
    return dict(Z=Z,J=J,cov=cov,M=M,MC=M@cov),dict(rank=rank,dimension=dim,smin=float(s[-1]),smax=float(s[0]),
        condition=float(s[0]/s[-1]),rank_tolerance=float(tolerance),left_inverse_error=left_inverse_error,
        regularization=0.,threshold_rule='machine epsilon times max matrix shape times largest singular value')

if __name__=='__main__':
    data=Path(__file__).resolve().parent.parent/'E13_dev/R3_dev'
    for n in (14,39,118):
        st=read_npz(data/f'static_{n}.npz');d,_=public_descriptor(st,0);c,a=context(st,0,1);Z,R,_=response_design(c,st,0,1,d,width=4)
        p,audit=gls_posterior(c,Z);print(n,audit,flush=True)
