"""Finite-angle port response with exact Gaussian polynomial-exponential debiasing.

Uses only original PMU observations. Uniform public physics, no fitted per-grid
or per-channel factors. Risk is for a fixed clean event averaged over noise;
public linear DAE proxy error remains. This is not conditional posterior risk.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'E11'))
from old_noise_corrected import *

def noise_product(a,b,nc):
    aa=a.reshape(a.shape[0],NT,nc).sum(1)
    bb=b.reshape(b.shape[0],NT,nc).sum(1)
    return a@b.T+aa@bb.T/PRE

def prepare_finite_angle(c,p,adds,st,op):
    n=len(st['bus_ids']);ng=len(st['gen_bus']);ne=len(st['edge_from']);nc=2*c['ns']
    oi=int(np.flatnonzero(st['op_ids']==op)[0]);J=p['J'];Z=p['Z']
    E=p['M']@J-c['W']@c['J']
    covj=noise_product(J,J,nc);ecovj=noise_product(E,J,nc)
    result={};index={int(b):i for i,b in enumerate(st['bus_ids'])}
    for j,(spec,a) in enumerate(zip(specs_for(c),adds)):
        _,kind,q,cols=spec
        if kind!='I':continue
        edge=cols[0]-(2*n+ng);buses=[index[int(st['edge_from'][edge])],index[int(st['edge_to'][edge])]]
        # time-major flattened endpoint order, matching a['Je'] frame layout.
        V=Z[:,buses].reshape(2*NT,-1);A=Z[:,np.array(buses)+n].reshape(2*NT,-1)
        v0=np.tile(st['V0'][oi,buses],NT);theta0=np.tile(st['theta0'][oi,buses],NT)
        D=a['Jb']-c['J'];Jcomplex=(a['Je'].reshape(36,NT,2)[:,:,0]-1j*a['Je'].reshape(36,NT,2)[:,:,1])/old.SIGMA_I
        Lam=(Jcomplex[:,:,None]*np.array([st['Yff'][edge],st['Yft'][edge]])).reshape(36,2*NT)
        current0=st['I_from0'][oi,edge];constant=np.real(Jcomplex.sum(1)*current0)
        VV=V@covj@V.T;AA=A@covj@A.T;VA=V@covj@A.T
        av=np.diag(AA);va=np.diag(VA);fac=np.exp(.5*av)
        same=(Lam.T@c['W']@Lam)*np.exp(.5*av[:,None]+.5*av[None,:]+AA)
        diffm=(Lam.T@c['W']@Lam.conj())*np.exp(.5*av[:,None]+.5*av[None,:]-AA)
        dcovj=noise_product(D,J,nc)
        result[j]=dict(V=V,A=A,v0=v0,theta0=theta0,D=D,Lam=Lam,constant=constant,fac=fac,va=va,
            EV=ecovj@V.T,EA=ecovj@A.T,DV=dcovj@V.T,DA=dcovj@A.T,
            traceB=float(np.trace(noise_product(E,D,nc))),traceH=float(np.sum(c['W']*noise_product(D,D,nc))),
            same=same,same_cross=same*VA.T,same_const=same*(-VA*VA.T-VV),
            diff=diffm,diff_left=diffm*VA,diff_right=diffm*VA.T,diff_const=diffm*(VA*VA.T-VV))
    return dict(channels=result,E=E,linear_noise=ef.moment_noise(c,p,adds))

def bilinear(x,M,y):return np.einsum('bi,bi->b',x@M,y)

def finite_angle_coefficients(c,p,measurement,adds,prepared):
    out=coefficients(c,p,measurement,adds,prepared['linear_noise'])
    mu=measurement@p['J'].T;e=measurement@prepared['E'].T
    for j,t in prepared['channels'].items():
        r=measurement@t['D'].T-t['constant'];v=mu@t['V'].T+t['v0'];theta=mu@t['A'].T+t['theta0']
        phase=np.exp(1j*theta);u=v-1j*t['va'];xu=phase*u
        # Gaussian inverse-heat lift of linear/quadratic polynomial times exp(i theta).
        crossE=(e[:,:,None]-1j*t['EA'][None])*u[:,None,:]-t['EV'][None]
        crossD=(r[:,:,None]-1j*t['DA'][None])*u[:,None,:]-t['DV'][None]
        B=np.sum(e*r,1)-t['traceB']+np.real(np.einsum('jk,bjk,bk->b',t['Lam'],crossE,phase*t['fac']))+adds[j]['Bnoise']
        H=np.einsum('bi,ij,bj->b',r,c['W'],r)-t['traceH']
        H+=2*np.real(np.einsum('jk,bjk,bk->b',c['W']@t['Lam'],crossD,phase*t['fac']))
        hs=bilinear(xu,t['same'],xu)-2j*bilinear(xu,t['same_cross'],phase)+bilinear(phase,t['same_const'],phase)
        hd=bilinear(xu,t['diff'],xu.conj())+1j*bilinear(phase,t['diff_left'],xu.conj())-1j*bilinear(xu,t['diff_right'],phase.conj())+bilinear(phase,t['diff_const'],phase.conj())
        H+=.5*np.real(hs+hd)+adds[j]['Hnoise']
        out['B'][:,j]=B;out['H'][:,j]=H
    out['gain']=2*out['B']-out['H']
    out['alpha']=np.where(out['H']>0,np.divide(out['B'],out['H'],out=np.zeros_like(out['B']),where=out['H']>0).clip(0,1),(out['gain']>0).astype(float))
    return out
