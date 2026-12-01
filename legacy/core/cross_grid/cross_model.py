"""Dimension-independent integration with the original coupled wave/diffusion replay.
Frozen 39-bus implementations remain unchanged. This adapter supplies variable-size maps.
"""
from pathlib import Path
import sys
CROSS=Path(__file__).resolve().parent
sys.path.insert(0,str(CROSS.parent/'E5'))
from e5_model import *
from physics import Grid
from reconstruct import kernel

def operating_grid(st,op):
    n=len(st['bus_ids'])
    if 'model_ratings' in st:
        pgen=st['gen_bus'];ratings=st['model_ratings'];ref=[st['reference_bus']];gfm=st['model_gfm_bus']
    else:
        paper=Grid(n);pgen=paper.ids[paper.gen];ratings=.25*abs(paper.yg)
        ref=np.setdiff1d(pgen,paper.ids[paper.bus_dyn]);gfm=paper.ids[paper.bus_dyn][paper.gfm]
    if not np.array_equal(st['gen_bus'],pgen):raise ValueError('Generator ordering differs')
    oi=int(np.flatnonzero(st['op_ids']==op)[0])
    grid=Grid.from_network(bus_ids=st['bus_ids'],ybus=st['Ybus'],voltage=st['V0'][oi]*np.exp(1j*st['theta0'][oi]),
        load_power=st['Pload0'][oi]+1j*st['Qload0'][oi],generator_ids=pgen,
        generator_power=st['Pg0'][oi]+1j*st['Qg0'][oi],ratings=ratings,reference_id=int(ref[0]),
        gfm_ids=gfm,reactance=.25)
    return grid,oi

def prepare(st,op):
    grid,oi=operating_grid(st,op)
    A,B,C,D=grid.tangent(coupled=True)
    def complex_rows(M):
        return grid.v0[:,None]*(M[:grid.n]/abs(grid.v0[:,None])+1j*M[grid.n:])
    Cv,Dv=complex_rows(C),complex_rows(D)
    Cq,Dq=[],[]
    for dev,i in enumerate(grid.gen):
        internal=np.zeros(C.shape[1],complex)
        dyn=np.flatnonzero(grid.dyn==dev)
        if len(dyn):
            j=int(dyn[0])
            internal[j]=1j*grid.e0[dev]
            internal[2*grid.ng+j]=grid.e0[dev]/abs(grid.e0[dev])
        yg=grid.yg[dev];ig=yg*(grid.e0[dev]-grid.v0[i])
        Cq.append((Cv[i]*ig.conj()+grid.v0[i]*(yg*(internal-Cv[i])).conj()).imag)
        Dq.append((Dv[i]*ig.conj()+grid.v0[i]*(-yg*Dv[i]).conj()).imag)
    fr=np.array([wd._bus(grid,x) for x in st["edge_from"]])
    to=np.array([wd._bus(grid,x) for x in st["edge_to"]])
    Ci=st["Yff"][:,None]*Cv[fr]+st["Yft"][:,None]*Cv[to]
    Di=st["Yff"][:,None]*Dv[fr]+st["Yft"][:,None]*Dv[to]
    i0=st["Yff"]*grid.v0[fr]+st["Yft"]*grid.v0[to]
    Y=st["Ybus_line"];in0=Y@grid.v0
    Cn=(Cv*in0.conj()[:,None]+grid.v0[:,None]*(Y@Cv).conj()).imag[grid.gen]
    Dn=(Dv*in0.conj()[:,None]+grid.v0[:,None]*(Y@Dv).conj()).imag[grid.gen]
    Ce=np.concatenate([C,np.array(Cq),Ci.real,Ci.imag,Cn])
    De=np.concatenate([D,np.array(Dq),Di.real,Di.imag,Dn])
    extended=kernel(wd._Outputs((A,B,Ce,De)),True)
    return grid,extended,i0,(Ce,De),oi

def dictionary(prepared,source,st):
    grid,k,i0,_,_=prepared
    X=wd._shifted(grid,source,k)
    n,ng,ne=grid.n,len(grid.gen),len(i0)
    X[:,n:2*n,32:]=wd.PHASE[:,None,:]
    X[:,2*n+ng:2*n+ng+ne,32:]=-i0.imag[None,:,None]*wd.PHASE[:,None,:]
    X[:,2*n+ng+ne:2*n+ng+2*ne,32:]=i0.real[None,:,None]*wd.PHASE[:,None,:]
    s=np.array([wd._bus(grid,b) for b in st["pmu"]])
    u=np.setdiff1d(np.arange(n),s)
    specs=[]
    for j in u:specs.append((f"V{grid.ids[j]}","V",[j,n+j],[j,n+j]))
    for j,(a,b) in enumerate(zip(st["edge_from"],st["edge_to"])):
        lab=f"I{a}-{b}"
        if np.sum((st["edge_from"]==a)&(st["edge_to"]==b))>1:lab+="@"+str(st["edge_ids"][j])
        cols=[2*n+ng+j,2*n+ng+ne+j]
        specs.append((lab,"I",cols,cols))
    for j,b in enumerate(st["gen_bus"]):specs.append((f"Q{b}","Q",[2*n+j],[2*n+ng+2*ne+j]))
    assert len(u)>0
    return X,np.r_[s,n+s],u,specs

def cov_noise(a,b,nc):
    aa=a.reshape(36,NT,nc).sum(1);bb=b.reshape(36,NT,nc).sum(1)
    return a@b.T+aa@bb.T/PRE

def context(st,op,source):
    X,bc,u,specs=dictionary(prepare(st,op),source,st);ns=len(bc)//2;nc=2*ns
    sd=np.repeat([old.SIGMA_V,old.SIGMA_A],ns)
    A=(X[:,bc]/sd[None,:,None]).reshape(-1,36)
    cov=cho_solve(cho_factor(A.T@A+wd.R),np.eye(36));J=cov@A.T;L=X[:,u].reshape(-1,36);W=L.T@L/len(L)
    coeffcov=cov_noise(J,J,nc);basevar=float(np.sum(W*coeffcov));jt=J.reshape(36,NT,nc);nr=[]
    for start in (0,ns):
        ac=A.reshape(NT,nc,36)[:,start:start+ns].reshape(-1,36);cross=0.
        for ti in range(NT):
            for ch in range(start,start+ns):cross+=A[ti*nc+ch]@(jt[:,ti,ch]+jt[:,:,ch].sum(1)/PRE)
        nr.append(float((NT*ns*(1+1/PRE)-2*cross+np.sum((ac.T@ac)*coeffcov))/(NT*ns)))
    c=dict(X=X,basecols=bc,hidden=u,specs=specs,A=A,cov=cov,J=J,L=L,W=W,basevar=basevar,feature_noise=np.r_[basevar,nr],ns=ns)
    adds=[]
    for _,kind,q,cols in specs_for(c):
        H=(X[:,cols]/np.asarray(old.sigmas(kind,q))[None,:,None]).reshape(-1,36)
        post=cho_solve(cho_factor(A.T@A+H.T@H+wd.R),np.eye(36));Jb=post@A.T;Je=post@H.T;delta=Jb-J;na=len(cols)
        adds.append(dict(Jb=Jb,Je=Je,Bnoise=-float(np.sum(W*cov_noise(J,delta,nc))),
            Hnoise=float(np.sum(W*(cov_noise(delta,delta,nc)+cov_noise(Je,Je,na)))),
            extra_var=float(np.sum(W*cov_noise(Je,Je,na))),nominal_gain=float(np.sum(W*(cov-post)))))
    return c,adds

def observe(c,base_values,seed):
    ns=c['ns'];nc=2*ns;A,J,L=c['A'],c['J'],c['L']
    if base_values.shape!=(PRE+NT,nc):raise ValueError('Only original PMU channels are accepted')
    noise=np.random.default_rng(seed).standard_normal((NREPS,PRE+NT,nc))
    z=(noise[:,PRE:]-noise[:,:PRE].mean(1,keepdims=True)).reshape(NREPS,-1)
    yc=(diff(base_values)/np.repeat([old.SIGMA_V,old.SIGMA_A],ns)).ravel();measured=yc[None]+z
    coeff=measured@J.T;fields=coeff@L.T;res=(measured-coeff@A.T).reshape(NREPS,NT,nc)
    features=np.column_stack((np.mean(fields**2,1),np.mean(res[:,:,:ns]**2,(1,2)),np.mean(res[:,:,ns:]**2,(1,2))))-c['feature_noise']
    return dict(yc=yc,z=z,coeff=coeff,fields=fields,features=features)

def posterior(c,S,k=8,scale=.01):
    ns=c['ns'];tb=temporal(k)/(1+np.arange(k)**2)[None,:]**.5
    R=(np.einsum('tc,of->tofc',tb,S)*scale).reshape(NT,S.shape[0],-1)
    Z=np.concatenate([c['X'][:,:S.shape[0]],R],2);sd=np.repeat([old.SIGMA_V,old.SIGMA_A],ns)
    O=(Z[:,c['basecols']]/sd[None,:,None]).reshape(-1,Z.shape[-1]);iv=tinv(O,2*ns)
    cov=cho_solve(cho_factor(O.T@iv+block_diag(wd.R,np.eye(R.shape[-1]))),np.eye(O.shape[1]));J=cov@iv.T
    M=c['L'].T@Z[:,c['hidden']].reshape(-1,Z.shape[-1])/len(c['L'])
    return dict(Z=Z,J=J,cov=cov,M=M,MC=M@cov)

def decide(c,p,base_measurement,adds,models):
    # base_measurement is already whitened and baseline-subtracted, no extra-meter reading.
    from e5_confirm import inference
    coeff=base_measurement@c['J'].T;ns=c['ns'];res=(base_measurement-coeff@c['A'].T).reshape(-1,NT,2*ns)
    ev=np.column_stack((np.mean((coeff@c['L'].T)**2,1),np.mean(res[:,:,:ns]**2,(1,2)),np.mean(res[:,:,ns:]**2,(1,2))))-c['feature_noise']
    ev[:,0]/=max(c['basevar'],1e-15)
    f=predict_components(c,p,base_measurement,adds)
    gain,h,alpha=inference(f,ev,models)
    return dict(gain=gain,H=h,alpha=alpha,features=f,event_features=ev)

def integrate(c,measurement,extra_measurement,add,alpha):
    """A single weight per record/window acts on the SAME 36 replay coefficients.
    All fields and linear trend operators then inherit the same correction.
    It is not a claim of causal one-step forecasting from a whole-window fit.
    """
    c0=measurement@c['J'].T;full=measurement@add['Jb'].T+extra_measurement@add['Je'].T
    a=np.asarray(alpha).reshape(-1,1)
    if np.any((a<0)|(a>1)):raise ValueError('Require alpha in [0,1]')
    coef=c0+a*(full-c0)
    trace=np.einsum('toc,rc->rto',c['X'],coef)
    # Backward finite differences are an explicit discrete trend, not exact derivatives.
    trend=np.diff(trace,axis=1)/.02
    return dict(coefficients=coef,fields=trace,discrete_trend=trend)
