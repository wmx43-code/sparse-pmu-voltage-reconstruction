"""Offline estimator. Its inputs are nominal network data and PMU phasors at installed buses."""
from physics import DT, NT, PRE, np

R = 24
SHIFTS = tuple(range(0,96,8))
SIG_V, SIG_A = .01, .003


class Channel:
    def __init__(self, mode):
        if mode not in ("white","fir_output","fir_input"):
            raise ValueError("Choose a documented PMU noise normalization.")
        taps = np.array([0,0,1,0,0]) if mode=="white" else np.array([1,2,3,2,1])/9
        self.factor = 1/np.linalg.norm(taps) if mode=="fir_output" else 1.
        self.taps = taps
        self.name=mode
        self.dct=np.cos(np.arange(R)[:,None]*(np.arange(NT)+.5)*np.pi/NT)*np.sqrt(2/NT)
        self.dct[0]/=np.sqrt(2)
        transfer=np.zeros((PRE+NT,PRE+NT+4))
        for i in range(PRE+NT):
            transfer[i,i:i+5]=taps
        innovation=self.dct@(transfer[PRE:]-transfer[:PRE].mean(axis=0))
        root=np.linalg.cholesky(innovation@innovation.T)
        self.whiten=np.linalg.solve(root,self.dct)
        self.project=np.linalg.solve(root,innovation[:,PRE+2:])

    def samples(self, truth, baseline, sites, seed, count=None):
        """Only the selected synchronized phasors leave the measurement generator."""
        ne=len(truth) if truth is not None else count
        n=len(baseline)//2
        cols=np.r_[sites, n+sites]
        raw=np.empty((ne,PRE+NT+4,2*len(sites)),np.float32)
        for j,site in enumerate(sites):
            rng=np.random.default_rng([seed,n,int(site)])
            pair=rng.standard_normal((ne,PRE+NT+4,2),dtype=np.float32)
            for c,sigma in enumerate((SIG_V,SIG_A)):
                k=j+c*len(sites)
                raw[:,:,k]=baseline[cols[k]]+pair[:,:,c]*(sigma*self.factor)
                if truth is not None:
                    raw[:,PRE+2:,k]+=truth[:,:,cols[k]]-baseline[cols[k]]
        result=np.zeros((ne,PRE+NT,len(cols)),np.float32)
        for j,weight in enumerate(self.taps):
            if weight:
                result+=weight*raw[:,j:j+PRE+NT]
        return result


def placement(grid, alternate=False):
    weights=abs(grid.y).copy()
    np.fill_diagonal(weights,0)
    weights=(weights+weights.T)/2
    distance=np.full(weights.shape,np.inf)
    np.divide(1,weights,out=distance,where=weights>0)
    np.fill_diagonal(distance,0)
    for k in range(grid.n):
        distance=np.minimum(distance,distance[:,k,None]+distance[k,None,:])
    first=int(np.argmax(distance.sum(axis=1)) if alternate else np.argmin(distance.sum(axis=1)))
    order=[first]
    for _ in range(int(.30*grid.n)-1):
        order.append(int(np.argmax(distance[:,order].min(axis=1))))
    return np.array(order), np.diag(weights.sum(axis=1))-weights


def kernel(grid, coupled=True):
    A,B,C,D=grid.tangent(coupled)
    state=np.zeros_like(B)
    k=np.empty((NT+2,*D.shape),np.float32)
    def triangle(index):
        return max(0.,1-abs(index-8)/8)
    for t in range(NT+2):
        k[t]=C@state+D*triangle(t)
        for sub in (0,.5):
            h=DT/2
            a=t+sub
            f1=A@state+B*triangle(a)
            f2=A@(state+h*f1/2)+B*triangle(a+.25)
            f3=A@(state+h*f2/2)+B*triangle(a+.25)
            f4=A@(state+h*f3)+B*triangle(a+.5)
            state+=h*(f1+2*f2+2*f3+f4)/6
    return k


class SparseEstimator:
    def __init__(self,grid,sites,lap,channel,impulse,*,precision=None,input_scale=None):
        sites=np.asarray(sites)
        if (sites.ndim!=1 or not np.issubdtype(sites.dtype,np.integer) or
                not 0<len(sites)<grid.n or len(np.unique(sites))!=len(sites) or
                ((sites<0)|(sites>=grid.n)).any()):
            raise ValueError("PMU sites must be distinct row indices of the supplied network.")
        self.n,self.sites,self.channel=grid.n,sites,channel
        self.threshold=None
        self.v0=abs(grid.v0)
        self.ago=np.r_[sites,grid.n+sites]
        self.hidden=np.setdiff1d(np.arange(grid.n),sites)
        self.extend=np.zeros((grid.n,len(sites)))
        self.extend[sites]=np.eye(len(sites))
        self.extend[self.hidden]=-np.linalg.solve(lap[np.ix_(self.hidden,self.hidden)],
                                                   lap[np.ix_(self.hidden,sites)])
        self.ks=impulse
        self.scale=(.04/abs(np.diag(grid.z)*grid.v0) if input_scale is None else
                    np.broadcast_to(np.asarray(input_scale,dtype=float),(grid.n,)))
        if not np.isfinite(self.scale).all() or (self.scale<=0).any():
            raise ValueError("Every source input scale must be finite and positive.")
        m=len(sites)
        self.noise=np.repeat([SIG_V,SIG_A],m)*channel.factor
        sk=impulse[:,self.ago,:].copy()
        p=2*len(SHIFTS)
        H=np.empty((grid.n,R*2*m,p),np.float32)
        for j,shift in enumerate(SHIFTS):
            K=channel.project[:,shift:].astype(np.float32)@sk[:len(sk)-shift].reshape(len(sk)-shift,-1)
            K=K.reshape(R,2*m,2,grid.n)/self.noise[None,:,None,None]
            H[:,:,2*j:2*j+2]=K.transpose(3,0,1,2).reshape(grid.n,R*2*m,2)*self.scale[:,None,None]
        gram=H.transpose(0,2,1).astype(float)@H
        prior=np.eye(p) if precision is None else np.asarray(precision,dtype=float)
        if prior.shape!=(p,p) or not np.allclose(prior,prior.T):
            raise ValueError("Input precision must be a symmetric coefficient matrix.")
        prior_root=np.linalg.cholesky(prior)
        L=np.linalg.cholesky(gram+prior)
        self.logdet=2*np.log(np.diagonal(L,axis1=1,axis2=2)).sum(axis=1)
        self.logdet-=2*np.log(np.diag(prior_root)).sum()
        self.transform=np.linalg.solve(L,H.transpose(0,2,1)).astype(np.float32)
        self.fit=np.linalg.solve(L.transpose(0,2,1),self.transform).astype(np.float32)

    def features(self,records):
        records=np.asarray(records)
        if records.ndim!=3 or records.shape[1:]!=(PRE+NT,2*len(self.sites)):
            raise ValueError("Expected only the selected synchronized magnitude and angle records.")
        m=len(self.sites)
        if not np.isfinite(records).all() or (records[:,:,:m]<=0).any():
            raise ValueError("PMU magnitudes must be positive and both phasor components finite.")
        if (abs(np.diff(records[:,:,m:],axis=1))>np.pi).any():
            records=records.copy()
            records[:,:,m:]=np.unwrap(records[:,:,m:],axis=1)
        pre=records[:,:PRE].mean(axis=1)
        delta=records[:,PRE:]-pre[:,None]
        y=(self.channel.whiten.astype(np.float32)@delta)/self.noise
        return y.reshape(len(records),-1).astype(np.float32),pre,delta

    def score(self,y):
        n,p,q=self.transform.shape
        out=np.empty((len(y),n))
        weights=self.transform.reshape(n*p,q)
        for start in range(0,len(y),64):
            block=y[start:start+64]
            v=(block@weights.T).reshape(len(block),n,p)
            out[start:start+len(block)]=(v*v).sum(axis=2)-self.logdet
        return out

    def calibrate(self,blank):
        if len(blank)<99:
            raise ValueError("The 99% null order statistic needs at least 99 independent blanks.")
        s=self.score(self.features(blank)[0]).max(axis=1)
        self.threshold=float(np.sort(s)[int(np.ceil(.99*(len(s)+1)))-1])

    def infer(self,records,voltages=True):
        if self.threshold is None:
            raise RuntimeError("Calibrate the event threshold with independent blank PMU records first.")
        y,pre,delta=self.features(records)
        score=self.score(y)
        order=np.argsort(-score,axis=1)
        best=order[:,0]
        peak=score[np.arange(len(y)),best]
        prob=1/np.exp(.5*(score-peak[:,None])).sum(axis=1)
        detected=peak>self.threshold
        label=np.where(detected&(prob>=.90),best,-1)
        out=dict(ranking=order[:,:3],label=label,detected=detected,posterior=prob)
        if not voltages:
            return out
        m=len(self.sites)
        base=self.v0+(pre[:,:m]-self.v0[self.sites])@self.extend.T
        sm=self.channel.dct.T.astype(np.float32)@(self.channel.dct.astype(np.float32)@delta)
        harmonic=base[:,None]+sm[:,:,:m]@self.extend.T
        est=np.broadcast_to(base[:,None],(len(y),NT,self.n)).copy()
        for i in np.unique(best[detected]):
            rows=np.where(detected&(best==i))[0]
            coefficients=(y[rows]@self.fit[i].T)*self.scale[i]
            for j,shift in enumerate(SHIFTS):
                response=self.ks[:NT-shift,:self.n][:,:,[i,i+self.n]]
                est[rows,shift:]+=np.einsum("bk,tnk->btn",coefficients[:,2*j:2*j+2],response)
        energy=((sm/self.noise)**2).reshape(len(y),NT,2,m).mean(axis=(1,2))
        out.update(voltage=est,hold=base[:,None],harmonic=harmonic,pmu_max=self.sites[energy.argmax(axis=1)])
        return out
