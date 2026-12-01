"""Public ANDES pre-event DAE response; no event trajectory fitting.

The descriptor pencil retains zero-time-constant equations and state constraints.
Only isolated, unobserved, unforced, algebraic numerical-dummy coordinates may be
removed. No eigenvalues are clipped and no asymptotic stability is assumed.
"""
from pathlib import Path
import sys,os,json
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.path.insert(0,'F:/claude1/tmp/review4/runtime')
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'aux_mixed' / 'recompute'))
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from scipy.linalg.lapack import get_lapack_funcs
from scipy.sparse import csc_matrix,csr_matrix,diags
from scipy.sparse.linalg import splu,LinearOperator,onenormest
from andes.shared import matrix
import mixed_andes_data as md
HERE11=Path(__file__).resolve().parent

def dense(m):return np.array(matrix(m),dtype=float)

def physical_output(s):
    """Current operating variables, independent nonlinear output evaluation."""
    v=s.Bus.v.v;theta=s.Bus.a.v;order=np.argsort(s.GENROU.bus.v)
    q=s.GENROU.Qe.v[order];i,_,_=md.network_fields(s,v,theta)
    return np.r_[v,theta,q,i.real,i.imag]

def output_matrix(s):
    n,m=s.dae.n,s.dae.m;nb=s.Bus.n;ng=s.GENROU.n;ne=s.Line.n
    C=np.zeros((2*nb+ng+2*ne,n+m));order=np.argsort(s.GENROU.bus.v)
    C[np.arange(nb),n+s.Bus.v.a]=1.;C[nb+np.arange(nb),n+s.Bus.a.a]=1.
    C[2*nb+np.arange(ng),n+s.GENROU.Qe.a[order]]=1.
    v=s.Bus.v.v*np.exp(1j*s.Bus.a.v);fr=md.bus_index(s,s.Line.bus1.v);to=md.bus_index(s,s.Line.bus2.v)
    yf,yt,_,_=md.lines(s)
    rows=2*nb+ng+np.arange(ne)
    for bus,coef in ((fr,yf),(to,yt)):
        dv=coef*v[bus]/s.Bus.v.v[bus];da=1j*coef*v[bus]
        C[rows,n+s.Bus.v.a[bus]]+=dv.real;C[rows,n+s.Bus.a.a[bus]]+=da.real
        C[rows+ne,n+s.Bus.v.a[bus]]+=dv.imag;C[rows+ne,n+s.Bus.a.a[bus]]+=da.imag
    labels=[f'V{b}' for b in s.Bus.idx.v]+[f'theta{b}' for b in s.Bus.idx.v]
    labels += [f'Qg{int(b)}' for b in np.array(s.GENROU.bus.v)[order]]
    labels += [f'Ireal_{i}' for i in s.Line.idx.v]+[f'Iimag_{i}' for i in s.Line.idx.v]
    return C,np.array(labels)

def export_descriptor(s,*,jacobian='verified'):
    """Accept a solved public System; initialize TDS at its pre-event point.

    Inputs: first n buses delta_g, then n buses delta_b in shunt Y=g+j*b,
    each on system base. A consuming reactive increment has delta_b < 0.
    Physical output order: V, theta, device Qg, sending-current real, imaginary.
    """
    if jacobian not in ('verified','finite_difference','symbolic'):raise ValueError(jacobian)
    if not s.TDS.initialized:s.TDS.init()
    if not s.TDS.test_ok:raise RuntimeError('Invalid pre-event TDS initialization')
    s.j_update(s.exist.pflow_tds)
    n,m=s.dae.n,s.dae.m;nb=s.Bus.n
    J=np.block([[dense(s.dae.fx),dense(s.dae.fy)],[dense(s.dae.gx),dense(s.dae.gy)]])
    # Freeze the pre-event limiter mode. A pegged state's derivative is zero;
    # a two-sided derivative of the unrestricted switching system may not exist.
    pegged=[]
    for item in s.antiwindups:
        pegged.extend(np.asarray(item.state.a)[np.asarray(item.zi)==0].tolist())
    pegged=np.unique(np.array(pegged,int));J[pegged]=0.
    x0=s.dae.x.copy();y0=s.dae.y.copy();direction=np.random.default_rng(110011).standard_normal(n+m)
    direction/=max(abs(direction));hh=1e-6
    fp=evaluate_fg(s,x0+hh*direction[:n],y0+hh*direction[n:]);fm=evaluate_fg(s,x0-hh*direction[:n],y0-hh*direction[n:])
    fd=(fp-fm)/(2*hh);rel=float(np.linalg.norm(fd-J@direction)/max(np.linalg.norm(fd),1e-30))
    used_fd=jacobian=='finite_difference' or (jacobian=='verified' and rel>1e-7)
    if used_fd:
        # VarService chain derivatives are not always included in ANDES's
        # symbolic Newton Jacobian. Differentiate the actual fixed-mode public
        # residual, including service updates, rather than silently omitting them.
        xy=np.r_[x0,y0];J=np.empty((n+m,n+m))
        for j in range(n+m):
            h=2e-6*max(1.,abs(xy[j]));delta=np.zeros(n+m);delta[j]=h
            fp=evaluate_fg(s,x0+delta[:n],y0+delta[n:]);fm=evaluate_fg(s,x0-delta[:n],y0-delta[n:])
            J[:,j]=(fp-fm)/(2*h)
        J[abs(J)<1e-11]=0.
    evaluate_fg(s,x0,y0)
    mass=np.r_[s.dae.Tf,np.zeros(m)];U=np.zeros((n+m,2*nb))
    U[n+s.Bus.a.a,np.arange(nb)]=s.Bus.v.v**2
    U[n+s.Bus.v.a,nb+np.arange(nb)]=-s.Bus.v.v**2
    C,labels=output_matrix(s);names=np.r_[np.array(s.dae.x_name),np.array(s.dae.y_name)]
    off=J.copy();np.fill_diagonal(off,0.)
    dead=(mass==0)&(np.max(abs(off),axis=0)<1e-12)&(np.max(abs(off),axis=1)<1e-12)
    dead &= (abs(np.diag(J))<1e-7)&(np.max(abs(U),axis=1)==0)&(np.max(abs(C),axis=0)==0)
    keep=np.flatnonzero(~dead)
    out=dict(mass=mass[keep],J=J[np.ix_(keep,keep)],U=U[keep],C=C[:,keep],kept=keep,
        removed=np.flatnonzero(dead),removed_names=names[dead],variable_names=names[keep],output_labels=labels,
        bus_ids=np.array(s.Bus.idx.v,int),gen_bus=np.sort(np.array(s.GENROU.bus.v,int)),
        edge_from=np.array(s.Line.bus1.v,int),edge_to=np.array(s.Line.bus2.v,int),
        edge_ids=np.array(s.Line.idx.v,str),base_output=physical_output(s),
        original_n=n,original_m=m,zero_time_constants=int(np.sum(s.dae.Tf==0)),
        full_J=J,full_mass=mass,full_U=U,full_C=C,
        fixed_limiter_mode=True,pegged_state_names=np.array(s.dae.x_name)[pegged],
        symbolic_direction_relative_before_service_completion=rel,
        finite_difference_service_completion=used_fd,
        known_dynamic_models=True,information_budget='Public full device dynamics and controller parameters')
    return out

def trapezoid_solver(d,h,columns=None,*,backend='sparse'):
    """Factor a finite-step descriptor pencil, raising on singular/ill-conditioned pencils."""
    if backend=='dense':
        E=np.diag(d['mass']);M=E-h*d['J']/2;N=E+h*d['J']/2
        lu,piv=lu_factor(M,check_finite=True)
        gecon=get_lapack_funcs('gecon',(lu,));rcond,info=gecon(lu,np.linalg.norm(M,np.inf),norm='I')
        if info!=0:raise ArithmeticError(('descriptor condition estimate',info))
        solve=lambda rhs:lu_solve((lu,piv),rhs,check_finite=False)
    elif backend=='sparse':
        J=csc_matrix(d['J']);E=diags(d['mass'],format='csc');M=E-h*J/2;N=(E+h*J/2).tocsr()
        factor=splu(M);solve=factor.solve
        inv=LinearOperator(M.shape,matvec=solve,matmat=solve,rmatvec=lambda x:factor.solve(x,trans='T'))
        rcond=1/(float(abs(M).sum(axis=0).max())*float(onenormest(inv)))
    else:raise ValueError(backend)
    if not np.isfinite(rcond) or rcond<1e-15:raise ArithmeticError(('singular descriptor pencil',rcond))
    cols=np.arange(d['U'].shape[1]) if columns is None else np.array(columns,int)
    return dict(M=M,N=N,solve=solve,h=h,U=d['U'],rcond=float(rcond),columns=cols,backend=backend,
                C=csr_matrix(d['C']),Jalg=csr_matrix(d['J'][d['mass']==0]))

def triangle_kernel(d,*,nt=130,dt=.02,substeps=4,width_steps=8,columns=None,return_audit=False,solver=None,backend='sparse'):
    """Finite triangle response, not a steady-state or H-infinity construction.

    For a known source b use columns=[index(b), nbus+index(b)].
    q(k)=max(0,1-abs(k-width_steps)/width_steps), in sampling-frame units.
    The initial input and initial perturbation are zero. Algebraic constraints
    remain active at every substep, including zero-Tf state equations.
    """
    if substeps<1 or nt<1:raise ValueError('positive discretization required')
    solve=trapezoid_solver(d,dt/substeps,columns,backend=backend) if solver is None else solver
    if abs(solve['h']-dt/substeps)>1e-15:raise ValueError('pre-factorized time step mismatch')
    cols=solve['columns'] if columns is None else np.array(columns,int)
    U=solve['U'][:,cols];nu=U.shape[1]
    state=np.zeros((len(d['mass']),nu));kernel=np.empty((nt,len(d['C']),nu));worst=0.;alg=0.
    algebraic=d['mass']==0
    shape=lambda k:max(0.,1-abs(k-width_steps)/width_steps)
    for t in range(nt):
        kernel[t]=solve['C']@state
        for j in range(substeps):
            a=shape(t+j/substeps);b=shape(t+(j+1)/substeps)
            rhs=solve['N']@state+solve['h']*(a+b)/2*U
            nxt=solve['solve'](rhs)
            residual=solve['M']@nxt-rhs
            worst=max(worst,float(np.max(abs(residual))))
            if algebraic.any():alg=max(alg,float(np.max(abs(solve['Jalg']@nxt+b*U[algebraic]))))
            state=nxt
    if not np.isfinite(kernel).all():raise ArithmeticError('nonfinite finite-horizon response')
    audit=dict(pencil_reciprocal_condition=solve['rcond'],discrete_residual_max=worst,
               algebraic_constraint_max=alg,kernel_abs_max=float(abs(kernel).max()),
               substeps=substeps,dt=dt,nt=nt,backend=solve['backend'],zero_time_constants_retained=d['zero_time_constants'])
    return (kernel,audit) if return_audit else kernel

def evaluate_fg(s,x,y):
    s.dae.x[:]=x;s.dae.y[:]=y;s.vars_to_models()
    models=s.exist.pflow_tds;s.dae.clear_fg();s.s_update_var(models);s.f_update(models)
    for item in s.antiwindups:item.state.e[:]*=item.zi
    s.g_update(models);s._e_to_dae(('f','g'));s.g_islands()
    return np.r_[s.dae.f.copy(),s.dae.g.copy()]

def finite_difference_audit(s,d,*,shunt_idx=None,h=1e-6,seed=11839):
    x=s.dae.x.copy();y=s.dae.y.copy();rng=np.random.default_rng(seed)
    direction=rng.standard_normal(len(x)+len(y));direction/=max(abs(direction))
    plus=evaluate_fg(s,x+h*direction[:len(x)],y+h*direction[len(x):]);outp=physical_output(s)
    minus=evaluate_fg(s,x-h*direction[:len(x)],y-h*direction[len(x):]);outm=physical_output(s)
    evaluate_fg(s,x,y)
    fd=(plus-minus)/(2*h);linear=d['full_J']@direction
    outfd=(outp-outm)/(2*h);outlin=d['full_C']@direction
    audit=dict(jacobian_direction_abs=float(abs(fd-linear).max()),
        jacobian_direction_relative=float(np.linalg.norm(fd-linear)/max(np.linalg.norm(fd),1e-30)),
        output_direction_abs=float(abs(outfd-outlin).max()),
        output_direction_relative=float(np.linalg.norm(outfd-outlin)/max(np.linalg.norm(outfd),1e-30)),
        fixed_limiter_mode=True,pegged_state_names=d['pegged_state_names'].tolist(),
        symbolic_direction_relative_before_service_completion=d['symbolic_direction_relative_before_service_completion'],
        finite_difference_service_completion=d['finite_difference_service_completion'])
    if shunt_idx is not None:
        idx=s.Shunt.idx.v.index(shunt_idx);bus=s.Shunt.bus.v[idx];ib=s.Bus.idx.v.index(bus)
        for name,col in [('g',ib),('b',s.Bus.n+ib)]:
            p=getattr(s.Shunt,name);initial=float(p.v[idx]);p.v[idx]=initial+h;fp=evaluate_fg(s,x,y)
            p.v[idx]=initial-h;fm=evaluate_fg(s,x,y);p.v[idx]=initial
            audit[f'input_{name}_abs']=float(abs((fp-fm)/(2*h)-d['full_U'][:,col]).max())
        evaluate_fg(s,x,y)
    return audit

def preflight39():
    s=md.create(39,-1,(31,'hold',0.));i=s.Shunt.idx.v.index('test_mixed_pulse');s.Shunt.u.v[i]=1
    d=export_descriptor(s);audit=finite_difference_audit(s,d,shunt_idx='test_mixed_pulse')
    cols=[list(d['bus_ids']).index(31),len(d['bus_ids'])+list(d['bus_ids']).index(31)]
    kernels=[];ka=[]
    for sub in (2,4,8):
        k,a=triangle_kernel(d,nt=176,substeps=sub,columns=cols,return_audit=True);kernels.append(k);ka.append(a)
    dense_k=triangle_kernel(d,nt=176,substeps=4,columns=cols,backend='dense')
    audit.update(grid=39,op=-1,engineering_only=True,formal_validation=False,
        original_states=d['original_n'],original_algebraic=d['original_m'],descriptor_dimension=len(d['mass']),
        zero_time_constants=d['zero_time_constants'],removed_names=d['removed_names'].tolist(),
        output_channels=len(d['C']),input_channels=d['U'].shape[1],kernel_audits=ka,
        convergence_h_half=float(abs(kernels[0]-kernels[1]).max()),
        convergence_h_quarter=float(abs(kernels[1]-kernels[2]).max()))
    audit['dense_sparse_kernel_max']=float(abs(dense_k-kernels[1]).max())
    (HERE11/'preflight39.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    np.savez_compressed(HERE11/'engineering_descriptor39.npz',**d)
    print(json.dumps(audit,indent=2))

if __name__=='__main__':preflight39()
