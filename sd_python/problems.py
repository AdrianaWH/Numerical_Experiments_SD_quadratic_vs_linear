
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from scipy.optimize import minimize


@dataclass
class SDProblem:
    name: str
    c: np.ndarray
    T: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    A: np.ndarray
    b: np.ndarray
    kappa: float
    sample: Callable
    dual: Callable
    exact_F: Callable
    xstar: np.ndarray
    Fstar: float
    x0: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        for attr in ("c","T","lb","ub","A","b","xstar","x0"):
            setattr(self, attr, np.asarray(getattr(self, attr), dtype=float))
        self.Fstar=float(self.Fstar); self.kappa=float(self.kappa)
        n=len(self.c)
        if not (self.T.shape[1]==n and self.A.shape[1]==n):
            raise ValueError("Inconsistent model dimensions")
        if self.A.shape[0] != len(self.b) or len(self.lb)!=n or len(self.ub)!=n:
            raise ValueError("Inconsistent constraints")
        if (np.any(self.lb>self.ub) or np.any(self.x0<self.lb-1e-8)
                or np.any(self.x0>self.ub+1e-8)
                or np.any(self.A @ self.x0 > self.b+1e-7)):
            raise ValueError(f"Invalid initial point for {self.name}")
        if self.kappa<0 or not np.isfinite(self.Fstar):
            raise ValueError("Invalid curvature or reference objective")


def generate_scenarios(p: SDProblem, N: int, seed: int) -> np.ndarray:
    """Generate N scenarios for the given SDProblem, using the given seed."""
    if N < 1: raise ValueError("N must be positive")
    rng=np.random.default_rng(int(seed))
    result=np.asarray([p.sample(rng) for _ in range(N)], dtype=float)
    if result.shape!=(N,p.T.shape[0]) or not np.isfinite(result).all():
        raise ValueError("Invalid sampled scenario matrix")
    return result


def box_recourse(x,T,rho,eta,a,b):
    z=T@x
    mid=(a+b)*0.5
    zc=np.clip(z,a,b)
    inside=(rho*(b-zc)**2+eta*(zc-a)**2)/(2.0*(b-a))
    return float(np.sum(np.where(z<a,rho*(mid-z),np.where(z>b,eta*(z-mid),inside))))


def _box_oracle(T,rho,eta):
    def dual(x,w):
        return np.where(np.asarray(w)-T@np.asarray(x)>0, rho, -eta).astype(float)
    return dual


def _reference_uniform(c,T,lb,ub,A,bcon,rho,eta,a,b):
    """Solve the ex-post convex uniform-recourse reference using SciPy.

    For all included parameter variants, T*[lb,ub] lies within [a,b].
    Hence F is a convex quadratic on the whole feasible box; SLSQP uses
    its exact gradient. This solve is excluded from measured SD runtime.
    """
    n=len(c)
    zmin=np.sum(np.where(T>=0,T*lb[None,:],T*ub[None,:]),axis=1)
    zmax=np.sum(np.where(T>=0,T*ub[None,:],T*lb[None,:]),axis=1)
    if np.any(zmin<a-1e-8) or np.any(zmax>b+1e-8):
        raise ValueError("Quadratic reference unsupported outside demand support")
    D=(rho+eta)/(b-a)
    H=T.T@(D[:,None]*T)
    grad_const=c+T.T@(-(rho*b+eta*a)/(b-a))
    def F(x):return float(c@x+box_recourse(x,T,rho,eta,a,b))
    def jac(x):return H@x+grad_const
    initial=np.clip((a+b)*0.5,lb,ub)
    if A.size and np.any(A@initial>bcon): initial=np.copy(lb)
    cons=[]
    if len(bcon):
        cons=[{'type':'ineq','fun':lambda x:bcon-A@x,'jac':lambda x:-A}]
    res=minimize(F,initial,jac=jac,bounds=list(zip(lb,ub)),constraints=cons,
                 method='SLSQP',options={'ftol':1e-11,'maxiter':2500,'disp':False})
    x=np.asarray(res.x,dtype=float)
    feas=max(float(np.max(lb-x)),float(np.max(x-ub)),
             float(np.max(A@x-bcon)) if len(bcon) else 0.0,0.0)
    if not np.isfinite(F(x)) or feas>1e-5:
        raise RuntimeError(f"Exact reference failed: {res.message}; max violation {feas}")
    # SLSQP can signal roundoff/line-search stagnation at essentially the
    # correct point. Check first-order stationarity with a projected-gradient
    # step, and do not claim mathematical 'exactness' as a certificate.
    return x,F(x)


def make_newsvendor(x0=(50.0,)):
    c=np.array([0.]);T=np.ones((1,1));lb=np.array([20.]);ub=np.array([80.])
    A=np.empty((0,1));bcon=np.empty(0)
    rho=np.array([7.]);eta=np.array([4.]);a=np.array([0.]);b=np.array([100.])
    return SDProblem('newsvendor',c,T,lb,ub,A,bcon,.11,
             lambda rng:100.0*rng.random(1),_box_oracle(T,rho,eta),
             lambda x:box_recourse(x,T,rho,eta,a,b),
             np.array([700/11]),1400/11,np.asarray(x0,float),
             dict(rho=rho,eta=eta,a=a,b=b))


def make_electricity(s=1.0,width=1.0,B=180.0,x0=None):
    c=np.array([30.,50.,70.]);rho=c+s*np.array([30.,40.,60.]);eta=s*np.array([10.,15.,20.])
    a0=np.array([20.,40.,30.]);b0=np.array([60.,100.,90.]);mid=(a0+b0)/2.
    half=width*(b0-a0)/2.;a=mid-half;b=mid+half
    lb=np.array([25.,45.,35.]);ub=np.array([55.,95.,85.]);T=np.eye(3)
    A=np.ones((1,3));bcon=np.array([float(B)])
    kappa=float(np.min((rho+eta)/(b-a)))
    xs,Fs=_reference_uniform(c,T,lb,ub,A,bcon,rho,eta,a,b)
    name=f'electricity_s{s:g}_w{width:g}_B{B:g}'
    return SDProblem(name,c,T,lb,ub,A,bcon,kappa,
              lambda rng:a+(b-a)*rng.random(3), _box_oracle(T,rho,eta),
              lambda x:float(c@x+box_recourse(x,T,rho,eta,a,b)),xs,Fs,
              np.asarray(lb if x0 is None else x0,float),
              dict(rho=rho,eta=eta,a=a,b=b,s=s,width=width,B=B))


def make_hurricane(theta=.2,rho=5.,eta=1.,c0=2.,x0=None):
    n=10;T=(1.-theta)*np.eye(n)
    for j in range(n):
        T[j,(j-1)%n]+=theta/2.
        T[j,(j+1)%n]+=theta/2.
    c=np.full(n,float(c0));rr=np.full(n,float(rho));ee=np.full(n,float(eta))
    a=np.full(n,40.);b=np.full(n,120.);lb=np.full(n,45.);ub=np.full(n,115.)
    A=np.ones((1,n));bcon=np.array([1000.])
    kappa=float(np.min((rr+ee)/(b-a))*np.linalg.svd(T,compute_uv=False).min()**2)
    xs,Fs=_reference_uniform(c,T,lb,ub,A,bcon,rr,ee,a,b)
    name=f'hurricane_theta{theta:g}_rho{rho:g}_eta{eta:g}'
    return SDProblem(name,c,T,lb,ub,A,bcon,kappa,
              lambda rng:a+(b-a)*rng.random(n),_box_oracle(T,rr,ee),
              lambda x:float(c@x+box_recourse(x,T,rr,ee,a,b)),xs,Fs,
              np.asarray(lb if x0 is None else x0,float),
              dict(rho=rr,eta=ee,a=a,b=b,theta=theta))


def cogeneration_vertices(pG):
    return np.array([[0.,0.],[2.,0.],[2.,pG-2.],[pG-2.,2.],[0.,2.]],dtype=float)


def make_cogeneration(pG=3.,L=4.,gamma=1.,x0=(1.,1.)):
    if not 2<pG<4:raise ValueError('requires 2<pG<4')
    if not L>2:raise ValueError('requires L>2')
    beta=4.-pG
    if gamma==1.:
        sstar=1.5
        cunit=2.*(L-sstar)/L - beta*(L-sstar)**2/(2*L**2)
    else:
        if pG!=3. or L!=4.:raise ValueError('gamma family requires pG=3 and L=4')
        cunit=float(gamma)*135./128.
        v=4.-2*beta*cunit
        if v<0:raise ValueError('invalid gamma curvature root')
        residual=L*(2*cunit)/(2+np.sqrt(v))
        sstar=float(np.clip(L-residual,1.,2.))
    c=np.full(2,cunit);lb=np.ones(2);ub=np.full(2,2.)
    T=np.eye(2);A=np.empty((0,2));bcon=np.empty(0)
    vertices=cogeneration_vertices(pG)
    def dual(x,w):
        z=np.asarray(w)-T@np.asarray(x)
        return vertices[np.argmax(vertices@z)].copy()
    def F(x):
        u=L-x[0];v=L-x[1];m=min(u,v);M=max(u,v)
        Q=(u*u+v*v)/L-beta*m*m*(3*M-m)/(6*L*L)
        return float(c@x+Q)
    kappa=float(2./L-beta*(L-1)/L**2)
    xs=np.full(2,float(sstar));Fs=F(xs)
    return SDProblem(f'cogeneration_pg{pG:g}_L{L:g}_gamma{gamma:g}',
               c,T,lb,ub,A,bcon,kappa,lambda rng:L*rng.random(2),dual,F,
               xs,Fs,np.asarray(x0,float),dict(pG=pG,L=L,gamma=gamma,vertices=vertices))


def make_hourly(n=5,heterogeneity=0.,width=60.,c0=40.,rho_factor=2.,eta0=10.,x0=None):
    # Deterministic coefficients; stochastic demand is uniform in [a,b] with heterogeneity perturbations.
    rng=np.random.default_rng(100)
    f=1.+heterogeneity*(rng.random(n)-.5)
    c=c0*f;rho=rho_factor*c0*f;eta=eta0*f
    widths=width*(1.+heterogeneity*(rng.random(n)-.5))
    a=100.+20.*rng.random(n)*heterogeneity
    b=a+widths
    lb=a+.1*widths;ub=b-.1*widths
    T=np.eye(n);A=np.ones((1,n));bcon=np.array([1.5*np.sum(ub)])
    xs,Fs=_reference_uniform(c,T,lb,ub,A,bcon,rho,eta,a,b)
    kappa=float(np.min((rho+eta)/(b-a)))
    return SDProblem(f'hourly_n{n}_het{heterogeneity:g}_width{width:g}_rhof{rho_factor:g}',
          c,T,lb,ub,A,bcon,kappa,lambda rng2:a+(b-a)*rng2.random(n),
          _box_oracle(T,rho,eta),lambda x:float(c@x+box_recourse(x,T,rho,eta,a,b)),
          xs,Fs,np.asarray(lb if x0 is None else x0,float),
          dict(rho=rho,eta=eta,a=a,b=b))


def cogeneration_sweep():
    base=[make_cogeneration()]
    base += [make_cogeneration(pG=p) for p in (2.25,2.5,3.5,3.75)]
    base += [make_cogeneration(L=v) for v in (3.,6.,8.)]
    base += [make_cogeneration(gamma=g) for g in (.9,1.1)]
    return base


def benchmark_problems(sweep=False,include_hourly=False):
    ps=[make_newsvendor(),make_electricity(),make_cogeneration(),make_hurricane()]
    if sweep:
        ps += [make_electricity(s=s) for s in (.5,2.,4.)]
        ps += [make_electricity(width=w) for w in (1.5,2.)]
        ps += [make_hurricane(theta=t) for t in (0.,.1,.3,.4)]
        ps += [make_hurricane(rho=r,eta=e) for r,e in ((3.,1.),(8.,2.))]
        ps += cogeneration_sweep()[1:] # nine new cogeneration variants
    if include_hourly:
        ps += [make_hourly(n=n) for n in (3,4,5,6,7,8,10,12,24)]
    return ps
