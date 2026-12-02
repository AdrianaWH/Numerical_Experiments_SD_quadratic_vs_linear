"""Original Python's dense Mehrotra IPM generalized to A*x<=b coupling rows
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class IPMResult:
    z: np.ndarray
    status: str
    iterations: int
    rd_scaled: float
    rp_scaled: float
    mu_scaled: float
    message: str = ""


def _residuals(q,H,A,b,z,s,lam):
    rd=H@z+q-A.T@lam
    rp=A@z-b-s
    mu=float(np.dot(s,lam)/len(s))
    obj=float(q@z+0.5*z@H@z)
    return (float(np.max(np.abs(rd))/(1.0+np.max(np.abs(q)))),
            float(np.max(np.abs(rp))/(1.0+np.max(np.abs(b)))),
            float(mu/(1.0+abs(obj))), rd, rp, mu, obj)


def _solve_ipm(q,H,A,b,z0,tol=1e-9,maxit=80):
    mm,N=A.shape
    if mm<1 or N<1 or len(z0)!=N:raise ValueError("bad dimensions")
    z=np.array(z0,dtype=float,copy=True)
    s=np.maximum(A@z-b,1.0)
    lam=np.ones(mm)
    At=A.T
    if maxit<1: raise ValueError('maxit must be positive')
    for it in range(maxit):
        rd_sc,rp_sc,mu_sc,rd,rp,mu,obj=_residuals(q,H,A,b,z,s,lam)
        if rd_sc<=1e-6 and rp_sc<=tol and mu_sc<=tol:
            return IPMResult(z,'ok',it,rd_sc,rp_sc,mu_sc)
        d=lam/s
        M=H+At@(d[:,None]*A)
        M[np.diag_indices(N)]+=1e-13*(1.0+np.max(np.abs(np.diag(M))))
        def newton(rc):
            rr=-rd-At@(rc/s+d*rp)
            dz=np.linalg.solve(M,rr)
            ds=A@dz+rp
            dl=-(rc+lam*ds)/s
            return dz,ds,dl
        def maxstep(v,dv):
            neg=dv<0
            return 1.0 if not np.any(neg) else min(1.0,float(np.min(-v[neg]/dv[neg])))
        try:
            dz,ds,dl=newton(lam*s)
            a_aff=min(maxstep(s,ds),maxstep(lam,dl))
            mu_aff=float((s+a_aff*ds)@(lam+a_aff*dl)/mm)
            sigma=(mu_aff/mu)**3 if mu>0 else 0.0
            dz,ds2,dl2=newton(lam*s+ds*dl-sigma*mu)
            ds,dl=ds2,dl2
            a=.995*min(maxstep(s,ds),maxstep(lam,dl))
            z+=a*dz; s+=a*ds;lam+=a*dl
        except (np.linalg.LinAlgError,FloatingPointError,ValueError) as exc:
            return IPMResult(z,'linear_system_error',it,rd_sc,rp_sc,mu_sc,str(exc))
        if not (np.all(np.isfinite(z)) and np.all(np.isfinite(s)) and np.all(np.isfinite(lam))):
            return IPMResult(z,'nonfinite',it,rd_sc,rp_sc,mu_sc,'non-finite IPM iterate')
    rd_sc,rp_sc,mu_sc,*_=_residuals(q,H,A,b,z,s,lam)
    return IPMResult(z,'maxit',maxit,rd_sc,rp_sc,mu_sc)


def build_master_ipm(c, slopes, offsets, lb, ub, Acon, bcon, kappa):
    """min c'x+t+kappa/2||x||² subject to t-g_i'x>=offset_i,
    lb<=x<=ub, Acon*x<=bcon. Rows generalized from original Python IPM.
    """
    n=len(c);m=len(offsets);r=len(bcon)
    if slopes.shape!=(m,n) or Acon.shape!=(r,n):
        raise ValueError('invalid master dimensions')
    AA=np.zeros((m+2*n+r,n+1))
    AA[:m,:n]=-slopes; AA[:m,n]=1.
    AA[m:m+n,:n]=np.eye(n)
    AA[m+n:m+2*n,:n]=-np.eye(n)
    if r: AA[m+2*n:,:n]=-Acon
    bb=np.concatenate([offsets,lb,-ub,-bcon])
    q=np.append(c,1.)
    H=np.zeros((n+1,n+1))
    H[np.arange(n),np.arange(n)]=kappa
    return q,H,AA,bb


def solve_master_ipm(c,slopes,offsets,lb,ub,Acon,bcon,kappa,maxit=80,tol=1e-9):
    n=len(c)
    q,H,AA,bb=build_master_ipm(c,slopes,offsets,lb,ub,Acon,bcon,kappa)
    x0=.5*(lb+ub)
    if len(bcon) and np.any(Acon@x0>bcon):
        # The supplied lower bound is a feasible initial point in all
        # benchmark families. Interior feasibility is NOT required for IPM.
        x0=lb.copy()
    t0=float(np.max(offsets+slopes@x0))+1.
    return _solve_ipm(q,H,AA,bb,np.append(x0,t0),tol=tol,maxit=maxit)
