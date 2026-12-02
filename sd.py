"""Single stochastic-decomposition implementation for affine/quadratic cuts.
"""
from dataclasses import dataclass, field
from time import perf_counter
from pathlib import Path
import numpy as np
from .master import CutModel, MasterOptions, MasterUnavailable, model_value, solve_master


@dataclass
class SDOptions:
    N:int=1000
    kappa:float=0.
    r:float=.2
    prune:bool=True
    Amax:int=100
    duplicate_tol:float=1e-12
    debug_cache:bool=False
    log_every:int=0
    allow_uncertified_curvature:bool=False
    master:MasterOptions=field(default_factory=MasterOptions)
    audit_iterations:tuple=()
    audit_dir:str=''
    audit_prefix:str=''
    warn_every_master:bool=False


@dataclass
class RunResult:
    ok:bool
    N:int
    requested_N:int
    kappa:float
    r:float
    stop_reason:str
    master_policy:str
    master_events:list
    master_ipm_ok:int
    master_approximate:int
    master_unsafe:int
    master_unavailable:int
    xinitial:np.ndarray
    xcandidate:np.ndarray
    xincumbent:np.ndarray
    candidates:np.ndarray
    incumbents:np.ndarray
    mtrial:np.ndarray
    mincumbent:np.ndarray
    accepted:np.ndarray
    elapsed:np.ndarray
    cut_counts:np.ndarray
    vertex_counts:np.ndarray
    incumbent_changes:int
    model:CutModel
    vertices:np.ndarray


@dataclass
class _Anchor:
    x:np.ndarray
    best_index:np.ndarray
    best_value:np.ndarray


def _same(a,b,tol):
    return bool(np.all(np.abs(a-b)<tol))


def _make_anchor(x,V,G,T,k):
    h=V@(T@x)
    score=G[:k,:len(V)]-h[None,:]
    idx=np.argmax(score,axis=1)
    value=score[np.arange(k),idx]
    return _Anchor(np.asarray(x,float).copy(),idx,value)


def _cuts(anchors,V,omega,k,T):
    anchors_arr=np.stack([a.x for a in anchors])
    alphas=np.empty(len(anchors))
    betas=np.empty((len(anchors),T.shape[1]))
    for i,a in enumerate(anchors):
        # Reconstruct with the stored argmax indices
        pi=V[a.best_index[:k]]
        alphas[i]=float(np.sum(pi*omega[:k],axis=1).mean())
        betas[i]=-pi.mean(axis=0)@T
    return CutModel(anchors_arr,alphas,betas)


def recompute_cuts_bruteforce(anchors,V,omega,k,T):
    """Independent full reconstruction, O(anchors * samples * vertices)."""
    if isinstance(anchors,list):
        arr=np.stack([a.x if isinstance(a,_Anchor) else a for a in anchors])
    else: arr=np.asarray(anchors,float)
    A=[]
    for x in arr:
        score=(omega[:k]-(T@x)[None,:]) @ V.T
        ids=np.argmax(score,axis=1)
        A.append(_Anchor(x.copy(),ids,np.max(score,axis=1)))
    return _cuts(A,V,omega,k,T)


def _prune(anchors,cuts,xnew,xbar,kappa,Amax,tol):
    if len(anchors)<=Amax:return anchors
    vals=cuts.alpha+cuts.beta@xnew+0.5*kappa*np.sum((cuts.anchors-xnew)**2,axis=1)
    slack=np.max(vals)-vals
    for i,a in enumerate(anchors):
        if _same(a.x,xbar,tol):slack[i]=-1.
    order=np.lexsort((np.arange(len(anchors)),slack))[:Amax]
    return [anchors[i] for i in sorted(order)]


def run_sd(p,scenarios,options=None,x0=None):
    options=options or SDOptions(N=len(scenarios))
    N=options.N;kappa=float(options.kappa);r=options.r
    if N<1 or kappa<0 or not 0<r<1 or options.Amax<1:
        raise ValueError('Invalid SD options')
    if kappa>p.kappa+1e-10 and not options.allow_uncertified_curvature:
        raise ValueError(f'kappa={kappa} exceeds valid curvature bound {p.kappa}')
    omega=np.asarray(scenarios,float)
    if omega.shape!=(N,p.T.shape[0]) or not np.isfinite(omega).all():
        raise ValueError('Expected finite scenarios array N x dimension(omega)')
    xk=np.asarray(p.x0 if x0 is None else x0,float).copy()
    if (np.any(xk<p.lb-1e-9) or np.any(xk>p.ub+1e-9)
            or np.any(p.A@xk>p.b+1e-8)):
        raise ValueError('Infeasible initial point')
    xinitial=xk.copy();xbar=xk.copy()
    V=[];vset=set();anchors=[];prev=None
    capacity=16;G=np.empty((N,capacity),float)
    candidates=np.empty((N,len(xk)))
    incumbents=np.empty((N,len(xk)))
    mtrial=np.empty(N);mincumbent=np.empty(N)
    accepted=np.zeros(N,bool);elapsed=np.empty(N)
    cut_counts=np.empty(N,int);vertex_counts=np.empty(N,int)
    events=[];ninc=0;finished=0;stop_reason='budget_N_reached_no_stopping_test';stopped=False
    t0=perf_counter();lastcuts=None
    for k in range(1,N+1):
        finished=k;w=omega[k-1];v0=len(V)
        for pt in (xk,xbar):
            pi=np.asarray(p.dual(pt,w),float).reshape(-1)
            if pi.size!=p.T.shape[0] or not np.isfinite(pi).all():
                raise ValueError('Dual oracle returned invalid vertex')
            key=tuple(float(v) for v in pi)
            if key not in vset:
                vset.add(key);V.append(pi.copy())
        nv=len(V)
        if nv>capacity:
            while capacity<nv:capacity*=2
            bigger=np.empty((N,capacity),float)
            if v0:bigger[:k-1,:v0]=G[:k-1,:v0]
            G=bigger
        vv=np.asarray(V)
        if nv>v0:
            G[:k,v0:nv]=omega[:k]@vv[v0:nv].T
        if v0:
            G[k-1,:v0]=vv[:v0]@w
        # Existing anchors: update argmax for old samples if V was expanded.
        # Then set the argmax for the current sample using all known vertices.
        for a in anchors:
            h=vv@(p.T@a.x)
            if nv>v0 and k>1:
                score=G[:k-1,v0:nv]-h[v0:][None,:]
                best=np.max(score,axis=1)
                ids=np.argmax(score,axis=1)+v0
                improve=best>a.best_value
                a.best_value[improve]=best[improve]
                a.best_index[improve]=ids[improve]
            scores=G[k-1,:nv]-h
            ix=int(np.argmax(scores))
            a.best_index=np.append(a.best_index,ix)
            a.best_value=np.append(a.best_value,scores[ix])
        for pt in (xk,xbar):
            if not any(_same(pt,a.x,options.duplicate_tol) for a in anchors):
                anchors.append(_make_anchor(pt,vv,G,p.T,k))
        cuts=_cuts(anchors,vv,omega,k,p.T)
        if options.debug_cache:
            brute=recompute_cuts_bruteforce(anchors,vv,omega,k,p.T)
            if not (np.allclose(cuts.alpha,brute.alpha,rtol=1e-10,atol=1e-8)
                    and np.allclose(cuts.beta,brute.beta,rtol=1e-10,atol=1e-8)):
                raise AssertionError(f'Incremental cache mismatch at k={k}')
        ftrial=model_value(xk,p.c,cuts,kappa)
        fold=model_value(xbar,p.c,cuts,kappa)
        acc=False
        if prev is not None:
            oldgap=model_value(xk,p.c,prev,kappa)-model_value(xbar,p.c,prev,kappa)
            acc=(ftrial-fold)<r*oldgap
            if acc:
                xbar=xk.copy();ninc+=1
        prev=cuts
        lastcuts=cuts
        candidates[k-1]=xk
        incumbents[k-1]=xbar
        mtrial[k-1]=ftrial
        mincumbent[k-1]=model_value(xbar,p.c,cuts,kappa)
        accepted[k-1]=acc
        vertex_counts[k-1]=nv

        elapsed[k-1]=perf_counter()-t0
        if options.log_every and (k==1 or k%options.log_every==0 or k==N):
            print(f'{p.name:32s} k={k}/{N} cuts={len(anchors)} '
                  f'vertices={nv} m(inc)={mincumbent[k-1]:.8g} '
                  f'wall={elapsed[k-1]:.3f}s',flush=True)
        if k<N:
            snap=None
            if options.audit_dir and (-1 in options.audit_iterations or k in options.audit_iterations):
                prefix=options.audit_prefix or p.name
                import re
                prefix=re.sub(r'[^A-Za-z0-9_.-]','_',prefix)
                snap={'dir':str(Path(options.audit_dir)/f'{prefix}_k{k:04d}'),
                      'scenarios':omega,'vertices':vv}
            try:
                # Keep all per-master diagnostic rows, don't spam one warning per
                # approximate master unless user explicitly requests it.
                mopts=MasterOptions(**vars(options.master))
                mopts.warn_approximate=options.warn_every_master
                mres=solve_master(p,cuts,kappa,mopts,iteration=k,snapshot=snap)
                xnew=mres.x
                events.append(mres.diagnostic)
                if (not options.warn_every_master and
                    mres.diagnostic['classification']!='ipm_ok' and
                    (sum(e['classification']!='ipm_ok' for e in events)<=3 or k%100==0)):
                    print(f'[WARNING] {p.name} master k={k}: {mres.diagnostic["termination"]} '
                          f'({mres.diagnostic["classification"]}); '
                          f'approximate solves are counted in runs.csv', flush=True)
            except MasterUnavailable as exc:
                events.append(exc.diagnostic)
                stopped=True;stop_reason=str(exc)
                print(f'[PARCIAL] {p.name} k={k}: {stop_reason}',flush=True)
                cut_counts[k-1]=len(anchors)
                break
            if options.prune and len(anchors)>options.Amax:
                anchors=_prune(anchors,cuts,xnew,xbar,kappa,options.Amax,options.duplicate_tol)
            xk=xnew.copy()
        cut_counts[k-1]=len(anchors)
    n_ok=sum(e['classification']=='ipm_ok' for e in events)
    n_ap=sum(e['classification']=='approximate' for e in events)
    n_un=sum(e['classification']=='unsafe_legacy' for e in events)
    
    return RunResult(not stopped,finished,N,kappa,r,stop_reason,options.master.policy,
       events,n_ok,n_ap,n_un,int(stopped),xinitial,xk.copy(),xbar.copy(),
       candidates[:finished].copy(),incumbents[:finished].copy(),
       mtrial[:finished].copy(),mincumbent[:finished].copy(),
       accepted[:finished].copy(),elapsed[:finished].copy(),
       cut_counts[:finished].copy(),vertex_counts[:finished].copy(),ninc,
            lastcuts,np.asarray(V,dtype=float)) # type: ignore
