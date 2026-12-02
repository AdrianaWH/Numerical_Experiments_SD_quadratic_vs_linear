"""Stochastic-decomposition epigraph master, one IPM solve, explicit acceptance
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import re
import warnings
import numpy as np
from .ipm import solve_master_ipm


@dataclass
class CutModel:
    anchors: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    def __post_init__(self):
        self.anchors=np.asarray(self.anchors,float)
        self.alpha=np.asarray(self.alpha,float)
        self.beta=np.asarray(self.beta,float)


@dataclass
class MasterOptions:
    policy: str = 'python_like' # strict, python_like, legacy_python
    max_iter: int = 80
    ipm_tol: float = 1e-9
    feas_atol: float = 1e-5
    feas_rtol: float = 1e-8
    epi_repair_rtol: float = 1e-7
    warn_approximate: bool = True


@dataclass
class MasterResult:
    x: np.ndarray
    t: float
    diagnostic: dict


class MasterUnavailable(RuntimeError):
    def __init__(self,reason,diagnostic):
        super().__init__(reason)
        self.diagnostic=diagnostic


def model_value(x,c,cuts,kappa):
    x=np.asarray(x,float)
    values=cuts.alpha+cuts.beta@x
    if kappa:
        values=values+0.5*kappa*np.sum((cuts.anchors-x)**2,axis=1)
    return float(c@x+np.max(values))


def cut_to_epigraph(cuts,kappa):
    offsets=cuts.alpha+0.5*kappa*np.sum(cuts.anchors**2,axis=1)
    slopes=cuts.beta-kappa*cuts.anchors
    return offsets,slopes


def export_master_snapshot(directory,p,cuts,kappa,iteration,scenarios,vertices):
    """Julia-compatible CSV snapshot; usable by audit_master_python.py."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    offsets,slopes=cut_to_epigraph(cuts,kappa)
    data={'c':p.c,'lb':p.lb,'ub':p.ub,'A':p.A,'b':p.b,'T':p.T,
          'anchors':cuts.anchors,'alpha':cuts.alpha,'beta':cuts.beta,
          'offsets':offsets,'slopes':slopes,
          'scenarios':scenarios[:iteration], 'vertices':np.asarray(vertices)}
    for name,arr in data.items():
        arr=np.asarray(arr,float)
        if arr.size:np.savetxt(directory/f'{name}.csv',arr,delimiter=',',fmt='%.17g')
        else:(directory/f'{name}.csv').write_text('')
    (directory/'metadata.txt').write_text(
        f'problem={p.name}\niteration={iteration}\nkappa={kappa:.17g}\n'
        f'n={len(p.c)}\nmcut={len(cuts.alpha)}\ncoupling_rows={len(p.b)}\n'
        f'scenario_rows={iteration}\n')
    return directory


def solve_master(p,cuts,kappa,options=None,iteration=0,snapshot=None):
    options=options or MasterOptions()
    if options.policy not in ('strict','python_like','legacy_python'):
        raise ValueError('unknown master policy')
    if kappa<0 or len(cuts.alpha)<1:raise ValueError('bad cuts or curvature')
    offsets,slopes=cut_to_epigraph(cuts,kappa)
    if snapshot is not None:
        export_master_snapshot(snapshot['dir'],p,cuts,kappa,iteration,
                               snapshot['scenarios'],snapshot['vertices'])
    result=solve_master_ipm(p.c,slopes,offsets,p.lb,p.ub,p.A,p.b,kappa,
                            maxit=options.max_iter,tol=options.ipm_tol)
    z=result.z;n=len(p.c)
    diagnostic={'iteration':iteration,'solver':'python_ipm','termination':result.status,
                'ipm_iterations':result.iterations,'ipm_dual_scaled':result.rd_scaled,
                'ipm_primal_scaled':result.rp_scaled,'ipm_complementarity_scaled':result.mu_scaled,
                'status_message':result.message,'policy':options.policy,
                'accepted':False,'classification':'no_solution','epigraph_repaired':False,
                'bound_res':float('nan'),'linear_res':float('nan'),
                'epi_res':float('nan'),'epi_slack':float('nan'),
                'objective_absdiff':float('nan'), 'solver_obj':float('nan'),
                'model_obj':float('nan'),'epigraph_relative_residual':float('nan')}
    if z.shape!=(n+1,) or not np.all(np.isfinite(z)):
        raise MasterUnavailable('IPM returned no finite primal vector',diagnostic)
    x=z[:n].copy();t=float(z[n])
    required=float(np.max(offsets+slopes@x))
    bound=max(0.,float(np.max(p.lb-x)),float(np.max(x-p.ub)))
    Ax=p.A@x
    linear=max(0.,float(np.max(Ax-p.b))) if len(p.b) else 0.
    epi=max(0.,required-t);epi_slack=max(0.,t-required)
    bscale=max(1.,float(np.max(np.abs(p.lb))),float(np.max(np.abs(p.ub))),float(np.max(np.abs(x))))
    lscale=max(1.,float(np.max(np.abs(p.b))),float(np.max(np.abs(Ax)))) if len(p.b) else 1.
    escale=max(1.,abs(required),abs(t))
    limitb=options.feas_atol+options.feas_rtol*bscale
    limitl=options.feas_atol+options.feas_rtol*lscale
    limite=options.feas_atol+options.feas_rtol*escale
    correction_limit=max(limite,options.epi_repair_rtol*escale)
    direct=model_value(x,p.c,cuts,kappa)
    rawobj=float(p.c@x+t+.5*kappa*(x@x))
    diff=abs(direct-rawobj)
    feasible_x=bound<=limitb and linear<=limitl
    repaired=feasible_x and epi>limite and epi<=correction_limit
    within=feasible_x and (epi<=limite or repaired)
    if options.policy=='strict':
        accepted=(result.status=='ok' and feasible_x and epi<=limite
                  and diff <= 1e-5+1e-7*max(1.,abs(direct),abs(rawobj)))
    elif options.policy=='python_like':
        accepted=(within and result.status in ('ok','maxit','linear_system_error'))
    else:
        accepted=True
    if accepted:
        classification=('ipm_ok' if result.status=='ok' and not repaired and within
                        else ('unsafe_legacy' if not within else 'approximate'))
    else:
        classification='rejected'
    diagnostic.update(classification=classification,accepted=bool(accepted),
         bound_res=bound,linear_res=linear,epi_res=epi,epi_slack=epi_slack,
         feas_bound_tol=limitb,feas_linear_tol=limitl,feas_epi_tol=limite,
         epigraph_repair_limit=correction_limit,epigraph_relative_residual=epi/escale,
         objective_absdiff=diff,solver_obj=rawobj,model_obj=direct,
         epigraph_repaired=bool(repaired and accepted),
         x_feasible=feasible_x,ipm_converged=result.status=='ok')
    if snapshot is not None:
        directory=Path(snapshot['dir'])
        np.savetxt(directory/'python_solution.csv',z,delimiter=',',fmt='%.17g')
        (directory/'solver_status_python.txt').write_text(''.join(f'{k}={v}\n' for k,v in diagnostic.items()))
    if not accepted:
        raise MasterUnavailable(f'IPM {result.status}: bound={bound:g}/{limitb:g}, '
           f'linear={linear:g}/{limitl:g}, epi={epi:g}/{limite:g}',diagnostic)
    if options.warn_approximate and classification!='ipm_ok':
        warnings.warn(f'Approximate master k={iteration} status={result.status} '
             f'classification={classification}, epi={epi:.3g}, '
             f'bound={bound:.3g}, coupling={linear:.3g}',RuntimeWarning,stacklevel=2)
    return MasterResult(x,float(max(t,required)),diagnostic)
