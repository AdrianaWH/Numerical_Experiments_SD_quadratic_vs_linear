"""Exact expectation and thresholds evaluated EX POST; no stopping during SD."""
from dataclasses import dataclass
import numpy as np


def _gap(F,Fstar):
    delta=F-Fstar
    if delta< -1e-6*max(1.,abs(Fstar)):
        raise RuntimeError(f'Reference inconsistent: objective below Fstar by {-delta:g}')
    return max(0.,delta)


def evaluate_run(p,run,relative_tols=(1e-2,1e-3,1e-4,1e-5),
                 normalized_tols=(1e-2,1e-3)):
    Finc=np.array([p.exact_F(x) for x in run.incumbents],float)
    Ftrial=np.array([p.exact_F(x) for x in run.candidates],float)
    abs_gap=np.array([_gap(v,p.Fstar) for v in Finc])
    trial_gap=np.array([_gap(v,p.Fstar) for v in Ftrial])
    startgap=_gap(p.exact_F(run.xinitial),p.Fstar)
    relative=abs_gap/abs(p.Fstar) if abs(p.Fstar)>1e-14 else np.full(run.N,np.nan)
    normalized=abs_gap/startgap if startgap>1e-12 else np.full(run.N,np.nan)
    targets=[]
    for metric,tols,values,defined in (
         ('relative',relative_tols,relative,abs(p.Fstar)>1e-14),
         ('normalized',normalized_tols,normalized,startgap>1e-12)):
        for tau in tols:
            hit=np.flatnonzero(values<=tau) if defined else []
            found=len(hit)>0
            targets.append(dict(metric=metric,tolerance=float(tau),
                     defined=defined,found=found,
                     first_iteration=int(hit[0])+1 if found else None,
                     first_wall_s=float(run.elapsed[hit[0]]) if found else None,
                     first_value=float(values[hit[0]]) if found else None,
                     final_value=float(values[-1]) if defined else None,
                     final_meets=bool(defined and values[-1]<=tau)))
    return dict(Finc=Finc,Ftrial=Ftrial,abs_gap=abs_gap,trial_gap=trial_gap,
          relative=relative,normalized=normalized,initial_gap=startgap,
          Ffinal=float(Finc[-1]),gap_final=float(abs_gap[-1]),
          rel_final=float(relative[-1]),normalized_final=float(normalized[-1]),
          distance_final=float(np.linalg.norm(run.xincumbent-p.xstar)),
          targets=targets)
