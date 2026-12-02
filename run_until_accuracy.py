#!/usr/bin/env python3
"""Stream SD iterations until the TRUE relative error reaches a chosen target..
"""

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np

from sd_python import benchmark_problems
from sd_python.master import MasterOptions, MasterUnavailable, model_value, solve_master
from sd_python.sd import _cuts, _make_anchor, _prune, _same


TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)
RUN_FIELDS = (
    'problem', 'method', 'seed', 'kappa_factor', 'kappa', 'kappa_original',
    'status', 'iterations', 'wall_seconds', 'evaluation_seconds',
    'last_Finc', 'Fstar', 'last_relative_error', 'last_relative_error_percent',
    'final_cut_count', 'final_vertex_count', 'incumbent_changes',
    'master_ipm_ok', 'master_approximate', 'master_unsafe',
    'master_unavailable', 'error_message',
)
HIT_FIELDS = (
    'problem', 'method', 'seed', 'kappa_factor', 'kappa', 'tolerance',
    'tolerance_percent', 'reached', 'first_k', 'first_wall_seconds',
    'first_evaluation_seconds', 'Finc', 'Fstar', 'true_relative_error',
    'true_error_percent', 'run_status',
)
TRACE_FIELDS = (
    'problem', 'method', 'seed', 'kappa_factor', 'k', 'wall_seconds',
    'evaluation_seconds', 'Finc', 'Fstar', 'true_relative_error',
    'true_error_percent', 'model_trial', 'model_incumbent',
    'cut_count', 'vertex_count', 'incumbent_updated', 'new_thresholds',
    'incumbent_x', 'previous_master_classification',
)
EVENT_FIELDS = HIT_FIELDS[:-1]


def _append_writer(path, fields, stack):
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    handle = stack.enter_context(path.open('a', newline='', encoding='utf-8'))
    writer = csv.DictWriter(handle, fieldnames=fields)
    if is_new:
        writer.writeheader()
        handle.flush()
    return handle, writer


def _write_csv(path, rows, fields):
    """Write an aggregate snapshot atomically, without modifying raw traces."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in fields})
    os.replace(tmp, path)


def _read_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def _run_key(row):
    return (row['problem'], row['method'], str(row['seed']),
            format(float(row['kappa_factor']), '.12g'))


def _tag(p, method, seed, fraction):
    safe = re.sub(r'[^A-Za-z0-9_.-]', '_', p.name)
    return f'{safe}_seed{seed}_{method}_kfactor{fraction:g}'


def _number_mean(rows, field):
    vals = [float(r[field]) for r in rows if r.get(field) not in (None, '')]
    return mean(vals) if vals else float('nan')


def _number_std(rows, field):
    vals = [float(r[field]) for r in rows if r.get(field) not in (None, '')]
    return stdev(vals) if len(vals) > 1 else float('nan')


def summarize(folder):
    """Rebuild compact tables from the append-only per-run records."""
    runs = _read_csv(folder / 'runs.csv')
    hits = _read_csv(folder / 'first_hits.csv')
    grouped = defaultdict(list)
    for row in runs:
        grouped[(row['problem'], row['method'], row['kappa_factor'])].append(row)
    summary = []
    for (problem, method, fraction), items in sorted(grouped.items()):
        successful = [r for r in items if r['status'] == 'target_reached']
        summary.append(dict(problem=problem, method=method,
            kappa_factor=fraction, observed_runs=len(items),
            reached_final_target=len(successful),
            not_reached=len(items)-len(successful),
            mean_final_k=_number_mean(successful, 'iterations'),
            mean_full_wall_seconds=_number_mean(successful, 'wall_seconds'),
            mean_final_error_percent=_number_mean(successful, 'last_relative_error_percent'),
            total_master_approximate=sum(int(r['master_approximate']) for r in items),
            total_master_unavailable=sum(int(r['master_unavailable']) for r in items)))
    _write_csv(folder / 'summary_by_variant.csv', summary,
        ('problem', 'method', 'kappa_factor', 'observed_runs',
         'reached_final_target', 'not_reached', 'mean_final_k',
         'mean_full_wall_seconds', 'mean_final_error_percent',
         'total_master_approximate', 'total_master_unavailable'))

    grouped = defaultdict(list)
    for row in hits:
        grouped[(row['problem'], row['method'], row['kappa_factor'],
                 row['tolerance'])].append(row)
    summary_hits = []
    for (problem, method, fraction, tol), items in sorted(grouped.items()):
        reached = [r for r in items if r['reached'] == 'True']
        summary_hits.append(dict(problem=problem, method=method,
            kappa_factor=fraction, tolerance=tol, observed_runs=len(items),
            reached=len(reached), not_reached=len(items)-len(reached),
            mean_first_k=_number_mean(reached, 'first_k'),
            sd_first_k=_number_std(reached, 'first_k'),
            mean_first_wall_seconds=_number_mean(reached, 'first_wall_seconds'),
            sd_first_wall_seconds=_number_std(reached, 'first_wall_seconds')))
    _write_csv(folder / 'summary_by_tolerance.csv', summary_hits,
        ('problem', 'method', 'kappa_factor', 'tolerance', 'observed_runs',
         'reached', 'not_reached', 'mean_first_k', 'sd_first_k',
         'mean_first_wall_seconds', 'sd_first_wall_seconds'))


def _run_one(p, method, fraction, kappa, seed, args, events_file,
             event_writer):

    tag = _tag(p, method, seed, fraction)
    trace_path = args.outdir / 'histories' / f'{tag}.csv'
    if trace_path.exists():
        raise RuntimeError(f'Existing history without a completed run: {trace_path}. '
                           'Select a fresh --outdir to avoid overwriting it.')

    rng = np.random.default_rng(seed)
    xk = np.asarray(p.x0, dtype=float).copy()
    xbar = xk.copy()
    n = len(xk)
    if (np.any(xk < p.lb - 1e-9) or np.any(xk > p.ub + 1e-9)
            or np.any(p.A @ xk > p.b + 1e-8)):
        raise ValueError('Infeasible initial decision')
    if kappa > p.kappa + 1e-10:
        raise ValueError('Curvature factor exceeds the original valid bound')

    V, vset, anchors = [], set(), []
    prev = None
    row_capacity, vertex_capacity = 32, 16
    omega = np.empty((row_capacity, p.T.shape[0]), dtype=float)
    G = np.empty((row_capacity, vertex_capacity), dtype=float)
    hit = {}
    ninc = n_ok = n_approx = n_unsafe = n_unavailable = 0
    total_eval_s = 0.0
    k = 0
    completed_k = 0
    last_F = float('nan')
    last_err = float('nan')
    last_cuts = last_vertices = 0
    prev_master_class = ''
    status = 'running'
    error_message = ''
    started = perf_counter()

    mopts = MasterOptions(policy=args.master_policy,
        max_iter=args.master_max_iter, ipm_tol=args.master_ipm_tol,
        feas_atol=args.master_feas_atol, feas_rtol=args.master_feas_rtol,
        epi_repair_rtol=args.master_epi_repair_rtol, warn_approximate=False)

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open('x', newline='', encoding='utf-8') as trace_file:
        trace = csv.DictWriter(trace_file, fieldnames=TRACE_FIELDS)
        trace.writeheader()
        try:
            while True:
                k += 1
                w = np.asarray(p.sample(rng), dtype=float).reshape(-1)
                if w.size != p.T.shape[0] or not np.isfinite(w).all():
                    raise ValueError('Invalid sampled scenario')
                v0 = len(V)
                for pt in (xk, xbar):
                    pi = np.asarray(p.dual(pt, w), dtype=float).reshape(-1)
                    if pi.size != w.size or not np.isfinite(pi).all():
                        raise ValueError('Invalid dual vertex')
                    key = tuple(float(v) for v in pi)
                    if key not in vset:
                        vset.add(key)
                        V.append(pi.copy())
                nv = len(V)
                if k > row_capacity or nv > vertex_capacity:
                    while k > row_capacity:
                        row_capacity *= 2
                    while nv > vertex_capacity:
                        vertex_capacity *= 2
                    new_omega = np.empty((row_capacity, p.T.shape[0]), float)
                    new_G = np.empty((row_capacity, vertex_capacity), float)
                    if k > 1:
                        new_omega[:k-1] = omega[:k-1]
                        if v0:
                            new_G[:k-1, :v0] = G[:k-1, :v0]
                    omega, G = new_omega, new_G
                omega[k-1] = w
                vv = np.asarray(V)
                if nv > v0:
                    G[:k, v0:nv] = omega[:k] @ vv[v0:nv].T
                if v0:
                    G[k-1, :v0] = vv[:v0] @ w

                for anchor in anchors:
                    h = vv @ (p.T @ anchor.x)
                    if nv > v0 and k > 1:
                        score = G[:k-1, v0:nv] - h[v0:][None, :]
                        best = np.max(score, axis=1)
                        ids = np.argmax(score, axis=1) + v0
                        improve = best > anchor.best_value
                        anchor.best_value[improve] = best[improve]
                        anchor.best_index[improve] = ids[improve]
                    scores = G[k-1, :nv] - h
                    ix = int(np.argmax(scores))
                    anchor.best_index = np.append(anchor.best_index, ix)
                    anchor.best_value = np.append(anchor.best_value, scores[ix])
                for pt in (xk, xbar):
                    if not any(_same(pt, a.x, args.duplicate_tol) for a in anchors):
                        anchors.append(_make_anchor(pt, vv, G, p.T, k))
                cuts = _cuts(anchors, vv, omega, k, p.T)
                ftrial = model_value(xk, p.c, cuts, kappa)
                fold = model_value(xbar, p.c, cuts, kappa)
                accepted = False
                if prev is not None:
                    oldgap = (model_value(xk, p.c, prev, kappa)
                              - model_value(xbar, p.c, prev, kappa))
                    accepted = (ftrial-fold) < args.r * oldgap
                    if accepted:
                        xbar = xk.copy()
                        ninc += 1
                prev = cuts
                mincumbent = model_value(xbar, p.c, cuts, kappa)
                last_cuts, last_vertices = len(anchors), nv

                # This ONLINE evaluation is the actual stopping test. Time for
                # evaluation counts toward the reported wall-clock first hit.
                te = perf_counter()
                last_F = float(p.exact_F(xbar))
                total_eval_s += perf_counter() - te
                difference = last_F - p.Fstar
                if difference < -1e-6 * max(1.0, abs(p.Fstar)):
                    raise ValueError('F(xbar) is significantly below the Fstar reference')
                last_err = max(0.0, difference) / abs(p.Fstar)
                completed_k = k
                tick = perf_counter() - started
                new_hits = []
                for tol in args.targets:
                    if tol not in hit and last_err <= tol:
                        entry = dict(problem=p.name, method=method, seed=seed,
                            kappa_factor=fraction, kappa=kappa,
                            tolerance=tol, tolerance_percent=tol*100,
                            reached=True, first_k=k,
                            first_wall_seconds=tick,
                            first_evaluation_seconds=total_eval_s,
                            Finc=last_F, Fstar=p.Fstar,
                            true_relative_error=last_err,
                            true_error_percent=100*last_err)
                        hit[tol] = entry
                        new_hits.append(f'{tol:g}')
                        event_writer.writerow(entry)
                        events_file.flush()
                        os.fsync(events_file.fileno())
                        print(f'  [HIT] tol={tol:g} k={k} '
                              f'time={tick:.3f}s error={100*last_err:.6g}%',
                              flush=True)

                # Every first hit is recorded, even when --trace-every > 1.
                ending_for_safety = (
                    (args.max_iterations > 0 and k >= args.max_iterations)
                    or (args.max_wall_seconds > 0 and tick >= args.max_wall_seconds)
                )

                if (
                    k == 1
                    or k % args.trace_every == 0
                    or new_hits
                    or ending_for_safety
                ):
                    trace.writerow(
                        dict(
                            problem=p.name,
                            method=method,
                            seed=seed,
                            kappa_factor=fraction,
                            k=k,
                            wall_seconds=tick,
                            evaluation_seconds=total_eval_s,
                            Finc=last_F,
                            Fstar=p.Fstar,
                            true_relative_error=last_err,
                            true_error_percent=100 * last_err,
                            model_trial=ftrial,
                            model_incumbent=mincumbent,
                            cut_count=last_cuts,
                            vertex_count=nv,
                            incumbent_updated=accepted,
                            new_thresholds=';'.join(new_hits),
                            incumbent_x=json.dumps(xbar.tolist()),
                            previous_master_classification=prev_master_class,
                        ) # type: ignore
                    )
                if new_hits or k % args.flush_every == 0:
                    trace_file.flush()

                # Stop only at FIRST attainment of the strictest chosen target.
                if args.targets[-1] in hit:
                    status = 'target_reached'
                    break
                if args.max_iterations and k >= args.max_iterations:
                    status = 'censored_max_iterations'
                    break
                if args.max_wall_seconds and tick >= args.max_wall_seconds:
                    status = 'censored_max_wall_seconds'
                    break
                if args.log_every and k % args.log_every == 0:
                    print(f'  [PROGRESS] k={k} error={100*last_err:.5g}% '
                          f'wall={tick:.1f}s approx_masters={n_approx}',flush=True)

                try:
                    result = solve_master(p, cuts, kappa, mopts, iteration=k)
                except MasterUnavailable as exc:
                    n_unavailable += 1
                    error_message = str(exc)
                    status = 'master_unavailable'
                    break
                label = result.diagnostic['classification']
                prev_master_class = label
                n_ok += label == 'ipm_ok'
                n_approx += label == 'approximate'
                n_unsafe += label == 'unsafe_legacy'
                if label != 'ipm_ok' and (n_approx + n_unsafe <= 3 or k % 1000 == 0):
                    print(f'  [MASTER] k={k} {label} '
                          f'({result.diagnostic["termination"]})', flush=True)
                xnew = result.x
                if not args.no_prune and len(anchors) > args.amax:
                    anchors = _prune(anchors, cuts, xnew, xbar, kappa,
                                     args.amax, args.duplicate_tol)
                xk = xnew.copy()
        except KeyboardInterrupt:
            status = 'interrupted'
            print(f'  [INTERRUPTED] k={k}; partial records saved.', flush=True)
        except Exception as exc:
            status = 'error'
            error_message = f'{type(exc).__name__}: {exc}'
            print(f'  [ERROR] {error_message}', flush=True)
        finally:
            trace_file.flush()

    result = dict(problem=p.name, method=method, seed=seed,
        kappa_factor=fraction, kappa=kappa, kappa_original=p.kappa,
        status=status, iterations=completed_k,
        wall_seconds=perf_counter()-started,
        evaluation_seconds=total_eval_s, last_Finc=last_F, Fstar=p.Fstar,
        last_relative_error=last_err, last_relative_error_percent=100*last_err,
        final_cut_count=last_cuts, final_vertex_count=last_vertices,
        incumbent_changes=ninc, master_ipm_ok=n_ok,
        master_approximate=n_approx, master_unsafe=n_unsafe,
        master_unavailable=n_unavailable, error_message=error_message)
    first_hits = []
    for tol in args.targets:
        row = hit.get(tol, dict(problem=p.name, method=method, seed=seed,
            kappa_factor=fraction, kappa=kappa,
            tolerance=tol, tolerance_percent=tol*100,
            reached=False, first_k='', first_wall_seconds='',
            first_evaluation_seconds='', Finc='', Fstar=p.Fstar,
            true_relative_error='', true_error_percent=''))
        first_hits.append(dict(row, run_status=status))
    return result, first_hits


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('baseline', 'kappa', 'both'), default='baseline')
    ap.add_argument('--seed', type=int, default=12421,
                    help='First of consecutive seeds')
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--problem', default='',
                    help='Optional case-insensitive substring to select a problem')
    ap.add_argument('--factors', default='1.0,0.8,0.6,0.4,0.2',
                    help='Quadratic curvature fractions for kappa/both mode')
    ap.add_argument('--targets', default='1e-2,1e-3,1e-4,1e-5',
                    help='Comma-separated first-hit targets; stop at the smallest')
    ap.add_argument('--outdir', type=Path, default=Path('results/online_accuracy'))
    ap.add_argument('--r', type=float, default=0.2)
    ap.add_argument('--amax', type=int, default=100)
    ap.add_argument('--no-prune', action='store_true')
    ap.add_argument('--master-policy', choices=('strict', 'python_like', 'legacy_python'),
                    default='python_like')
    ap.add_argument('--master-max-iter', type=int, default=80)
    ap.add_argument('--master-ipm-tol', type=float, default=1e-9)
    ap.add_argument('--master-feas-atol', type=float, default=1e-5)
    ap.add_argument('--master-feas-rtol', type=float, default=1e-8)
    ap.add_argument('--master-epi-repair-rtol', type=float, default=1e-7)
    ap.add_argument('--duplicate-tol', type=float, default=1e-12)
    ap.add_argument('--trace-every', type=int, default=1,
                    help='Save trajectory every k iterations; hits always saved')
    ap.add_argument('--flush-every', type=int, default=200)
    ap.add_argument('--log-every', type=int, default=1000)
    ap.add_argument('--max-iterations', type=int, default=0,
                    help='Optional safety censoring limit; 0 means no limit')
    ap.add_argument('--max-wall-seconds', type=float, default=0,
                    help='Optional per-run wall-time censoring limit; 0 means no limit')
    ap.add_argument('--summarize-only', action='store_true',
                    help='Only rebuild summary tables from existing CSV files')
    args = ap.parse_args(argv)
    if args.summarize_only:
        return args
    try:
        factors = [float(v.strip()) for v in args.factors.split(',') if v.strip()]
        targets = [float(v.strip()) for v in args.targets.split(',') if v.strip()]
    except ValueError:
        ap.error('Invalid --factors or --targets')
    if not factors or len(factors) != len(set(factors)) or any(
            not (0 < f <= 1) for f in factors):
        ap.error('--factors must be distinct values in (0,1]')
    args.factors = factors
    if (not targets or len(targets) != len(set(targets))
            or any(not (math.isfinite(t) and 0 < t < 1) for t in targets)):
        ap.error('--targets must contain distinct positive tolerances below 1')
    args.targets = tuple(sorted(targets, reverse=True))
    if (args.reps < 1 or args.amax < 1 or not 0 < args.r < 1 or
            args.master_max_iter < 1 or args.trace_every < 1 or
            args.flush_every < 1 or args.log_every < 0 or
            args.max_iterations < 0 or args.max_wall_seconds < 0):
        ap.error('Invalid iteration, logging, master, or SD parameter')
    if args.mode == 'both' and 1.0 not in args.factors:
        ap.error('For --mode both the curvature factors must include 1.0')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.summarize_only:
        summarize(args.outdir)
        print(f'Summaries updated in {args.outdir.resolve()}')
        return 0

    problems = [p for p in benchmark_problems()
                if args.problem.lower() in p.name.lower()]
    if not problems:
        raise SystemExit('No matching benchmark problem')
    config = dict(mode=args.mode, seed=args.seed, reps=args.reps,
        problems=[p.name for p in problems], factors=(args.factors if
        args.mode != 'baseline' else None), r=args.r, Amax=args.amax,
        prune=not args.no_prune, master_policy=args.master_policy,
        master_max_iter=args.master_max_iter, master_ipm_tol=args.master_ipm_tol,
        master_feas_atol=args.master_feas_atol,
        master_feas_rtol=args.master_feas_rtol,
        master_epi_repair_rtol=args.master_epi_repair_rtol,
        duplicate_tol=args.duplicate_tol, trace_every=args.trace_every,
        flush_every=args.flush_every, max_iterations=args.max_iterations,
        max_wall_seconds=args.max_wall_seconds, tolerances=args.targets,
        stopping=('online_first_true_error_le_1e-5' if args.targets == TARGETS
                  else f'online_first_true_error_le_{args.targets[-1]:g}'))
    args.outdir.mkdir(parents=True, exist_ok=True)
    manifest = args.outdir / 'configuration.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != json.loads(
                json.dumps(config)):
            raise SystemExit('Output configuration differs. Choose a fresh --outdir.')
    elif (args.outdir / 'runs.csv').exists():
        raise SystemExit('Found runs.csv without a configuration manifest.')
    else:
        manifest.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    done = {_run_key(row) for row in _read_csv(args.outdir / 'runs.csv')}
    with ExitStack() as stack:
        runs_file, runs_writer = _append_writer(args.outdir / 'runs.csv', RUN_FIELDS, stack)
        hits_file, hits_writer = _append_writer(args.outdir / 'first_hits.csv', HIT_FIELDS, stack)
        events_file, events_writer = _append_writer(
            args.outdir / 'first_hit_events.csv', EVENT_FIELDS, stack)
        nvariants = (2 if args.mode == 'baseline' else len(args.factors)
                     if args.mode == 'kappa' else len(args.factors)+1)
        print(f'Online stopping at {args.targets[-1]:g}; no fixed N. '
              f'Planned runs={len(problems)*args.reps*nvariants}.', flush=True)
        print(f'First hits recorded for {args.targets}; '
              'full wall time includes online objective evaluations.', flush=True)
        if not args.max_iterations and not args.max_wall_seconds:
            print('WARNING: no safety limit. A seed may run indefinitely. '
                  'Ctrl+C records an interrupted run.', flush=True)
        interrupted = False
        for p in problems:
            for seed in range(args.seed, args.seed+args.reps):
                if args.mode == 'baseline':
                    variants = [('linear', 0., 0.),
                                ('quadratic', 1., p.kappa)]
                elif args.mode == 'kappa':
                    variants = [('quadratic', f, p.kappa*f)
                                for f in args.factors]
                else:
                    variants = [('linear', 0., 0.)] + [
                        ('quadratic', f, p.kappa*f) for f in args.factors]
                for method, fraction, kap in variants:
                    key = (p.name, method, str(seed), format(fraction, '.12g'))
                    if key in done:
                        continue
                    print(f'[RUN] {p.name} | {method} | seed={seed} | '
                          f'kappa_factor={fraction:g}', flush=True)
                    rec, rec_hits = _run_one(p, method, fraction, kap, seed,
                                             args, events_file, events_writer)
                    runs_writer.writerow(rec)
                    for h in rec_hits:
                        hits_writer.writerow(h)
                    runs_file.flush()
                    hits_file.flush()
                    os.fsync(runs_file.fileno())
                    os.fsync(hits_file.fileno())
                    done.add(key)
                    print(f'  [END] {rec["status"]} k={rec["iterations"]} '
                          f'wall={rec["wall_seconds"]:.3f}s '
                          f'approx_masters={rec["master_approximate"]}',flush=True)
                    summarize(args.outdir)
                    if rec['status'] == 'interrupted':
                        interrupted = True
                        break
                if interrupted:
                    break
            if interrupted:
                break
    print(f'Results stored in: {args.outdir.resolve()}')
    return 130 if interrupted else 0


if __name__ == '__main__':
    sys.exit(main())
