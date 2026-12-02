"""Shared reporting for fixed-budget SD and the paired curvature experiment.

No statistical stopping rule is used. SD always receives its full sample budget
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np

from sd_python import (benchmark_problems, generate_scenarios, SDOptions,
                       MasterOptions, run_sd, evaluate_run)
from sd_python.csv_helpers import read_csv, write_csv, group_rows, print_table


TOLERANCES = (1e-2, 1e-3, 1e-4, 1e-5)
DEFAULT_CHECKPOINTS = '50,100,250,500,1000,1500,2000,2500,5000,10000,20000'


def parser(mode):
    title = ('Original linear/quadratic comparison' if mode == 'budgets'
             else 'Curvature sensitivity with paired training scenarios')
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument('--N', type=int, default=2500, help='Training-scenario budget')
    ap.add_argument('--seed', type=int, default=12421, help='First of consecutive seeds')
    ap.add_argument('--reps', type=int, default=20, help='Number of seeds')
    ap.add_argument('--problem', default='', help='Optional substring of problem name')
    ap.add_argument('--outdir', type=Path, default=Path('results') /
                    ('budgets_N2500' if mode == 'budgets' else 'kappa_N2500'))
    ap.add_argument('--checkpoints', default=DEFAULT_CHECKPOINTS,
                    help='Comma-separated k values for early and intermediate errors')
    ap.add_argument('--r', type=float, default=.2)
    ap.add_argument('--amax', type=int, default=100)
    ap.add_argument('--no-prune', action='store_true')
    ap.add_argument('--master-policy', choices=('strict', 'python_like', 'legacy_python'),
                    default='python_like')
    ap.add_argument('--master-max-iter', type=int, default=80)
    ap.add_argument('--master-ipm-tol', type=float, default=1e-9)
    ap.add_argument('--master-feas-atol', type=float, default=1e-5)
    ap.add_argument('--master-feas-rtol', type=float, default=1e-8)
    ap.add_argument('--master-epi-repair-rtol', type=float, default=1e-7)
    ap.add_argument('--factors', default='1.0,0.8,0.6,0.4,0.2',
                    help='Only for kappa mode: fractions of original curvature')
    ap.add_argument('--include-linear', action='store_true',
                    help='Only for kappa mode: also run kappa=0 linear reference')
    ap.add_argument('--save-histories', action='store_true',
                    help='Optional full per-iteration CSV; can be large for N=20000')
    ap.add_argument('--save-master-logs', action='store_true',
                    help='Optional detailed IPM diagnostics; can be very large')
    ap.add_argument('--plots', action='store_true', help='Plot mean errors at checkpoints')
    ap.add_argument('--log-every', type=int, default=0)
    args = ap.parse_args()
    if args.N < 1 or args.reps < 1 or args.amax < 1 or not (0 < args.r < 1):
        ap.error('N, reps and amax must be positive, and r must be in (0,1)')
    if args.master_max_iter < 1 or args.log_every < 0:
        ap.error('Invalid master iterations or logging period')
    try:
        cp = [int(x.strip()) for x in args.checkpoints.split(',') if x.strip()]
        fs = [float(x.strip()) for x in args.factors.split(',') if x.strip()]
    except ValueError:
        ap.error('Invalid --checkpoints or --factors')
    if not cp or min(cp) < 1 or len(set(cp)) != len(cp):
        ap.error('--checkpoints must contain distinct positive integers')
    if not fs or len(set(fs)) != len(fs) or any(not (0 < f <= 1) for f in fs):
        ap.error('--factors must be distinct fractions in (0,1]')
    args.checkpoints = sorted(set(cp + [args.N]))
    args.factors = fs
    return args


def _first_hit(values, tol):
    hits = np.flatnonzero(np.isfinite(values) & (values <= tol))
    return int(hits[0]) + 1 if len(hits) else None


def _number_stats(values):
    xs = [float(x) for x in values if x is not None and np.isfinite(float(x))]
    return (mean(xs) if xs else float('nan'),
            stdev(xs) if len(xs) > 1 else float('nan'))


def _float_or_none(x):
    return None if x is None or x == '' else float(x)


def _is_yes(x):
    return str(x).lower() in ('true', '1')


def _mean(rows, field):
    return _number_stats(_float_or_none(r.get(field)) for r in rows)[0]


def _std(rows, field):
    return _number_stats(_float_or_none(r.get(field)) for r in rows)[1]


def _setting(args, mode, selected):
    # The manifest prevents accidental reuse of incompatible output folders.
    return dict(mode=mode, N=args.N, seed=args.seed, reps=args.reps,
                problems=[p.name for p in selected], r=args.r, Amax=args.amax,
                pruning=not args.no_prune, master_policy=args.master_policy,
                master_max_iter=args.master_max_iter,
                master_ipm_tol=args.master_ipm_tol,
                master_feas_atol=args.master_feas_atol,
                master_feas_rtol=args.master_feas_rtol,
                master_epi_repair_rtol=args.master_epi_repair_rtol,
                factors=args.factors if mode == 'kappa' else None,
                include_linear=args.include_linear if mode == 'kappa' else True,
                checkpoints=args.checkpoints, tolerances=list(TOLERANCES))


def _load_previous(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'configuration.json'
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding='utf-8'))
        if old != config:
            raise SystemExit('Existing output configuration differs. Choose a new --outdir.')
    elif (folder / 'runs.csv').exists():
        raise SystemExit('Found runs.csv but no manifest; choose a new --outdir.')
    else:
        manifest.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n',
                            encoding='utf-8')
    result = []
    for filename in ('runs.csv', 'thresholds.csv', 'checkpoints.csv'):
        path = folder / filename
        result.append(read_csv(path) if path.exists() and path.stat().st_size else [])
    return result


def _run_key(row):
    return (row['problem'], str(row['seed']), row['method'],
            format(float(row['kappa_factor']), '.12g'))


def _summaries(runs, targets, checkpoints, mode):
    method_rows, target_rows, checkpoint_rows = [], [], []
    for (name, method, fraction), group in group_rows(
            runs, 'problem', 'method', 'kappa_factor').items():
        completed = [r for r in group if _is_yes(r.get('complete'))]
        method_rows.append(dict(problem=name, method=method,
            kappa_factor=fraction, kappa=_mean(group, 'kappa'),
            N=int(group[0]['N_requested']), planned=len(group),
            completed=len(completed), failed_or_partial=len(group)-len(completed),
            mean_final_error_percent=_mean(completed, 'final_relative_error_percent'),
            sd_final_error_percent=_std(completed, 'final_relative_error_percent'),
            mean_final_sd_wall_s=_mean(completed, 'final_sd_wall_s'),
            sd_final_sd_wall_s=_std(completed, 'final_sd_wall_s'),
            mean_final_cut_count=_mean(completed, 'final_cuts'),
            total_master_approximate=sum(int(r.get('master_approximate', 0)) for r in completed),
            total_master_unsafe=sum(int(r.get('master_unsafe', 0)) for r in completed)))
    for (name, method, fraction, tolerance), group in group_rows(
            targets, 'problem', 'method', 'kappa_factor', 'tolerance').items():
        complete = [r for r in group if _is_yes(r.get('complete'))]
        reached = [r for r in complete if _is_yes(r.get('reached'))]
        target_rows.append(dict(problem=name, method=method, kappa_factor=fraction,
            tolerance=float(tolerance), tolerance_percent=100*float(tolerance),
            N=int(group[0]['N_requested']), planned=len(group),
            completed=len(complete), reached=len(reached),
            not_reached=len(complete)-len(reached),
            failed_or_partial=len(group)-len(complete),
            final_meets=sum(_is_yes(r.get('final_meets')) for r in complete),
            mean_first_k=_mean(reached, 'first_k'), sd_first_k=_std(reached, 'first_k'),
            mean_first_sd_wall_s=_mean(reached, 'first_sd_wall_s'),
            sd_first_sd_wall_s=_std(reached, 'first_sd_wall_s')))
    for (name, method, fraction, k), group in group_rows(
            checkpoints, 'problem', 'method', 'kappa_factor', 'k').items():
        checkpoint_rows.append(dict(problem=name, method=method, kappa_factor=fraction,
            N=int(group[0]['N_requested']), k=int(k), seeds=len(group),
            mean_true_error_percent=_mean(group, 'true_error_percent'),
            sd_true_error_percent=_std(group, 'true_error_percent'),
            mean_sd_wall_s=_mean(group, 'sd_wall_s')))
    method_rows.sort(key=lambda r: (r['problem'], r['method'], -float(r['kappa_factor'])))
    target_rows.sort(key=lambda r: (r['problem'], r['method'],
                                     -float(r['kappa_factor']), -r['tolerance']))
    checkpoint_rows.sort(key=lambda r: (r['problem'], r['k'], r['method'],
                                         -float(r['kappa_factor'])))
    return method_rows, target_rows, checkpoint_rows


def _paired_table(checkpoint_summary):
    pairs = {}
    for r in checkpoint_summary:
        if float(r['kappa_factor']) == 0 and r['method'] != 'linear':
            continue
        pair_key = (r['problem'], r['N'], r['k'])
        pairs.setdefault(pair_key, {})[r['method']] = r
    result = []
    for (problem, N, k), pair in sorted(pairs.items()):
        if 'linear' not in pair or 'quadratic' not in pair:
            continue
        a, b = pair['linear'], pair['quadratic']
        result.append(dict(problem=problem, N=N, k=k,
             seeds_linear=a['seeds'], seeds_quadratic=b['seeds'],
             mean_error_linear_percent=a['mean_true_error_percent'],
             mean_error_quadratic_percent=b['mean_true_error_percent'],
             quadratic_minus_linear_percentage_points=(
                 b['mean_true_error_percent'] - a['mean_true_error_percent']),
             mean_time_linear_s=a['mean_sd_wall_s'],
             mean_time_quadratic_s=b['mean_sd_wall_s']))
    return result


def _early_wide(paired, early=(50, 100, 250, 500, 1000)):
    """Compact per-problem table with k=50 linear, k=50 quadratic, etc."""
    output = {}
    for row in paired:
        if int(row['k']) not in early:
            continue
        key = (row['problem'], int(row['N']))
        out = output.setdefault(key, dict(problem=key[0], N=key[1]))
        k = int(row['k'])
        out[f'k{k}_linear_error_percent'] = row['mean_error_linear_percent']
        out[f'k{k}_quadratic_error_percent'] = row['mean_error_quadratic_percent']
    return [output[k] for k in sorted(output)]


def _threshold_wide(method_summary, threshold_summary):
    """Four first-hit tolerances alongside the final N results."""
    result = []
    for summary in method_summary:
        row = dict(summary)
        for tol in TOLERANCES:
            tag = {1e-2: '1pct', 1e-3: '0p1pct',
                   1e-4: '0p01pct', 1e-5: '0p001pct'}[tol]
            hit = next((r for r in threshold_summary if
                r['problem'] == summary['problem'] and
                r['method'] == summary['method'] and
                float(r['kappa_factor']) == float(summary['kappa_factor']) and
                r['tolerance'] == tol), None)
            row[f'reached_{tag}'] = hit['reached'] if hit else 0
            row[f'mean_k_{tag}'] = hit['mean_first_k'] if hit else float('nan')
            row[f'mean_time_{tag}_s'] = hit['mean_first_sd_wall_s'] if hit else float('nan')
        result.append(row)
    return result


def _kappa_comparison(method_summary, target_summary):
    result = []
    by_problem = group_rows(method_summary, 'problem')
    for (name,), rows in by_problem.items():
        base = next((r for r in rows if r['method'] == 'quadratic' and
                     float(r['kappa_factor']) == 1.0), None)
        if base is None:
            continue
        for r in rows:
            if r['method'] != 'quadratic':
                continue
            entry = dict(problem=name, N=r['N'], kappa_fraction=float(r['kappa_factor']),
                kappa=r['kappa'], completed=r['completed'],
                mean_final_error_percent=r['mean_final_error_percent'],
                vs_original_final_error_percentage_points=(
                    r['mean_final_error_percent'] - base['mean_final_error_percent']),
                mean_final_sd_wall_s=r['mean_final_sd_wall_s'],
                vs_original_final_time_s=(
                    r['mean_final_sd_wall_s'] - base['mean_final_sd_wall_s']))
            for tol in TOLERANCES:
                tag = {1e-2: '1pct', 1e-3: '0p1pct',
                       1e-4: '0p01pct', 1e-5: '0p001pct'}[tol]
                first = next((s for s in target_summary if s['problem'] == name and
                    s['method'] == 'quadratic' and
                    float(s['kappa_factor']) == float(r['kappa_factor']) and
                    s['tolerance'] == tol), None)
                entry[f'reached_{tag}'] = first['reached'] if first else 0
                entry[f'mean_k_{tag}'] = first['mean_first_k'] if first else float('nan')
                entry[f'mean_time_{tag}_s'] = first['mean_first_sd_wall_s'] if first else float('nan')
            result.append(entry)
    return sorted(result, key=lambda r: (r['problem'], -r['kappa_fraction']))


def save_reports(folder, runs, targets, checkpoints, mode):
    write_csv(folder / 'runs.csv', runs)
    write_csv(folder / 'thresholds.csv', targets)
    write_csv(folder / 'checkpoints.csv', checkpoints)
    mm, tt, cc = _summaries(runs, targets, checkpoints, mode)
    write_csv(folder / 'summary_by_method.csv', mm)
    write_csv(folder / 'summary_by_tolerance.csv', tt)
    write_csv(folder / 'summary_four_tolerances_wide.csv', _threshold_wide(mm, tt))
    write_csv(folder / 'summary_checkpoints.csv', cc)
    if mode == 'budgets':
        paired = _paired_table(cc)
        write_csv(folder / 'checkpoints_linear_vs_quadratic.csv', paired)
        write_csv(folder / 'early_linear_vs_quadratic_wide.csv', _early_wide(paired))
    else:
        write_csv(folder / 'kappa_comparison.csv', _kappa_comparison(mm, tt))
    return mm, tt, cc


def _plot(folder, checkpoint_summary, mode):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    target = folder / 'plots'
    target.mkdir(exist_ok=True)
    for (name,), values in group_rows(checkpoint_summary, 'problem').items():
        fig, ax = plt.subplots(figsize=(8, 4.6))
        for (method, fraction), items in group_rows(values, 'method', 'kappa_factor').items():
            series = sorted(items, key=lambda r: r['k'])
            xs = [r['k'] for r in series]
            ys = [max(r['mean_true_error_percent'], 1e-12) for r in series]
            label = method if mode == 'budgets' else f'{method} ({float(fraction):g} x kappa)'
            ax.plot(xs, ys, marker='.', label=label)
        for level in (1., 0.1, 0.01, 0.001):
            ax.axhline(level, color='gray', linestyle=':', linewidth=.7)
        ax.set(xlabel='Iteration k', ylabel='Mean true relative error (%)', title=name)
        ax.set_yscale('log')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(target / f'{name}.png', dpi=150)
        plt.close(fig)


def main(mode):
    args = parser(mode)
    selected = [p for p in benchmark_problems() if args.problem.lower() in p.name.lower()]
    if not selected:
        raise SystemExit('No benchmark matched --problem')
    config = _setting(args, mode, selected)
    runs, targets, checkpoints = _load_previous(args.outdir, config)
    done = {_run_key(row) for row in runs}
    mopts = MasterOptions(policy=args.master_policy, max_iter=args.master_max_iter,
        ipm_tol=args.master_ipm_tol, feas_atol=args.master_feas_atol,
        feas_rtol=args.master_feas_rtol,
        epi_repair_rtol=args.master_epi_repair_rtol, warn_approximate=False)
    base = SDOptions(N=args.N, r=args.r, Amax=args.amax, prune=not args.no_prune,
                     master=mopts, log_every=args.log_every)
    per_seed = 2 if mode == 'budgets' else len(args.factors) + int(args.include_linear)
    print(f'Mode={mode}; N={args.N}; seed={args.seed}..{args.seed+args.reps-1}; '
          f'{len(selected)} problems; {per_seed} variants; '
          f'{len(selected)*args.reps*per_seed} runs planned.', flush=True)
    print('Stopping: FULL N only. True F(x) and F* evaluated EX POST.', flush=True)
    for p in selected:
        for seed in range(args.seed, args.seed + args.reps):
            variants = ([('linear', 0., 0.), ('quadratic', 1., p.kappa)]
                        if mode == 'budgets' else
                        ([('linear', 0., 0.)] if args.include_linear else []) +
                        [('quadratic', f, p.kappa*f) for f in args.factors])
            todo = [(method, fraction, kap) for method, fraction, kap in variants
                    if (p.name, str(seed), method, format(fraction, '.12g')) not in done]
            if not todo:
                continue
            # One sampled matrix is shared by all paired methods/curvatures.
            W = generate_scenarios(p, args.N, seed)
            for method, fraction, kap in todo:
                print(f'[RUN] {p.name} | {method} | kappa_frac={fraction:g} | '
                      f'seed={seed} | N={args.N}', flush=True)
                rec = dict(problem=p.name, method=method, seed=seed,
                    kappa_factor=fraction, kappa=kap, kappa_original=p.kappa,
                    N_requested=args.N, N_completed=0, complete=False,
                    solver='Python IPM (Mehrotra)', master_policy=args.master_policy,
                    r=args.r, prune=not args.no_prune, Amax=args.amax,
                    Fstar=p.Fstar, error='')
                try:
                    run = run_sd(p, W, replace(base, kappa=kap))
                    rec.update(N_completed=run.N, complete=run.ok,
                        stop_reason=run.stop_reason,
                        final_sd_wall_s=float(run.elapsed[-1]),
                        master_approximate=run.master_approximate,
                        master_unsafe=run.master_unsafe,
                        master_ipm_ok=run.master_ipm_ok,
                        master_unavailable=run.master_unavailable,
                        final_cuts=int(run.cut_counts[-1]))
                    # Ex-post evaluation does NOT contribute to SD runtime.
                    begin_eval = perf_counter()
                    ev = evaluate_run(p, run)
                    rel = ev['relative']
                    rec.update(final_relative_error=float(rel[-1]),
                        final_relative_error_percent=100*float(rel[-1]),
                        Fbar_N=ev['Ffinal'],
                        ex_post_evaluation_s=perf_counter()-begin_eval)
                    for tol in TOLERANCES:
                        first = _first_hit(rel, tol) if run.ok else None
                        targets.append(dict(problem=p.name, method=method, seed=seed,
                            kappa_factor=fraction, N_requested=args.N,
                            complete=run.ok, tolerance=tol,
                            tolerance_percent=100*tol, reached=first is not None,
                            first_k=first,
                            first_sd_wall_s=(float(run.elapsed[first-1])
                                             if first is not None else None),
                            first_true_error_percent=(100*float(rel[first-1])
                                if first is not None else None),
                            final_meets=bool(run.ok and rel[-1] <= tol)))
                    if run.ok:
                        for k in args.checkpoints:
                            if k <= run.N:
                                checkpoints.append(dict(problem=p.name, method=method,
                                    seed=seed, kappa_factor=fraction, N_requested=args.N,
                                    k=k, true_error_percent=100*float(rel[k-1]),
                                    Finc=float(ev['Finc'][k-1]),
                                    sd_wall_s=float(run.elapsed[k-1]),
                                    cut_count=int(run.cut_counts[k-1])))
                    if args.save_histories:
                        data = dict(problem=p.name, method=method, seed=seed,
                            kappa_factor=fraction,
                            iteration=np.arange(1, run.N+1),
                            true_relative_error=rel,
                            Finc=ev['Finc'], sd_wall_s=run.elapsed,
                            cut_count=run.cut_counts)
                        write_csv(args.outdir / 'histories' /
                            f'{p.name}_seed{seed}_{method}_kfactor{fraction:g}.csv', data)
                    if args.save_master_logs and run.master_events:
                        write_csv(args.outdir / 'master_logs' /
                            f'{p.name}_seed{seed}_{method}_kfactor{fraction:g}.csv',
                            run.master_events)
                    print(f'[RESULT] complete={run.ok}, final error={100*rel[-1]:.6g}%, '
                          f'SD time={run.elapsed[-1]:.3f}s, '
                          f'approx masters={run.master_approximate}', flush=True)
                except Exception as exc:
                    rec['error'] = f'{type(exc).__name__}: {exc}'
                    print(f'[ERROR] {rec["error"]}', flush=True)
                    targets.extend(dict(problem=p.name, method=method, seed=seed,
                        kappa_factor=fraction, N_requested=args.N,
                        complete=False, tolerance=tol, tolerance_percent=100*tol,
                        reached=False, first_k=None, first_sd_wall_s=None,
                        first_true_error_percent=None, final_meets=False)
                        for tol in TOLERANCES)
                runs.append(rec)
                done.add(_run_key(rec))
                save_reports(args.outdir, runs, targets, checkpoints, mode)
    mm, tt, cc = save_reports(args.outdir, runs, targets, checkpoints, mode)
    if args.plots:
        try:
            _plot(args.outdir, cc, mode)
        except ImportError as exc:
            print(f'[PLOTS] matplotlib not installed: {exc}', flush=True)
    print('\nMEAN RESULTS AT N:', flush=True)
    print(print_table(mm), flush=True)
    print('\nMEAN FIRST HITS (reached seeds only):', flush=True)
    print(print_table(tt), flush=True)
    print(f'\nSaved: {args.outdir.resolve()}', flush=True)

