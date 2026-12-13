"""Two artefacts per run:

  results/<cav>_<runtype>_<trainingtype>.json  - scalars + metadata 
  results/<cav>_<runtype>_<trainingtype>.npz   - arrays (ASDs, time series,
                                                 weights) for the figures

Other analyses of the same run pass a `kind`, which is appended to the file name
(<cav>_<runtype>_<trainingtype>_linearity.json), so they never overwrite the FIR results.

the JSON stays small enough to read and commit, while
the bulky arrays live in a binary file that .gitignore can drop.
"""
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

RESULTS_DIR = Path('results')

# keys in a per-folder result dict that are arrays (everything else is scalar)
_ARRAY_KEYS = {'yhat', 'y', 'f', 'yhat_ASD', 'y_ASD', 'Res_ASD', 'f_coh',
               'FIR_coh', 'Combo_coh', 'weights', 'Delay', 'Delay_ASD',
               'Delay_Res_ASD'}


def run_tag(cav, run_type, training_type, kind=None):
    return f'{cav}_{run_type}_{training_type}' + (f'_{kind}' if kind else '')


def save_results(results, cav, run_type, training_type, config=None,
                 outdir=RESULTS_DIR, extras=None, kind=None):
    """Split `results` (nested: group -> folder -> dict) into JSON + NPZ.

    `extras` holds the FIT ITSELF (weights, alpha, z-scoring constants) so the
    filter that produced these numbers is stored WITH them - that is what lets
    make_figures.py redraw the tap plot without refitting.  Arrays go to the
    NPZ under a '__fit__|' prefix; scalars go into the JSON meta.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = run_tag(cav, run_type, training_type, kind)

    scalars, arrays = {}, {}
    for group, folders in results.items():
        if not isinstance(folders, dict):
            continue
        scalars[group] = {}
        for name, d in folders.items():
            s = {}
            for k, v in d.items():
                if k in _ARRAY_KEYS or isinstance(v, np.ndarray):
                    arrays[f'{group}|{name}|{k}'] = np.asarray(v)
                elif isinstance(v, (int, float, np.floating, np.integer)):
                    s[k] = float(v)
                elif isinstance(v, str):
                    s[k] = v
            scalars[group][name] = s

    fit_scalars = {}
    for k, v in (extras or {}).items():
        if isinstance(v, np.ndarray):
            arrays[f'__fit__|{k}|_'] = v
        elif isinstance(v, (int, float, np.floating, np.integer)):
            fit_scalars[k] = float(v)
        elif isinstance(v, str):
            fit_scalars[k] = v

    meta = dict(cavity=cav, run_type=run_type, training_type=training_type,
                created=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                config=config or {}, fit=fit_scalars)
    with open(outdir/f'{tag}.json', 'w') as fh:
        json.dump(dict(meta=meta, results=scalars), fh, indent=2)
    np.savez_compressed(outdir/f'{tag}.npz', **arrays)

    n = sum(len(v) for v in scalars.values())
    print(f'  wrote {outdir}/{tag}.json  ({n} folders)')
    print(f'  wrote {outdir}/{tag}.npz   ({len(arrays)} arrays)')
    return outdir/f'{tag}.json'


def load_results(cav, run_type, training_type, outdir=RESULTS_DIR,
                 with_arrays=True, kind=None):
    """Rebuild the nested dict that the plotting functions expect."""
    outdir = Path(outdir)
    tag = run_tag(cav, run_type, training_type, kind)
    with open(outdir/f'{tag}.json') as fh:
        blob = json.load(fh)
    results = {g: {n: dict(d) for n, d in folders.items()}
               for g, folders in blob['results'].items()}
    if with_arrays:
        with np.load(outdir/f'{tag}.npz') as z:
            for key in z.files:
                group, name, k = key.split('|', 2)
                if group == '__fit__':
                    continue                      # retrieved via load_fit()
                results.setdefault(group, {}).setdefault(name, {})[k] = z[key]
    return results, blob['meta']


def load_fit(cav, run_type, training_type, outdir=RESULTS_DIR):
    """Return the saved fit: weights, alpha, and the z-scoring constants."""
    outdir = Path(outdir)
    tag = run_tag(cav, run_type, training_type)
    with open(outdir/f'{tag}.json') as fh:
        fit = dict(json.load(fh)['meta'].get('fit', {}))
    with np.load(outdir/f'{tag}.npz') as z:
        for key in z.files:
            group, name, _ = key.split('|', 2)
            if group == '__fit__':
                fit[name] = z[key]
    return fit


def summary_table(cavities, run_type, training_type, outdir=RESULTS_DIR, kind=None):
    """One row per (cavity, group, folder) - the backbone of the paper table."""
    import pandas as pd
    rows = []
    for cav in cavities:
        try:
            res, meta = load_results(cav, run_type, training_type, outdir,
                                     with_arrays=False, kind=kind)
        except FileNotFoundError:
            print(f'  (no {kind + " " if kind else ""}results yet for {cav})')
            continue
        for group, folders in res.items():
            for name, d in folders.items():
                rows.append(dict(cavity=cav, group=group, folder=name,
                                 **{k: v for k, v in d.items()
                                    if isinstance(v, float)}))
    df = pd.DataFrame(rows)
    if len(df):
        out = Path(outdir)/f'{run_tag("summary", run_type, training_type, kind)}.csv'
        df.to_csv(out, index=False)
        print(f'  wrote {out}  ({len(df)} rows)')
    return df


def split_groups(run_type, training_type):
    """(trained-regime group, other-regime group) for a run.

    Sweep: the LOFO predictions vs the master filter on the other regime
    (only present with --eval-other).  Blind: the held-out folder of each type.
    """
    trained = training_type.strip().capitalize()
    other = 'Quiet' if trained == 'Noisy' else 'Noisy'
    if run_type == 'Sweep':
        return 'LOFO_Training', 'Other'
    return f'Blind_{trained}', f'Blind_{other}'


def _mean_sem(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    sem = np.std(x, ddof=1)/np.sqrt(x.size) if x.size > 1 else np.nan
    return float(np.mean(x)), float(sem)


def suppression_stats(cavities, run_type, training_type, outdir=RESULTS_DIR,
                      metrics=('supp', 'supp_Delay', 'variance_explained_percent')):
    """Mean +- standard error of each metric, per cavity, for three sets:
    the trained regime, the other regime, and both pooled.

    Long form - one row per (cavity, set) - written to
    results/stats_<runtype>_<trainingtype>.csv.
    """
    import pandas as pd
    trained = training_type.strip().capitalize()
    other = 'Quiet' if trained == 'Noisy' else 'Noisy'
    g_train, g_other = split_groups(run_type, training_type)

    rows = []
    for cav in cavities:
        try:
            res, meta = load_results(cav, run_type, training_type, outdir,
                                     with_arrays=False)
        except FileNotFoundError:
            continue
        sets = {trained: list(res.get(g_train, {}).values()),
                other: list(res.get(g_other, {}).values())}
        sets['All'] = sets[trained] + sets[other]
        for label, folders in sets.items():
            row = dict(cavity=cav, set=label, n=len(folders),
                       alpha=meta.get('fit', {}).get('alpha', np.nan))
            for m in metrics:
                row[f'{m}_mean'], row[f'{m}_sem'] = _mean_sem(
                    [d.get(m, np.nan) for d in folders])
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        out = Path(outdir)/f'stats_{run_type}_{training_type}.csv'
        df.to_csv(out, index=False)
        print(f'  wrote {out}  ({len(df)} rows)')
    return df
