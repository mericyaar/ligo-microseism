#!/usr/bin/env python
"""Generate every paper figure from SAVED results - no pipeline run needed.

    python scripts/make_figures.py --cavity DARM
    python scripts/make_figures.py --cavity ALL --run-type Sweep
    python scripts/make_figures.py --table-only
    python scripts/make_figures.py --linearity-only

Always writes the summary/stats tables (results/summary_*.csv,
results/stats_*.csv, figures/<runtype>_<trainingtype>_stats_table.pdf);
--table-only stops there. Linearity figures and tables are added for every cavity
that has saved linearity metrics (run_fir.py --linearity); --linearity-only makes
just those.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')          # no display needed; write straight to disk

from ligo_microseism.config import Run_Type, Training_Type, Cavity
from ligo_microseism.registry import Cavity_Registry
from ligo_microseism.results import (load_results, load_fit, summary_table,
                                     suppression_stats)
from ligo_microseism.plotting import (Blind_Plots, Sweep_Plots, FIR_Channel_Plot,
                                      dc_gains, Stats_Table_Plot,
                                      Linearity_Plots, Linearity_Table_Plot)


def linearity_figures(cavities, args):
    """Summary table and figures of the saved linearity metrics."""
    print('\nLinearity:')
    df = summary_table(cavities, args.run_type, args.training_type, args.results_dir,
                       kind='linearity')
    if not len(df):
        return
    Linearity_Table_Plot(df, args.run_type, args.training_type, save_dir=args.outdir, show=False,
                         captions=args.captions)
    if args.table_only:
        return
    for cav in df['cavity'].unique():
        results, meta = load_results(cav, args.run_type, args.training_type,
                                     args.results_dir, kind='linearity')
        # the channels saved with the metrics, in case the registry changed since
        Linearity_Plots(results, cav, meta['config']['CPS_Channels'], args.run_type,
                        args.training_type, save_dir=args.outdir, show=False,
                        captions=args.captions)


def main():
    p = argparse.ArgumentParser(description='Build figures from saved results')
    p.add_argument('--cavity', default=Cavity)
    p.add_argument('--run-type', default=Run_Type, choices=['Blind', 'Sweep'])
    p.add_argument('--training-type', default=Training_Type, choices=['Noisy', 'Quiet'])
    p.add_argument('--outdir', default='figures')
    p.add_argument('--results-dir', default='results')
    p.add_argument('--table-only', action='store_true')
    p.add_argument('--linearity-only', action='store_true',
                   help='only the linearity figures and tables')
    p.add_argument('--no-captions', action='store_false', dest='captions',
                   help='leave the explanations off the linearity figures (for the paper)')
    args = p.parse_args()

    cavities = (list(Cavity_Registry) if args.cavity.upper() == 'ALL'
                else [args.cavity])

    if args.linearity_only:
        linearity_figures(cavities, args)
        return

    print('Summary table:')
    summary_table(cavities, args.run_type, args.training_type, args.results_dir)

    # visual table: mean +- SEM suppression for the trained regime, the other
    # regime and both pooled, plus the master filter's DC gains per channel
    stats = suppression_stats(cavities, args.run_type, args.training_type,
                              args.results_dir)
    if len(stats):
        dc = {}
        for cav in stats['cavity'].unique():
            fit = load_fit(cav, args.run_type, args.training_type, args.results_dir)
            if 'weights' in fit:
                dc[cav] = dc_gains(fit['weights'], fit['X_Std'], fit['y_Std'],
                                   Cavity_Registry[cav]['CPS_Channels'])
        Stats_Table_Plot(stats, dc, args.run_type, args.training_type,
                         save_dir=args.outdir, show=False)
    linearity_figures(cavities, args)
    if args.table_only:
        return

    for cav in cavities:
        try:
            results, meta = load_results(cav, args.run_type,
                                         args.training_type, args.results_dir)
        except FileNotFoundError:
            print(f'  skipping {cav}: no saved results')
            continue
        print(f'\n{cav}  (run {meta["created"]})')

        # the fitted filter: one summary plot per fit, redrawn from the saved
        # weights - no refit needed
        fit = load_fit(cav, args.run_type, args.training_type, args.results_dir)
        tag = f'{cav}_{args.run_type}_{args.training_type}'   # Blind and Sweep fits never share a file
        if 'weights' in fit:
            Path(args.outdir).mkdir(parents=True, exist_ok=True)
            dc = FIR_Channel_Plot(fit['weights'], fit['X_Std'], fit['y_Std'],
                                  Cavity_Registry[cav]['CPS_Channels'],
                                  save_path=f'{args.outdir}/{tag}_fir_taps.pdf',
                                  show=False)
            dc.to_csv(f'{args.results_dir}/{tag}_dc_gains.csv', index=False)
            print(dc.to_string(index=False))

        if args.run_type == 'Blind':
            Blind_Plots(results, cav, save_dir=args.outdir, show=False,
                        training_type=args.training_type)
        else:
            # plot the other regime only if it was evaluated (--eval-other)
            Sweep_Plots(results, cav, Cavity_Registry[cav]['CPS_Channels'],
                        suppression_plot='All' if results.get('Other') else args.training_type,
                        training_type=args.training_type,
                        save_dir=args.outdir, show=False)


if __name__ == '__main__':
    main()
