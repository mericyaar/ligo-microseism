#!/usr/bin/env python

import argparse
import matplotlib
#matplotlib.use('MacOSX')

# Import your default controls and parameters from the config
from ligo_microseism.config import (
    Run_Type, Training_Type, Cavity, TAPS, 
    Causality_gap, Bandpass_Blind, Bandpass_Training, 
    FREQ_BAND, FS, Alphas, Lin_NPERSEG, Lin_N_Shifts,
    Lin_Block_Minutes, Lin_Max_Lag, Lin_dCor_Samples, Lin_dCor_Null
)
from ligo_microseism.registry import Cavity_Registry
from ligo_microseism.loader import build_library
from ligo_microseism.pipeline import LOFO, Blind_Eval, Sweep_Cavity
from ligo_microseism.linearity import Linearity_Eval
from ligo_microseism.plotting import Blind_Plots, Sweep_Plots, Linearity_Plots
from ligo_microseism.results import save_results, load_results

cfg = dict(TAPS=TAPS, Causality_gap=Causality_gap, FREQ_BAND=list(FREQ_BAND),
           FS=FS, Alphas=list(Alphas), Bandpass_Training=Bandpass_Training)
lin_cfg = dict(cfg, NPERSEG=Lin_NPERSEG, N_Shifts=Lin_N_Shifts, Block_Minutes=Lin_Block_Minutes,
               Max_Lag=Lin_Max_Lag, dCor_Samples=Lin_dCor_Samples, dCor_Null=Lin_dCor_Null)


def run_linearity(data_library, results, cavity, args):
    print("\n--- Starting Linearity Metrics ---")
    linearity = Linearity_Eval(data_library, results)
    channels = Cavity_Registry[cavity]['CPS_Channels']
    save_results(linearity, cavity, args.run_type, args.training_type,
                 config=dict(lin_cfg, CPS_Channels=channels), kind='linearity')
    if args.plot:
        Linearity_Plots(linearity, cavity, channels, args.run_type, args.training_type)


def main():
    parser = argparse.ArgumentParser(description="LIGO Microseism FIR Processing Pipeline")
    
    # Set the defaults to the imported config variables
    parser.add_argument('--cavity', type=str, default=Cavity, choices=[*Cavity_Registry, 'ALL'], 
                        help=f"Which cavity to run (default from config: {Cavity})")
    parser.add_argument('--run-type', type=str, default=Run_Type, choices=['Blind', 'Sweep'], 
                        help=f"Blind or Sweep evaluation (default from config: {Run_Type})")
    parser.add_argument('--training-type', type=str, default=Training_Type, choices=['Noisy', 'Quiet'], 
                        help=f"Which folders to train on (default from config: {Training_Type})")
    
    parser.add_argument('--eval-other', action='store_true', help="If Sweep, evaluate the other type of data not in training")
    parser.add_argument('--no-delay', action='store_false', dest='run_delay', help="Disable the delay comparison model")
    parser.add_argument('--plot', default = False, action='store_true', help="Generate and display plots at the end of the run")
    parser.add_argument('--linearity', action='store_true', help="Also run the linearity metrics on the predictions of this run")
    parser.add_argument('--linearity-only', action='store_true', help="Run only the linearity metrics, on the predictions already saved in results/ (no refit)")
    
    args = parser.parse_args()

    for cavity in (Cavity_Registry if args.cavity == 'ALL' else [args.cavity]):
        run_cavity(cavity, args)


def run_cavity(cavity, args):
    print(":"*75)
    print("LIGO Microseism Pipeline")
    # Print the evaluated args so you know if the CLI successfully overrode the config
    print(f"Cavity: {cavity} | Run Type: {args.run_type} | Training: {args.training_type}")
    print(f"Frequency: {FS} Hz | Frequency Band: {FREQ_BAND}")
    print(f"Taps: {TAPS} | Causality Gap: {Causality_gap} | Bandpass Training: {Bandpass_Training}")
    print(":"*75)

    # 1. Fetch the cavity definition
    cav = Cavity_Registry[cavity]
    
    # Linearity metrics alone: the saved predictions replace the fit
    if args.linearity_only:
        try:
            results, _ = load_results(cavity, args.run_type, args.training_type)
        except FileNotFoundError:
            print(f'  skipping {cavity}: no saved results, run the FIR engine first')
            return
        data_library = build_library(cav=cav, Run_Type=args.run_type, Training_Type=args.training_type,
                                     Eval_Other=bool(results.get('Other')))
        run_linearity(data_library, results, cavity, args)
        return

    # 2. Build the data library using the evaluated arguments
    data_library = build_library(
        cav=cav, 
        Run_Type=args.run_type, 
        Training_Type=args.training_type, 
        Eval_Other=args.eval_other
    )

    # 3. Route to the requested pipeline engine
    if args.run_type == 'Blind':
        print("\n--- Starting LOFO Training ---")
        final_w, final_alpha, X_Mean, X_Std, y_Mean, y_Std = LOFO(data_library)
        
        print("\n--- Starting Blind Evaluation ---")
        results = Blind_Eval(
            data_library, final_w, final_alpha, 
            X_Mean, X_Std, y_Mean, y_Std, 
            run_delay=args.run_delay
        )
        save_results(results, cavity, 'Blind', args.training_type, config=cfg,
             extras=dict(weights=final_w, alpha=final_alpha,
                         X_Mean=X_Mean, X_Std=X_Std,
                         y_Mean=y_Mean, y_Std=y_Std))
        if args.plot:
            Blind_Plots(results, cavity, training_type=args.training_type)

            
    elif args.run_type == 'Sweep':
        print("\n--- Starting Sweep Evaluation ---")
        results, fit = Sweep_Cavity(
            data_library,
            eval_other=args.eval_other,
            run_delay=args.run_delay
        )
        save_results(results, cavity, 'Sweep', args.training_type, config=cfg,
             extras=fit)
        if args.plot:
            Sweep_Plots(
                results,
                cavity, 
                cav['CPS_Channels'], 
                suppression_plot='All' if args.eval_other else args.training_type,
                training_type=args.training_type
            )

    # 4. Linearity metrics on the predictions of this run
    if args.linearity:
        run_linearity(data_library, results, cavity, args)


if __name__ == '__main__':
    main()