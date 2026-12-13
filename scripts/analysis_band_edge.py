#!/usr/bin/env python
"""Choose the conditioning band (FILTER_BAND) for the FIR pipeline.

Corners are restricted to 15-400 mHz: below 15 mHz the CPS are sensor-noise
limited, and a violin-like mode sits above 400 mHz. For every candidate band the
full LOFO pipeline (alpha selection + per-fold evaluation) is rerun on the
TRAINING pool only - blind segments never enter band selection.

Two scores per band:
  raw        suppression exactly as the pipeline reports it (CRMS_Inband ratio);
  corrected  the same ratio after dividing both PSDs by |H(f)|^2 of the
             conditioning filter. Target and residual pass through the same
             filter, so the per-bin ratio is unaffected, but the band integral
             is reweighted (edges attenuated by up to ~2 dB). The corrected score
             removes that reweighting, so bands are compared on equal terms.

    python scripts/analysis_band_edge.py --quick          # 1 cavity, 4 segments
    python scripts/analysis_band_edge.py                  # all cavities
"""
import argparse, json, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfreqz

from ligo_microseism import config, loader, signal_utils
from ligo_microseism.registry import Cavity_Registry
from ligo_microseism.pipeline import Sweep_Cavity

LOW_CORNERS = (0.015, 0.020, 0.025)          # Hz, >= 15 mHz (sensor noise)
HIGH_CORNERS = (0.27, 0.30, 0.35, 0.40)      # Hz, <= 400 mHz (violin mode)
REFERENCE_BAND = tuple(config.FILTER_BAND)   # current config, for paired comparison
ATTEN_FREQS = (0.010, 0.030, 0.050, 0.150, 0.200, 0.250, 0.400)
EDGES = {'low_edge': (0.030, 0.040), 'mid': (0.100, 0.200), 'high_edge': (0.240, 0.250)}
OUTDIR = Path('results/analysis/analysis_band_edge')


def sos_for(band):
    return butter(config.FILTER_ORDER, list(band), btype='bandpass', fs=config.FS, output='sos')


def attenuation_db(band, freqs=ATTEN_FREQS):
    _, h = sosfreqz(sos_for(band), worN=np.array(freqs), fs=config.FS)
    return {f'{f*1e3:.0f}mHz': float(20*np.log10(abs(x))) for f, x in zip(freqs, h)}


def fold_scores(d, band):
    f, Py, Pr = d['f'], d['y_ASD']**2, d['Res_ASD']**2
    m = (f >= config.FREQ_BAND[0]) & (f <= config.FREQ_BAND[1])
    _, h = sosfreqz(sos_for(band), worN=f[m], fs=config.FS)
    w = 1.0/np.abs(h)**2     # undo the conditioning's in-band weighting
    corrected = np.sqrt(np.trapezoid(Py[m]*w, f[m]) / np.trapezoid(Pr[m]*w, f[m]))
    # residual/target ASD ratio near the band edges vs mid-band (edge-weighting test)
    ratio = {k: float(np.median(d['Res_ASD'][(f >= a) & (f <= b)] / d['y_ASD'][(f >= a) & (f <= b)]))
             for k, (a, b) in EDGES.items()}
    return dict(raw=float(d['supp']), corrected=float(corrected), **ratio)


def mean_sem(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)/np.sqrt(len(x))) if len(x) > 1 else float('nan')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--cavity', default='ALL')
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    if not config.Bandpass_Training:
        raise SystemExit('Bandpass_Training is False: the pipeline highpasses, a band scan is meaningless.')

    cavities = list(Cavity_Registry) if args.cavity.upper() == 'ALL' else [args.cavity]
    pool, blind_idx = ((config.Noisy_Data, config.Noisy_Blind_idx) if config.Training_Type == 'Noisy'
                       else (config.Quiet_Data, config.Quiet_Blind_idx))
    train = [d for i, d in enumerate(pool) if i not in blind_idx]
    if args.quick:
        cavities, train = cavities[:1], train[:4]
    bands = [(lo, hi) for lo in LOW_CORNERS for hi in HIGH_CORNERS]
    if REFERENCE_BAND not in bands:
        bands.append(REFERENCE_BAND)

    # each file is read and decimated once; only the conditioning changes per band
    raw_load = loader.load_sensor
    cached = lru_cache(maxsize=None)(lambda path, fn: raw_load(path, fn))
    loader.load_sensor = lambda path, fn: (lambda r: (r[0].copy(), r[1]))(cached(str(path), fn))

    out = dict(training_type=config.Training_Type, training_segments=train, eval_band=list(config.FREQ_BAND),
               filter_order=config.FILTER_ORDER, reference_band=list(REFERENCE_BAND), quick=args.quick,
               attenuation_db={str(b): attenuation_db(b) for b in bands}, cavities={})
    t0 = time.time()
    for cav in cavities:
        out['cavities'][cav] = {}
        for band in bands:
            signal_utils._LOSS_BP_SOS = sos_for(band)   # what loader's bandpass() applies
            lib = loader.build_library(Cavity_Registry[cav], 'Sweep', config.Training_Type,
                                       noisy_data_list=train if config.Training_Type == 'Noisy' else config.Noisy_Data,
                                       quiet_data_list=train if config.Training_Type == 'Quiet' else config.Quiet_Data)
            res, fit = Sweep_Cavity(lib, run_delay=False)
            folds = {n: fold_scores(d, band) for n, d in res['LOFO_Training'].items()}
            out['cavities'][cav][str(band)] = dict(alpha=float(fit['alpha']), folds=folds)
            print(f'[{time.time()-t0:6.0f}s] {cav} {band}: raw {np.mean([v["raw"] for v in folds.values()]):.2f}'
                  f'  corrected {np.mean([v["corrected"] for v in folds.values()]):.2f}')
        cached.cache_clear()

    # rank bands by the geometric mean over cavities of the per-cavity mean corrected suppression;
    # paired fold-wise log-ratio vs the reference band gives the uncertainty of each difference
    summary = {}
    for band in bands:
        b, per_cav, paired = str(band), {}, []
        for cav, r in out['cavities'].items():
            raw_ms = mean_sem([v['raw'] for v in r[b]['folds'].values()])
            cor_ms = mean_sem([v['corrected'] for v in r[b]['folds'].values()])
            per_cav[cav] = dict(raw=raw_ms, corrected=cor_ms, alpha=r[b]['alpha'],
                                edge_ratio={k: float(np.median([v[k] for v in r[b]['folds'].values()])) for k in EDGES})
            ref = r[str(REFERENCE_BAND)]['folds']
            paired += [np.log(r[b]['folds'][n]['corrected']/ref[n]['corrected']) for n in ref]
        summary[b] = dict(geo_mean_corrected=float(np.exp(np.mean([np.log(v['corrected'][0]) for v in per_cav.values()]))),
                          geo_mean_raw=float(np.exp(np.mean([np.log(v['raw'][0]) for v in per_cav.values()]))),
                          log_ratio_vs_reference=mean_sem(paired), per_cavity=per_cav)
    best = max(summary, key=lambda b: summary[b]['geo_mean_corrected'])
    out.update(summary=summary, best_band=best, runtime_s=time.time()-t0)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    path = OUTDIR/('band_scan_quick.json' if args.quick else 'band_scan.json')
    path.write_text(json.dumps(out, indent=2))

    print(f'\n{"band (Hz)":<16}{"att30":>7}{"att250":>8}{"geo raw":>9}{"geo corr":>10}{"dlog vs ref":>16}')
    for b, s in sorted(summary.items(), key=lambda kv: -kv[1]['geo_mean_corrected']):
        a = out['attenuation_db'][b]; lr = s['log_ratio_vs_reference']
        print(f'{b:<16}{a["30mHz"]:7.2f}{a["250mHz"]:8.2f}{s["geo_mean_raw"]:9.2f}{s["geo_mean_corrected"]:10.2f}'
              f'{lr[0]:+9.3f}±{lr[1]:.3f}')
    print(f'\nbest (corrected): {best}   reference: {REFERENCE_BAND}   -> {path}   ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
