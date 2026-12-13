"""
Linearity metrics (adapted from Linearity_Metrics.ipynb).

Part 1 - how far do linear methods get? Coherence of the CPS channels with the optical
         target, the best suppression any linear filter could reach (the "ceiling"), and
         the nulls / stationarity checks needed to trust those numbers.
Part 2 - is anything non-linear? Rank and distance correlation, on the target and on what
         the FIR could NOT remove (the residual), where any non-linearity must live.

No non-linear model is fitted here: these are tests for whether one could help.
Everything runs on predictions of the FIR engine, i.e. on the dictionary that Blind_Eval
or Sweep_Cavity returns, so every number is for a folder that was held out of the fit.
"""
import numpy as np
from scipy.signal import welch, csd, coherence
from scipy.stats import pearsonr, spearmanr

from ligo_microseism.config import (
    FS, FREQ_BAND, Lin_NPERSEG, Lin_N_Shifts, Lin_Block_Minutes,
    Lin_Max_Lag, Lin_dCor_Samples, Lin_dCor_Null
)
from ligo_microseism.signal_utils import CRMS_Inband, compute_ASD

# Which pool of the data library each group of engine results was evaluated on
RESULT_POOLS = {'LOFO_Training': 'Training', 'Other': 'Other',
                'Blind_Noisy': 'Blind_Noisy', 'Blind_Quiet': 'Blind_Quiet'}


#:::::::::::::: Part 1: How far do linear methods get? ::::::::::::::::

def _band_mask(f, band=FREQ_BAND):
    return (f >= band[0]) & (f <= band[1])


def n_averages(n, nperseg=Lin_NPERSEG):
    # number of 50% overlapping Welch segments
    return max(1, int(2 * n / nperseg) - 1)


def coherence_bias(n, C, nperseg=Lin_NPERSEG):
    """Coherence that C channels show with an UNRELATED target, from finite averaging alone.
    Any measured (multiple) coherence has to be read against this floor."""
    return min(1.0, C / n_averages(n, nperseg))


def coherence_ceiling(X, y, nperseg=Lin_NPERSEG):
    """Multiple coherence of all channels with the target: the fraction of the target's
    power, at each frequency, that a linear filter of X could explain."""
    C = X.shape[1]
    f, Syy = welch(y, fs=FS, nperseg=nperseg)
    _, Sxy = csd(X, y[:, None], fs=FS, nperseg=nperseg, axis=0)  # shape - (freqs, C)
    Sxx = np.stack([csd(X[:, [i]], X, fs=FS, nperseg=nperseg, axis=0)[1]
                    for i in range(C)], axis=1)  # shape - (freqs, C, C)

    trace = np.trace(Sxx, axis1=1, axis2=2).real
    reg = 1e-6 * trace[:, None, None] / C * np.eye(C)  # numerical floor
    H = np.linalg.solve(Sxx + reg, Sxy[:, :, None])[:, :, 0]
    G2 = np.clip(np.real(np.sum(np.conj(Sxy) * H, axis=1)) / Syy, 0, 1)
    return f, G2, Syy


def _suppression_limit(f, Syy, g2, band=FREQ_BAND):
    # suppression left if everything coherent were removed from the target
    m = _band_mask(f, band)
    floor = np.trapezoid((Syy * (1 - g2))[m], f[m])
    return float(np.sqrt(np.trapezoid(Syy[m], f[m]) / max(floor, 1e-300)))


def linear_reach(X, y, band=FREQ_BAND, nperseg=Lin_NPERSEG):
    """Coherence of every channel with the target + multiple coherence of the full set.

    The channel arrays (ch_*) follow the order of the cavity's CPS_Channels."""
    C = X.shape[1]
    f, ch_g2 = coherence(X, y[:, None], fs=FS, nperseg=nperseg, axis=0)
    ch_g2 = ch_g2.T  # shape - (C, freqs)
    _, G2, Syy = coherence_ceiling(X, y, nperseg)
    m = _band_mask(f, band)

    # The multiple coherence is biased high by C fitted coefficients per frequency, which
    # makes the raw ceiling too optimistic. The residual power is low by (n - C)/n.
    ceiling = _suppression_limit(f, Syy, G2, band)
    bias = coherence_bias(len(y), C, nperseg)
    return dict(
        f=f, ch_coh=ch_g2, multi_coh=G2, target_ASD=np.sqrt(Syy),
        ch_median_coh=np.median(ch_g2[:, m], axis=1), ch_max_coh=np.max(ch_g2[:, m], axis=1),
        ch_ceiling=np.array([_suppression_limit(f, Syy, g, band) for g in ch_g2]),
        multi_median_coh=float(np.median(G2[m])), multi_max_coh=float(np.max(G2[m])),
        multi_coh_bias=bias, ceiling=ceiling, ceiling_unbiased=ceiling * np.sqrt(1 - bias)
    )


def null_shift_test(X, y, band=FREQ_BAND, nperseg=Lin_NPERSEG, n_shifts=Lin_N_Shifts):
    """Coherence left after sliding the channels against the target.

    Coherence is invariant under a delay shorter than the Welch segment, so the shifts are
    multiples of 3 segments. Shifting shortens the record, which raises the bias floor: the
    floor of the longest shift is returned to compare against."""
    base = 3 * nperseg
    shifts = [base * (k + 1) for k in range(n_shifts) if base * (k + 1) < len(y) // 2]
    if not shifts:
        raise ValueError('Folder is too short for the shifted coherence null')

    ch_null, multi_null = [], []
    for s in shifts:
        f, g2 = coherence(X[s:], y[:-s, None], fs=FS, nperseg=nperseg, axis=0)
        _, G2, _ = coherence_ceiling(X[s:], y[:-s], nperseg)
        m = _band_mask(f, band)
        ch_null.append(np.median(g2[m], axis=0))
        multi_null.append(np.median(G2[m]))

    return dict(
        ch_shift_null=np.median(ch_null, axis=0), ch_shift_null_max=np.max(ch_null, axis=0),
        multi_shift_null=float(np.median(multi_null)), multi_shift_null_max=float(np.max(multi_null)),
        multi_shift_null_bias=coherence_bias(len(y) - shifts[-1], X.shape[1], nperseg)
    )


def cross_folder_null(X, y_other, band=FREQ_BAND, nperseg=Lin_NPERSEG):
    # Multiple coherence of one day's channels with ANOTHER day's target: the cleanest null
    n = min(len(X), len(y_other))
    f, G2, _ = coherence_ceiling(X[:n], y_other[:n], nperseg)
    return float(np.median(G2[_band_mask(f, band)]))


def scalar_gain(combo, y, band=FREQ_BAND, nperseg=Lin_NPERSEG):
    # in-band scalar coefficient between the CPS combo and the target
    f, Pcy = csd(combo, y, fs=FS, nperseg=min(nperseg, len(y)))
    _, Pcc = welch(combo, fs=FS, nperseg=min(nperseg, len(combo)))
    m = _band_mask(f, band)
    return float(np.real(np.trapezoid(Pcy[m], f[m])) / np.trapezoid(Pcc[m], f[m]))


def block_stationarity(X, y, combo, block_minutes=Lin_Block_Minutes, band=FREQ_BAND):
    """Coherence and scalar gain per block. A drifting gain is the real evidence for
    non-stationarity, drifting coherence usually just tracks SNR.

    A short block only has a few averages, so its multiple coherence sits close to 1 even
    for noise (see block_coh_bias): rely on the gain."""
    b = int(block_minutes * 60 * FS)
    nb = len(y) // b
    nps = min(1024, b // 4)

    coh, gain, amp = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    for k in range(nb):
        sl = slice(k * b, (k + 1) * b)
        f, G2, _ = coherence_ceiling(X[sl], y[sl], nps)
        coh[k] = np.median(G2[_band_mask(f, band)])
        gain[k] = scalar_gain(combo[sl], y[sl], band, nps)
        amp[k] = CRMS_Inband(combo[sl], nperseg=nps, band=band)

    return dict(
        block_hours=np.arange(nb) * block_minutes / 60.0, block_coh=coh, block_gain=gain, block_amp=amp,
        block_coh_mean=float(coh.mean()), block_coh_bias=coherence_bias(b, X.shape[1], nps),
        gain_mean=float(gain.mean()), gain_std=float(gain.std())
    )


#:::::::::::::: Part 2: Is there anything non-linear? ::::::::::::::::

def _lag_pair(x, y, L):
    # Align the two signals at a lag of L samples, x leads y for positive L
    if L > 0:
        return x[:-L], y[L:]
    elif L < 0:
        return x[-L:], y[:L]
    return x, y


def pearson_vs_spearman(x, y, max_lag=Lin_Max_Lag, chunk=(2000, 42000)):
    """Lag scan of linear vs rank correlation. Spearman systematically above Pearson near
    the peak means a monotone but curved coupling, such as saturation.

    Both miss a symmetric non-linearity (y ~ x^2): that is what distance_correlation is for."""
    x, y = x[chunk[0]:chunk[1]], y[chunk[0]:chunk[1]]
    lag = int(max_lag * FS)
    lags = np.arange(-lag, lag + 1, max(1, int(FS / 2)))
    rp, rs = np.zeros(len(lags)), np.zeros(len(lags))
    for i, L in enumerate(lags):
        xs, ys = _lag_pair(x, y, L)
        rp[i] = pearsonr(xs, ys).statistic
        rs[i] = spearmanr(xs, ys).statistic

    k = int(np.argmax(np.abs(rp)))
    P, S = abs(rp[k]), abs(rs[k])
    return dict(lags=lags / FS, pearson=rp, spearman=rs, peak_lag=float(lags[k] / FS),
                peak_lag_samples=int(lags[k]), P=float(P), S=float(S), ratio=float(S / max(P, 1e-12)))


def _centered_distance(x):
    d = np.abs(x[:, None] - x[None, :])
    return d - d.mean(0) - d.mean(1)[:, None] + d.mean()


def distance_correlation(x, y, n_sub=Lin_dCor_Samples, seed=0, n_null=0):
    """dCor: zero only if x and y are independent, so it also catches the even
    non-linearities that Pearson and Spearman miss.

    The estimate is NOT zero for independent signals of finite length, so n_null > 0 also
    returns the dCor of the same signals after n_null random circular shifts, at least 3
    Welch segments long."""
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = np.sort(rng.choice(n, n_sub, replace=False)) if n > n_sub else np.arange(n)

    A = _centered_distance(x[idx])
    vx = (A * A).mean()

    def dcor(y_sub):
        B = _centered_distance(y_sub)
        v = vx * (B * B).mean()
        return float(np.sqrt(max((A * B).mean(), 0) / np.sqrt(v))) if v > 0 else 0.0

    value = dcor(y[idx])
    if n_null <= 0:
        return value
    shifts = rng.integers(3 * Lin_NPERSEG, n - 3 * Lin_NPERSEG, size=n_null)
    return value, np.array([dcor(y[(idx + s) % n]) for s in shifts])


def gaussian_dcor(rho):
    """dCor of a purely LINEAR (Gaussian) relation with Pearson correlation rho
    (Szekely et al. 2007), for an infinitely long record."""
    r = min(abs(rho), 1.0)
    num = r * np.arcsin(r) + np.sqrt(1 - r**2) - r * np.arcsin(r / 2) - np.sqrt(4 - r**2) + 1
    return float(np.sqrt(max(num, 0) / (1 + np.pi / 3 - np.sqrt(3))))


def nonlinearity_probes(x, y, lag_samples):
    # All probes at one FIXED lag (the peak of the Pearson scan), so the linear part is aligned first
    xs, ys = _lag_pair(x, y, int(lag_samples))
    P = float(abs(pearsonr(xs, ys).statistic))
    S = float(abs(spearmanr(xs, ys).statistic))
    dc, null = distance_correlation(xs, ys, n_null=Lin_dCor_Null)
    # dCor to expect if the dependence is only linear: the linear part + the finite sample
    # bias, which add in squares
    expected = float(np.hypot(gaussian_dcor(P), null.mean()))
    return dict(pearson=P, spearman=S, dcor=dc, dcor_if_linear=expected,
                dcor_null=float(null.mean()), dcor_null_p95=float(np.percentile(null, 95)))


#:::::::::::::: Evaluation ::::::::::::::::

def Linearity_Folder(X, y, combo, yhat, y_other=None):
    """Every linearity metric of one held-out folder. y_other is the target of a different
    day, for the cross-folder null."""
    resid = y - yhat
    res = linear_reach(X, y)
    _, res['resid_ASD'] = compute_ASD(resid, nperseg=Lin_NPERSEG)

    # what the FIR achieved against what any linear filter could
    res['achieved'] = CRMS_Inband(y) / CRMS_Inband(resid)
    res['ceiling_percent'] = 100.0 * res['achieved'] / res['ceiling']
    res['ceiling_unbiased_percent'] = 100.0 * res['achieved'] / res['ceiling_unbiased']

    res.update(null_shift_test(X, y))
    res['multi_cross_null'] = cross_folder_null(X, y_other) if y_other is not None else np.nan
    res.update(block_stationarity(X, y, combo))

    scan_y = pearson_vs_spearman(combo, y)
    scan_r = pearson_vs_spearman(combo, resid)
    res['lags'] = scan_y['lags']
    for tag, scan in (('target', scan_y), ('resid', scan_r)):
        res[f'scan_pearson_{tag}'] = scan['pearson']
        res[f'scan_spearman_{tag}'] = scan['spearman']
        res[f'peak_lag_{tag}'] = scan['peak_lag']
        res[f'peak_pearson_{tag}'] = scan['P']
        res[f'peak_spearman_{tag}'] = scan['S']
        res[f'rank_ratio_{tag}'] = scan['ratio']

    # both probed at the lag of the target, as the residual has no peak of its own
    for tag, signal in (('target', y), ('resid', resid)):
        for k, v in nonlinearity_probes(combo, signal, scan_y['peak_lag_samples']).items():
            res[f'{k}_{tag}'] = v
    return res


def Linearity_Eval(library, results):
    """Linearity metrics for every folder the FIR engine evaluated.

    library : from build_library, results : from Blind_Eval / Sweep_Cavity (or load_results)
    Returns group -> folder -> dict, the same layout as the engine, so save_results takes it."""
    Linearity_Library = {}
    for group, pool in RESULT_POOLS.items():
        if not results.get(group):
            continue
        Linearity_Library[group] = {}
        names = [n for n in results[group] if n in library[pool]]
        for n in results[group]:
            if n not in library[pool]:
                print(f'  {n} has a prediction but its data did not load, skipped')

        for i, name in enumerate(names):
            data, pred = library[pool][name], results[group][name]
            # the FIR has no prediction for its first samples, drop them from the data as well
            start = len(data['y']) - len(pred['yhat'])
            X, y, combo = data['X'][start:], data['y'][start:], data['combo'][start:]
            if len(y) != len(pred['y']) or not np.allclose(y, pred['y'], rtol=1e-6, atol=1e-6 * y.std()):
                raise ValueError(f'The predictions of {name} were made with different data settings than '
                                 'the current config.py, run the FIR engine again.')

            # the next folder of the group is the other day, or a training folder if there is only one
            if len(names) > 1:
                y_other = library[pool][names[(i + 1) % len(names)]]['y']
            else:
                y_other = next((d['y'] for n, d in library['Training'].items() if n != name), None)

            r = Linearity_Folder(X, y, combo, pred['yhat'], y_other)
            r['mean_blrms'] = data['mean_blrms']
            Linearity_Library[group][name] = r
            print(f"  {name}: achieved x{r['achieved']:.2f} | ceiling x{r['ceiling_unbiased']:.2f} | "
                  f"residual |Pearson| {r['pearson_resid']:.3f} | residual dCor {r['dcor_resid']:.3f} "
                  f"({r['dcor_if_linear_resid']:.3f} if linear)")
    return Linearity_Library
