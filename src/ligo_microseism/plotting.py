import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import freqz

from ligo_microseism.config import FS, TAPS, FREQ_BAND, Causality_gap
from ligo_microseism.signal_utils import bandpass, CRMS_Inband
from ligo_microseism.results import split_groups
from pathlib import Path

def _finish(fig, save_dir=None, name=None, show=True, dpi=150, caption=None):
    if caption:
        # make the figure taller and write the explanation in the new space at the bottom
        w, h = fig.get_size_inches()
        lines = '\n'.join(textwrap.fill(par, int(13 * w), subsequent_indent='    ') for par in caption)
        extra = 0.17 * (lines.count('\n') + 1) + 0.25
        fig.set_size_inches(w, h + extra)
        fig.tight_layout(rect=(0, extra / (h + extra), 1, 1))
        fig.text(0.02, (extra - 0.15) / (h + extra), lines, ha='left', va='top', fontsize=9, color='#333333')
    else:
        fig.tight_layout()
    if save_dir and name:
        out = Path(save_dir); out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')   
        fig.savefig(out / f'{name}.png', dpi=dpi, bbox_inches='tight')
        print(f'  figure -> {out}/{name}.pdf')
    if show:
        plt.show()
    else:
        plt.close(fig)    

def dc_gains(w, X_std, y_std, channels):
    """DC gain of each channel's FIR, un-z-scored back to physical units.
    Taps per channel come from the weights, so fits saved under an older
    TAPS setting still work."""
    W = np.asarray(w).reshape(len(channels), -1)
    return pd.DataFrame([dict(channel=name, FIR_DC_weights=W[c].sum() * (y_std/X_std[c]))
                         for c, name in enumerate(channels)])


def FIR_Channel_Plot(w, X_std, y_std, channels, K=TAPS, gap=Causality_gap, fs=FS, save_path=None, show=True):
    C = len(channels)
    W = w.reshape(C, K)
    lags = np.arange(gap, K+gap) / fs

    # Plot
    fig, ax = plt.subplots(figsize=(9, 4))
    for i in range(len(channels)):
        ax.plot(lags, W[i], lw=1.4, label=channels[i])
    ax.axhline(0, color='k', lw=0.7)
    ax.set_xlabel('Lags(s)')
    ax.set_ylabel('Weights')
    ax.legend()
    ax.grid(which='both', alpha=0.25)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)
    return dc_gains(w, X_std, y_std, channels)


def Stats_Table_Plot(stats, dc=None, run_type='Sweep', training_type='Noisy', save_dir=None, show=True):
    """Render the per-cavity summary as a table figure.

    stats : long-form frame from results.suppression_stats (one row per cavity x set)
    dc    : optional {cavity: DataFrame(channel, FIR_DC_weights)} of master-filter DC gains
    """
    dc = dc or {}
    trained = training_type.strip().capitalize()
    other = 'Quiet' if trained == 'Noisy' else 'Noisy'
    train_tag, other_tag = (('LOFO', 'master') if run_type == 'Sweep' else ('blind', 'blind'))
    sets = [(trained, f'{trained} {train_tag}'), (other, f'{other} {other_tag}'), ('All', 'All')]

    def fmt(mean, sem, nd=2):
        if not np.isfinite(mean):
            return '—'
        return f'{mean:.{nd}f}' if not np.isfinite(sem) else f'{mean:.{nd}f} ± {sem:.{nd}f}'

    def n_label(s):
        n = stats.loc[stats['set'] == s, 'n'].unique()
        return f' (n={n[0]})' if len(n) == 1 and n[0] > 0 else ''

    header = (['Cavity', 'α']
              + [f'FIR supp. (x)\n{lbl}{n_label(s)}' for s, lbl in sets]
              + [f'Delay supp. (x)\n{lbl}' for s, lbl in sets]
              + [f'Var. expl. (%)\n{trained} {train_tag}', 'Master-filter DC gains'])

    body, n_lines = [], []
    for cav, g in stats.groupby('cavity', sort=False):
        by_set = g.set_index('set')
        a = g['alpha'].iloc[0]
        row = [cav, f'{a:.0e}' if np.isfinite(a) else '—']
        row += [fmt(by_set.loc[s, 'supp_mean'], by_set.loc[s, 'supp_sem']) for s, _ in sets]
        row += [fmt(by_set.loc[s, 'supp_Delay_mean'], by_set.loc[s, 'supp_Delay_sem']) for s, _ in sets]
        row.append(fmt(by_set.loc[trained, 'variance_explained_percent_mean'],
                       by_set.loc[trained, 'variance_explained_percent_sem']))
        d = dc.get(cav)
        if d is not None and len(d):
            width = max(len(c) for c in d['channel'])
            row.append('\n'.join(f'{c:<{width}} {v:+.3f}' for c, v in zip(d['channel'], d['FIR_DC_weights'])))
        else:
            row.append('—')
        body.append(row)
        n_lines.append(max(cell.count('\n') + 1 for cell in row))

    line_h = 0.17                               # inches per text line
    heights = [2] + n_lines                     # header holds two lines
    fig_h = line_h * (sum(heights) + len(heights)) + 0.6
    fig, ax = plt.subplots(figsize=(15, fig_h))
    ax.axis('off')

    tab = ax.table(cellText=body, colLabels=header, cellLoc='center', loc='upper center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.auto_set_column_width(list(range(len(header))))

    total = sum(h + 1 for h in heights)
    dc_col = len(header) - 1
    for (r, c), cell in tab.get_celld().items():
        cell.set_height((heights[r] + 1) / total)
        cell.set_edgecolor('#b0b0b0')
        if r == 0:
            cell.set_facecolor('#1f3b5c')
            cell.get_text().set_color('white')
            cell.get_text().set_fontweight('bold')
        else:
            cell.set_facecolor('#f2f5f9' if r % 2 else 'white')
            if c == 0:
                cell.get_text().set_fontweight('bold')
            if c == dc_col:
                cell.get_text().set_family('monospace')
                cell.get_text().set_fontsize(8)
                cell.set_text_props(ha='left')
                cell.PAD = 0.02

    ax.set_title(f'{run_type} summary — trained on {trained} (mean ± SEM)', fontweight='bold', pad=8)
    _finish(fig, save_dir, f'{run_type}_{trained}_stats_table', show)


def Blind_Plots(Results_library, cav, band=FREQ_BAND, time_chunk=(5000, 10000), gap = Causality_gap, K = TAPS, bandpass_plot=False, save_dir = None, show = True, training_type='Noisy'):
    # Loop through the two blind data types
    for data_type in ['Blind_Noisy', 'Blind_Quiet']:

        # Skip if there are no folders loaded for this data type
        if data_type not in Results_library or not Results_library[data_type]:
            continue

        for name, folder_data in Results_library[data_type].items():
            f = folder_data['f']
            f_coh = folder_data['f_coh']

            type_label = data_type.replace('_', ' ')

            fig, ax = plt.subplots(3, 1, figsize=(10, 15))

            # First Plot: Physical ASD
            ax[0].loglog(f, folder_data['y_ASD'], color='navy', lw=2.4, zorder=6, label='Optical Target')
            ax[0].loglog(f, folder_data['yhat_ASD'], color='maroon', lw=1.8, zorder=4, ls='--', label='FIR')
            ax[0].loglog(f, folder_data['Res_ASD'], color='darkgreen', lw=1.6, zorder=3, ls=':', label='FIR Residual')
            if 'Delay_ASD' in folder_data:
                ax[0].loglog(f, folder_data['Delay_ASD'], color='darkorange', lw=1.8, zorder=4, ls='-.', label='Delay Predicted')
                ax[0].loglog(f, folder_data['Delay_Res_ASD'], color='gold', lw=1.6, zorder=3, ls=':', label='Delay Residual')
            
            ax[0].set_xlim(0.020, 0.5)
            ax[0].set_ylim(1e-9, 1e-4)
            ax[0].axvspan(band[0], band[1], color='gold', alpha=0.10, label=f'band {band[0]*1e3:.0f}-{band[1]*1e3:.0f} mHz')
            ax[0].set_xlabel('Frequency (Hz)')
            ax[0].set_ylabel(r'ASD (m/$\sqrt{\rm Hz}$)')
            ax[0].set_title(f'{cav} — blind folder {name} ({type_label}): ASD of Predicted, Optical and Residual')
            ax[0].grid(which='both', alpha=0.25)
            ax[0].legend(loc='lower left', fontsize=8)

            # Second plot: Time Series Chunk
            if bandpass_plot:
                yhat = bandpass(folder_data['yhat'])
            else:
                yhat = folder_data['yhat']
                
            time_ax = np.arange(time_chunk[0], time_chunk[1]) / FS
            ax[1].plot(time_ax, folder_data['y'][time_chunk[0]:time_chunk[1]] * 1e9, color='navy', zorder=6, label='Optical Target')
            ax[1].plot(time_ax, yhat[time_chunk[0]:time_chunk[1]] * 1e9, color='maroon', zorder=4, label='FIR')
            
            if 'Delay' in folder_data:
                ax[1].plot(time_ax, folder_data['Delay'][time_chunk[0]:time_chunk[1]] * 1e9, color='darkorange', lw=1.3, zorder=3, ls='-.', label='Delay')
            
            ax[1].set_xlabel('Time (s)')
            ax[1].set_ylabel('Amplitude (nm)')
            ax[1].set_title(f'{cav} — blind folder {name} ({type_label}): Time series of Optical vs Predicted')
            ax[1].grid(which='both', alpha=0.25)
            ax[1].legend(loc='upper right', fontsize=8)

            # Metrics Box
            metrics = (
                f'Mean 100–300 mHz BLRMS: {folder_data["mean_blrms"]:.0f} nm/s\n'
                f'CRMS Optical: {folder_data["CRMS_Real"]:.2e} m\n'
                f'CRMS FIR Residual: {folder_data["CRMS_Res"]:.2e} m\n'
                f'Suppression: {folder_data["supp"]: .2f} x\n'
                f'In-band Variance Explained: {folder_data["variance_explained_percent"]:.1f}%\n'
                f'Taps = {K}, Causality Gap = {gap}'
            )
            
            if 'CRMS_Delay_Res' in folder_data:
                metrics += (
                    f'\nCRMS Delay Res: {folder_data["CRMS_Delay_Res"]:.2e} m\n'
                    f'Delay Suppr : {folder_data["supp_Delay"]: .2f} x'
                )
                
            ax[1].text(0.05, 0.95, metrics, transform=ax[1].transAxes, fontsize=10,
                       ha='left', va='top', family='monospace', zorder=1000, 
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='lightgray', alpha=1.0))

            # Third Plot: Coherence
            ax[2].semilogx(f_coh, folder_data['FIR_coh'], color='maroon', lw=1.8, zorder=4, label='FIR Coherence')
            ax[2].semilogx(f_coh, folder_data['Combo_coh'], color='navy', lw=1.8, zorder=6, label='Combo Coherence')
            ax[2].set_xlabel('Frequency (Hz)')
            ax[2].set_ylabel('Coherence')
            ax[2].set_title(f'{cav} — blind folder {name} ({type_label}): Coherence of Predicted and Combo with Optical Target')
            ax[2].set_xlim(0.020, 0.5)
            ax[2].grid(which='both', alpha=0.25)
            ax[2].axvspan(band[0], band[1], color='gold', alpha=0.10, label=f'band {band[0]*1e3:.0f}-{band[1]*1e3:.0f} mHz')
            ax[2].legend(loc='upper right', fontsize=8)

            print(f"Mean 100–300 mHz BLRMS: {folder_data['mean_blrms']:.0f} nm/s")

            r = folder_data['y'] - folder_data['yhat']
            print('finite y:', np.isfinite(folder_data['y']).mean(),
                  ' finite yhat:', np.isfinite(folder_data['yhat']).mean(),
                  ' finite resid:', np.isfinite(r).mean())
            print('max |yhat|:', np.nanmax(np.abs(folder_data['yhat'])), ' max |y|:', np.nanmax(np.abs(folder_data['y'])))
            print('CRMS y:', CRMS_Inband(folder_data['y']), ' CRMS resid:', CRMS_Inband(r),
                  'supp:', CRMS_Inband(folder_data['y'])/CRMS_Inband(r))
            
            band_low_mhz = 1000.0 * band[0]
            band_high_mhz = 1000.0 * band[1]

            print(f"FIR explained {folder_data['variance_explained_percent']:.3f}% of the optical Variance in frequency band of {band_low_mhz:.0f}–{band_high_mhz:.0f} mHz: ")

            amp_ratio = np.nanmax(np.abs(folder_data['yhat'])) / np.nanmax(np.abs(folder_data['y']))
            if amp_ratio > 3:
                print(f' Prediction peak is {amp_ratio:.1f}× the true signal — out-of-band overfitting, ridge likely too low')

            _finish(fig, save_dir, f'{cav}_train{training_type}_{data_type}_{name}', show)          # Blind_Plots



def Sweep_Plots(library, cav, channels, suppression_plot='Noisy', training_type='Noisy', band=FREQ_BAND, time_chunk=(5000, 10000), save_dir = None, show = True):
    # Extracts the nested dictionaries
    lofo_lib = library['LOFO_Training']
    other_lib = library.get('Other', {})

    lofo_names = list(lofo_lib.keys())
    other_names = list(other_lib.keys())

    # Calculates Vector Math only on the LOFO training folds
    W = np.array([lofo_lib[name]['weights'] for name in lofo_names])
    w_mean = np.mean(W, axis=0)
    C = len(channels)
    K = TAPS

    W_reshaped = W.reshape(len(lofo_names), C, K)
    w_mean_reshaped = w_mean.reshape(C, K)

    # Plot 1: Bode Plot
    fig, ax = plt.subplots(2, C, figsize=(4.5 * C, 6.5), sharex=True)

    # Safeguard for single-channel cavities
    if C == 1:
        ax = ax[:, np.newaxis]

    cmap = plt.cm.plasma(np.linspace(0, 0.9, len(lofo_names)))

    for c in range(C):
        ax_mag = ax[0, c]
        ax_phase = ax[1, c]

        # Plots individual LOFO splits
        for k in range(len(lofo_names)):
            freqs, H = freqz(W_reshaped[k, c, :], a=1, fs=FS, worN=1024)
            mag = 20 * np.log10(np.abs(H) + 1e-10)
            phase = np.unwrap(np.angle(H)) * (180 / np.pi)

            ax_mag.semilogx(freqs, mag, color=cmap[k], lw=0.9, alpha=0.5)
            ax_phase.semilogx(freqs, phase, color=cmap[k], lw=0.9, alpha=0.5)

        # Plots the Mean Filter over the top
        freqs, H_mean = freqz(w_mean_reshaped[c, :], a=1, fs=FS, worN=1024)
        ax_mag.semilogx(freqs, 20 * np.log10(np.abs(H_mean) + 1e-10), 'k-', lw=2.2, label='Mean Filter')
        ax_phase.semilogx(freqs, np.unwrap(np.angle(H_mean)) * (180 / np.pi), 'k-', lw=2.2)

        ax_mag.set_title(f"Channel: {channels[c]}", fontweight='bold')
        ax_mag.axvspan(band[0], band[1], color='gold', alpha=0.15)
        ax_phase.axvspan(band[0], band[1], color='gold', alpha=0.15)
        ax_mag.grid(which='both', alpha=0.25)
        ax_phase.grid(which='both', alpha=0.25)

        if c == 0:
            ax_mag.set_ylabel('Magnitude (dB)')
            ax_phase.set_ylabel('Phase (deg)')
            ax_mag.legend(loc='lower left', fontsize=8)

        ax_phase.set_xlabel("Frequency (Hz)")
        ax_phase.set_xlim(0.01, 0.5)

    fig.suptitle(f"{cav} FIR Frequency Response Stability Across {len(lofo_names)} Folds", fontsize=14, fontweight='bold')
    _finish(fig, save_dir, f'{cav}_Sweep_{training_type}_bode', show)


    # Plot 2: Suppression
    plot_selection = suppression_plot.strip().capitalize()
    valid_plot_selections = {'Noisy', 'Quiet', 'All'}

    if plot_selection not in valid_plot_selections:
        raise ValueError("suppression_plot must be 'Noisy', 'Quiet', or 'All'")

    training_data_type = training_type.strip().capitalize()
    other_data_type = 'Quiet' if training_data_type == 'Noisy' else 'Noisy'

    plot_training = plot_selection in {training_data_type, 'All'}
    plot_other = plot_selection in {other_data_type, 'All'}

    if plot_other and not other_names:
        raise ValueError(
            f"suppression_plot='{plot_selection}' requires the "
            f"{other_data_type} Sweep predictions, but they were not "
            "evaluated. Set eval_other = True."
        )

    fig, ax = plt.subplots(figsize=(7, 4))
    plotted_suppression = []
    plotted_any = False

    if plot_training:
        lofo_supp = np.array([lofo_lib[name]['supp'] for name in lofo_names], dtype=float)
        ax.scatter(lofo_names, lofo_supp, color='navy', s=50, marker='o', zorder=5, label=f'{training_data_type} LOFO predictions')
        plotted_suppression.append(lofo_supp)
        plotted_any = True

    if plot_other:
        other_supp = np.array([other_lib[name]['supp'] for name in other_names], dtype=float)

        if plot_training:
            ax.axvline(x=len(lofo_names) - 0.5, color='gray', linestyle='--', lw=1.2, alpha=0.6)

        ax.scatter(other_names, other_supp, color='maroon', s=100, marker='*', zorder=5, label=f'{other_data_type} master-filter predictions')
        plotted_suppression.append(other_supp)
        plotted_any = True

    if not plotted_any:
        raise ValueError('No suppression predictions were selected for plotting')

    all_plotted_suppression = np.concatenate(plotted_suppression)
    finite_suppression = all_plotted_suppression[np.isfinite(all_plotted_suppression)]

    if finite_suppression.size == 0:
        raise ValueError('No finite suppression values are available to plot')

    # Mean suppression and standard error of the mean
    mean_suppression = np.mean(finite_suppression)

    if finite_suppression.size > 1:
        suppression_standard_error = np.std(finite_suppression, ddof=1) / np.sqrt(finite_suppression.size)
    else:
        suppression_standard_error = np.nan

    print("\n" + "=" * 64)
    print(f"{cav} SWEEP SUPPRESSION STATISTICS")
    print("=" * 64)
    print(f"Number of plotted blind realizations : {finite_suppression.size}")
    print(f"Mean suppression                    : {mean_suppression:.2f} ± {suppression_standard_error:.2f}")
    print("=" * 64)

    suppression_ylim_upper = np.max(finite_suppression)*1.25

    ax.grid(which='both', alpha=0.25)
    ax.set_title(f'{cav} Suppression: Train {training_data_type}, Plot {plot_selection}', fontweight='bold')
    ax.set_xlabel('GPS Dates')
    ax.set_ylabel('In-Band Suppression (x)')
    ax.set_ylim(0.0, suppression_ylim_upper)
    ax.legend(loc='upper right', framealpha=0.9)

    plt.xticks(rotation=45, ha='right')
    _finish(fig, save_dir, f'{cav}_Sweep_{training_data_type}_suppression', show)

    # Plot 3: Suppression versus mean 100–300 mHz BLRMS
    fig, ax = plt.subplots(figsize=(6, 5))
    plotted_blrms = False

    if plot_training:
        lofo_mean_blrms = np.array([lofo_lib[name]['mean_blrms'] for name in lofo_names], dtype=float)
        lofo_suppression = np.array([lofo_lib[name]['supp'] for name in lofo_names], dtype=float)

        lofo_mask = (np.isfinite(lofo_mean_blrms) & np.isfinite(lofo_suppression))

        if np.any(lofo_mask):
            ax.scatter(lofo_mean_blrms[lofo_mask], lofo_suppression[lofo_mask], color='navy', s=50, marker='o', zorder=5, label=f'{training_data_type} LOFO predictions')
            plotted_blrms = True

    if plot_other:
        other_mean_blrms = np.array([other_lib[name]['mean_blrms'] for name in other_names], dtype=float)
        other_suppression = np.array([other_lib[name]['supp'] for name in other_names], dtype=float)

        other_mask = (np.isfinite(other_mean_blrms) & np.isfinite(other_suppression))

        if np.any(other_mask):
            ax.scatter(other_mean_blrms[other_mask], other_suppression[other_mask], color='maroon', s=50, marker='*', zorder=5, label=f'{other_data_type} master-filter predictions')
            plotted_blrms = True

    if not plotted_blrms:
        raise ValueError('No finite BLRMS and suppression pairs are available to plot')

    ax.grid(which='both', alpha=0.25)
    ax.set_title(f'{cav}: Suppression vs Mean 100–300 mHz BLRMS', fontweight='bold')
    ax.set_xlabel('Mean 100–300 mHz BLRMS')
    ax.set_ylabel('In-Band Suppression (x)')
    ax.legend(loc='best', framealpha=0.9)
    ax.set_ylim(0.0, suppression_ylim_upper)              
    _finish(fig, save_dir, f'{cav}_Sweep_{training_data_type}_suppression_vs_blrms', show)


#:::::::::::::: Linearity metrics ::::::::::::::::

# Fixed colour per CPS channel position, distinguishable for colour-blind readers
CHANNEL_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']


# What each linearity figure tests and how to read it. LINEARITY_GUIDE.md has the long
# version, with where the numbers come from.
LINEARITY_CAPTIONS = {
    'reach': [
        'TESTS: how much of the optical target ANY linear filter of the CPS channels could explain.',
        'LEFT: coherence = fraction of the target power that is linearly predictable. Read the black curve (all channels). '
        '0.90 allows about 3x suppression, 0.99 about 10x, 0.999 about 30x. Near the dotted floor it is no better than noise.',
        'RIGHT: the gap between FIR Residual and Linear limit is what a better LINEAR filter could still win. '
        'Curves on top of each other: nothing left to win linearly.'],
    'nulls': [
        'TESTS: whether the coherence is real, by pairing the channels with data they cannot be related to '
        '(the same day shifted by 50+ minutes, or another day).',
        'GOOD: dots far above squares and diamond. A channel level with its square adds nothing alone, but may still help in combination.',
        'NORMAL NULLS: one channel about 0.05. All channels: other-day about 0.24 for 6 channels (0.16 for 4), time-shifted about 0.39 (0.25). '
        'These come from finite averaging, not physics. SUSPICIOUS: an other-day null above about 0.30.'],
    'stationarity': [
        'TESTS: whether the CPS-to-target coupling holds still for 4 hours, as a fixed filter assumes.',
        'MIDDLE (the useful panel): scatter of a line around its mean below 5% is steady, 5-15% is typical, above 20% means drift, '
        'or a CPS combo out of step with the target (PRCL, whose gain panels are not meaningful).',
        'LEFT: 0.98 or more is expected, but short blocks read high even for noise. RIGHT: a slope alone is NOT evidence of '
        'non-linearity, since purely linear data can show one too.'],
    'rank_vs_linear': [
        'TESTS: whether the relation is a straight line (Pearson) or curved, such as saturation (raises Spearman).',
        'LEFT: for a LINEAR relation Spearman sits slightly BELOW Pearson: ratio about 0.98 at a peak of 0.75, 0.99 at 0.90. '
        'A ratio 0.01-0.02 above that: mild saturation. 0.04 or more above: strong.',
        'RIGHT: below 0.03 is noise, 0.1 is leftover linear coupling worth 1% of the residual power, 0.3 is worth 9%. '
        'Neither curve can see a symmetric effect (y ~ x^2); the headroom figure can.'],
    'headroom': [
        'TOP, TESTS how close the FIR is to the best linear filter: 95% of the limit or more is as good as it gets, 85-95% is good, '
        'below 80% a better linear filter is worth trying. Slightly above 100% is estimation error.',
        'BOTTOM, TESTS what the FIR left behind. Points ON the black dash: only linear dependence is left, no sign of non-linearity. '
        'ABOVE the dash: possible non-linearity. High but on the dash: leftover linear coupling.',
        'BALLPARK: scatter of a single point is +-0.025, so take one seriously at 0.05 above its dash, or an average of 15 at 0.02 above. '
        'A non-linear model could then gain roughly: 0.05 above = 3%, 0.10 = 5-12%, 0.20 = 15-30% more suppression.'],
    'table': [
        'FIR / LIMIT: how close the FIR is to the best linear filter. 95% or more: as good as linear gets; 85-95%: good; below 80%: room for a better linear filter.',
        'COHERENCE, ALL CHANNELS: 0.99 allows about 10x suppression, 0.999 about 30x. OTHER-DAY NULL: should be about 0.24 (6 channels) or 0.16 (4, MICH); above 0.30 is suspicious.',
        'TARGET SPEARMAN/PEARSON: just below 1 is what a linear relation gives; above 1 suggests saturation.',
        'RESIDUAL |PEARSON|: linear coupling the FIR missed. Below 0.03 is noise, 0.1 is 1% of the residual power, 0.3 is 9%.',
        'RESIDUAL dCor: compare with "if only linear". Equal: no sign of non-linearity. Higher by 0.02 or more: possible non-linearity. Lower: no sign either.'],
}


def _linearity_groups(results, run_type, training_type):
    """(group, label, colour, marker) of the groups present, the trained regime first."""
    trained = training_type.strip().capitalize()
    other = 'Quiet' if trained == 'Noisy' else 'Noisy'
    g_train, g_other = split_groups(run_type, trained)
    tags = ('LOFO', 'master filter') if run_type == 'Sweep' else ('blind', 'blind')
    groups = [(g_train, f'{trained} {tags[0]}', 'navy', 'o'), (g_other, f'{other} {tags[1]}', 'maroon', '*')]
    return [g for g in groups if results.get(g[0])]


def Linearity_Plots(results, cav, channels, run_type='Sweep', training_type='Noisy', band=FREQ_BAND,
                    save_dir=None, show=True, captions=True):
    """Figures of the linearity metrics of one cavity, from linearity.Linearity_Eval or
    load_results(..., kind='linearity'). Curves are medians over the folders of a group.
    captions : write what each figure tests and how to read it underneath"""
    cap = LINEARITY_CAPTIONS if captions else {}
    groups = _linearity_groups(results, run_type, training_type)
    if not groups:
        print(f'  no linearity metrics to plot for {cav}')
        return
    tag = f'{cav}_{run_type}_{training_type.strip().capitalize()}_linearity'
    R = len(groups)
    labels = [c[3:] if c.startswith('CPS') else c for c in channels]
    stack = lambda group, key: np.array([d[key] for d in results[group].values()])
    ms = {'o': 5, '*': 8}

    # Plot 1: How far can linear methods get
    fig, axes = plt.subplots(R, 2, figsize=(14, 4.6 * R), squeeze=False, sharex=True)
    for (group, label, _, _), ax in zip(groups, axes):
        f = stack(group, 'f')[0]
        coh, multi = stack(group, 'ch_coh'), stack(group, 'multi_coh')
        n = len(multi)
        for c, name in enumerate(labels):
            ax[0].semilogx(f, np.median(coh[:, c], axis=0), color=CHANNEL_COLORS[c % len(CHANNEL_COLORS)], lw=1.2, label=name)
        ax[0].fill_between(f, multi.min(axis=0), multi.max(axis=0), color='k', alpha=0.15, lw=0)
        ax[0].semilogx(f, np.median(multi, axis=0), color='k', lw=2.2, label='All channels')
        ax[0].axhline(np.median(stack(group, 'multi_coh_bias')), color='gray', ls=':', lw=1.4, label='All channels, bias floor')
        ax[0].set_ylim(0, 1.02)
        ax[0].set_ylabel('Coherence')
        ax[0].set_title(f'{label} (n={n}): coherence with the optical target')

        target = stack(group, 'target_ASD')
        bias = stack(group, 'multi_coh_bias')[:, None]   # same correction as ceiling_unbiased
        multi_floor = target * np.sqrt((1 - multi) / (1 - bias))
        ax[1].loglog(f, np.median(target, axis=0), color='navy', lw=2.2, label='Optical Target')
        ax[1].loglog(f, np.median(stack(group, 'resid_ASD'), axis=0), color='maroon', lw=1.8, label='FIR Residual')
        ax[1].loglog(f, np.median(multi_floor, axis=0), color='darkgreen', lw=1.8, ls='--', label='Linear limit')
        ax[1].set_ylim(1e-10, 1e-5)
        ax[1].set_ylabel(r'ASD (m/$\sqrt{\rm Hz}$)')
        ax[1].set_title(f'{label} (n={n}): FIR residual against the linear limit')
        for a in ax:
            a.axvspan(band[0], band[1], color='gold', alpha=0.10)
            a.set_xlim(0.020, 0.5)
            a.grid(which='both', alpha=0.25)
        ax[1].legend(loc='lower left', fontsize=8)
    # the channel curves fill the axes, so their legend goes below
    axes[-1, 0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), fontsize=8, ncol=4)
    for a in axes[-1]:
        a.set_xlabel('Frequency (Hz)')
    fig.suptitle(f'{cav}: how far linear methods can get', fontweight='bold')
    _finish(fig, save_dir, f'{tag}_reach', show, caption=cap.get('reach'))

    # Plot 2: Coherence against its nulls
    fig, axes = plt.subplots(1, R, figsize=(7 * R, 4.4), squeeze=False, sharey=True)
    x = np.arange(len(labels) + 1)
    for (group, label, color, _), ax in zip(groups, axes[0]):
        real = np.column_stack([stack(group, 'ch_median_coh'), stack(group, 'multi_median_coh')])
        null = np.column_stack([stack(group, 'ch_shift_null'), stack(group, 'multi_shift_null')])
        for k, (vals, col, mark, dx, lbl) in enumerate([(real, color, 'o', -0.12, 'Aligned'),
                                                        (null, 'gray', 's', 0.12, 'Time-shifted null')]):
            ax.plot(np.repeat(x[None, :] + dx, len(vals), axis=0).ravel(), vals.ravel(), mark, color=col, ms=3, alpha=0.3, lw=0)
            ax.plot(x + dx, np.median(vals, axis=0), mark, color=col, ms=8, lw=0, label=lbl)
        cross = stack(group, 'multi_cross_null')
        if np.isfinite(cross).any():
            ax.plot(x[-1], np.nanmedian(cross), 'D', color='darkorange', ms=8, lw=0, label='Other-day null', zorder=6)
        ax.axvline(len(labels) - 0.5, color='gray', lw=0.8, alpha=0.6)
        ax.set_xticks(x, labels + ['All'], rotation=45, ha='right')
        ax.set_ylim(0, 1.05)
        ax.set_title(f'{label} (n={len(real)})')
        ax.grid(alpha=0.25)
        ax.legend(loc='upper left', fontsize=8)
    axes[0, 0].set_ylabel(f'Median coherence, {band[0]*1e3:.0f}-{band[1]*1e3:.0f} mHz')
    fig.suptitle(f'{cav}: coherence with the optical target against unrelated data', fontweight='bold')
    _finish(fig, save_dir, f'{tag}_nulls', show, caption=cap.get('nulls'))

    # Plot 3: Stationarity of the coupling
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for group, label, color, mark in groups:
        for k, d in enumerate(results[group].values()):
            kw = dict(color=color, alpha=0.35, lw=0.9)
            ax[0].plot(d['block_hours'], d['block_coh'], **kw)
            ax[1].plot(d['block_hours'], d['block_gain'], **kw)
            ax[2].plot(d['block_amp'] * 1e9, d['block_gain'], mark, color=color, alpha=0.45, ms=ms[mark] - 1, mew=0)
        ax[0].plot([], [], color=color, label=label)
        ax[1].plot([], [], color=color, label=label)
        ax[2].plot([], [], mark, color=color, label=label)
    ax[0].axhline(next(iter(results[groups[0][0]].values()))['block_coh_bias'], color='gray', ls=':', lw=1.4, label='Bias floor')
    ax[0].set_ylabel('Coherence, all channels')
    ax[0].set_title('Coherence per block')
    ax[1].set_ylabel('Scalar gain')
    ax[1].set_title('Gain per block')
    ax[2].set_xscale('log')
    ax[2].set_xlabel('In-band CPS combo RMS of the block (nm)')
    ax[2].set_ylabel('Scalar gain')
    ax[2].set_title('Gain vs amplitude')
    for a in ax[:2]:
        a.set_xlabel('Time (hours)')
    for a in ax:
        a.grid(which='both', alpha=0.25)
        a.legend(loc='best', fontsize=8)
    fig.suptitle(f'{cav}: stationarity of the coupling, one line per folder', fontweight='bold')
    _finish(fig, save_dir, f'{tag}_stationarity', show, caption=cap.get('stationarity'))

    # Plot 4: Rank vs linear correlation across the lag
    fig, axes = plt.subplots(R, 2, figsize=(12, 3.8 * R), squeeze=False, sharex=True)
    for (group, label, _, _), ax in zip(groups, axes):
        lags = stack(group, 'lags')[0]
        for a, which, title in ((ax[0], 'target', 'CPS combo vs optical target'),
                                (ax[1], 'resid', 'CPS combo vs FIR residual')):
            for key, name, col, ls in (('pearson', 'Pearson (linear)', '#2a78d6', '-'),
                                       ('spearman', 'Spearman (rank)', '#eb6834', '--')):
                c = np.abs(stack(group, f'scan_{key}_{which}'))
                a.fill_between(lags, c.min(axis=0), c.max(axis=0), color=col, alpha=0.12, lw=0)
                a.plot(lags, np.median(c, axis=0), color=col, ls=ls, lw=1.8, label=name)
            a.set_ylim(0, 1)
            a.set_title(f'{label}: {title}', fontsize=11)
            a.grid(alpha=0.25)
            a.legend(loc='upper right', fontsize=8)
        ax[0].set_ylabel('|Correlation|')
    for a in axes[-1]:
        a.set_xlabel('Lag (s), CPS leads for +')
    fig.suptitle(f'{cav}: rank vs linear correlation (median and range over folders)', fontweight='bold')
    _finish(fig, save_dir, f'{tag}_rank_vs_linear', show, caption=cap.get('rank_vs_linear'))

    # Plot 5: The headline - linear headroom, and what is left for a non-linear model
    n_all = sum(len(results[g[0]]) for g in groups)
    fig, ax = plt.subplots(2, 1, figsize=(max(7, 0.42 * n_all + 2), 8), sharex=True)
    pos, ticks = 0, []
    for group, label, color, mark in groups:
        xs = np.arange(pos, pos + len(results[group]))
        if pos:
            for a in ax:
                a.axvline(pos - 0.5, color='gray', ls='--', lw=1.2, alpha=0.6)
        pos += len(xs)
        ticks += list(results[group])
        ach, ceil = stack(group, 'achieved'), stack(group, 'ceiling_unbiased')
        ax[0].vlines(xs, ach, ceil, color='lightgray', lw=2, zorder=1)
        ax[0].plot(xs, ceil, '_', color='k', ms=12, mew=2, lw=0, label='Linear limit' if group == groups[0][0] else None)
        ax[0].plot(xs, ach, mark, color=color, ms=ms[mark] + 2, lw=0, label=f'FIR, {label}')

        first = group == groups[0][0]
        ax[1].plot(xs, stack(group, 'dcor_resid'), mark, color=color, ms=ms[mark] + 2, lw=0, zorder=5, label=f'dCor, {label}')
        ax[1].plot(xs, stack(group, 'dcor_if_linear_resid'), '_', color='k', ms=12, mew=2, lw=0, label='Expected if only linear dependence is left' if first else None)
        ax[1].plot(xs, stack(group, 'dcor_null_resid'), ':', color='gray', lw=1.4, label='Unrelated data' if first else None)
    ax[0].set_ylabel('In-Band Suppression (x)')
    ax[0].set_title('FIR suppression against the best any linear filter could do')
    ax[1].set_ylabel('Distance correlation')
    ax[1].set_title('CPS combo vs FIR residual: dependence the linear filter left behind')
    ax[1].set_xticks(np.arange(pos), ticks, rotation=90, fontsize=8)
    ax[1].set_xlabel('GPS Dates')
    for a in ax:
        a.grid(alpha=0.25)
        a.set_ylim(0, a.get_ylim()[1] * 1.15)   # room for the legend above the points
        a.legend(loc='upper left', fontsize=8, ncol=4)
    fig.suptitle(f'{cav}: is there anything left for a non-linear model?', fontweight='bold')
    _finish(fig, save_dir, f'{tag}_headroom', show, caption=cap.get('headroom'))


def Linearity_Table_Plot(df, run_type='Sweep', training_type='Noisy', save_dir=None, show=True, captions=True):
    """Render the linearity metrics of every cavity as a table figure.

    df : one row per folder, from results.summary_table(..., kind='linearity')"""
    trained = training_type.strip().capitalize()
    other = 'Quiet' if trained == 'Noisy' else 'Noisy'
    regimes = dict(zip(split_groups(run_type, training_type), (trained, other)))

    def fmt(x, nd):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return '—'
        sem = f' ± {np.std(x, ddof=1) / np.sqrt(x.size):.{nd}f}' if x.size > 1 else ''
        return f'{np.mean(x):.{nd}f}{sem}'

    columns = [('FIR supp. (x)', 'achieved', 2), ('Linear limit (x)', 'ceiling_unbiased', 2),
               ('FIR / limit (%)', 'ceiling_unbiased_percent', 1),
               ('Coherence\nall channels', 'multi_median_coh', 3), ('Coherence\nother-day null', 'multi_cross_null', 3),
               ('Target\nSpearman/Pearson', 'rank_ratio_target', 3),
               ('Residual\n|Pearson|', 'pearson_resid', 3), ('Residual\ndCor', 'dcor_resid', 3),
               ('Residual dCor\nif only linear', 'dcor_if_linear_resid', 3), ('Residual dCor\nunrelated data', 'dcor_null_resid', 3)]
    header = ['Cavity', 'Folders'] + [c[0] for c in columns]
    body = []
    for cav, by_cav in df.groupby('cavity', sort=False):
        for group, regime in regimes.items():
            g = by_cav[by_cav['group'] == group]
            if len(g):
                body.append([cav, f'{regime} (n={len(g)})'] + [fmt(g[k], nd) for _, k, nd in columns])

    fig, ax = plt.subplots(figsize=(17, 0.34 * (len(body) + 2) + 0.6))
    ax.axis('off')
    tab = ax.table(cellText=body, colLabels=header, cellLoc='center', loc='upper center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.auto_set_column_width(list(range(len(header))))
    for (r, c), cell in tab.get_celld().items():
        cell.set_height((2 if r == 0 else 1) / (len(body) + 2))
        cell.set_edgecolor('#b0b0b0')
        if r == 0:
            cell.set_facecolor('#1f3b5c')
            cell.get_text().set_color('white')
            cell.get_text().set_fontweight('bold')
        else:
            cell.set_facecolor('#f2f5f9' if r % 2 else 'white')
            if c == 0:
                cell.get_text().set_fontweight('bold')
    ax.set_title(f'{run_type} linearity metrics — trained on {trained} (mean ± SEM over folders)', fontweight='bold', pad=8)
    _finish(fig, save_dir, f'{run_type}_{trained}_linearity_table', show,
            caption=LINEARITY_CAPTIONS['table'] if captions else None)
