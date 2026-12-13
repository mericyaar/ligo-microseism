# Reading the linearity metrics

The FIR is a linear filter. These metrics ask two questions about it:

1. **Could a better linear filter do more?** Compare the FIR with the best any linear filter could reach.
2. **Is there anything left for a non-linear model?** Look at what the FIR failed to remove (the *residual*) and test whether it still depends on the CPS channels.

No non-linear model is fitted, so these numbers say whether one is worth trying, not how well it would do.

## Quick reference

| Number (name in the results files) | Nothing to see | Worth a look | Strong |
|---|---|---|---|
| FIR / linear limit (`ceiling_unbiased_percent`) | 95% or more: at the limit | 85–95%: good, small gain left | below 80%: a better linear filter should help |
| Residual dCor above "if only linear" (`dcor_resid` − `dcor_if_linear_resid`), average of 15 folders | below 0.02 | 0.02–0.05 | above 0.05: try a non-linear model |
| Same, for one folder | below 0.05 | 0.05–0.10 | above 0.10 |
| Residual \|Pearson\| (`pearson_resid`) | below 0.03 | 0.03–0.2 | above 0.3: the FIR is missing linear coupling |
| Target Spearman/Pearson, above the linear value in section 4 | below 0.005 | 0.01–0.02: mild saturation | above 0.04: strong saturation |
| Gain scatter (`gain_std` / `gain_mean`) | below 5% | 5–15% | above 20%: drift, or a misaligned combo |
| Other-day null, 6 channels (`multi_cross_null`) | 0.22–0.27 | 0.27–0.30 | above 0.30: something is wrong |

The cut-offs are rules of thumb. The last section says where they come from.

**If you only look at two things:** FIR / linear limit (question 1) and the residual dCor against its "if only linear" value (question 2). Both are in the headroom figure.

## 1. How far can linear methods get? (`reach`, top of `headroom`)

**Coherence** is the fraction of the target's power, at one frequency, that a linear filter could predict from the CPS channels. The *multiple* coherence uses all channels together and is the one that matters. Single channels score low because most targets are differences between channels.

It has to be very close to 1 for good suppression, since the best suppression is 1/√(1 − coherence):

| Coherence | 0.75 | 0.90 | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|---|---|
| Best linear suppression | 2× | 3× | 10× | 32× | 100× |

**Linear limit** (`ceiling_unbiased`) is this suppression over the whole band. It is a generous limit: it may use future samples and is refitted to each folder, so a causal filter trained on other days should land somewhat below it. Values slightly above 100% (up to about 103% so far) are estimation error.

Use `ceiling_unbiased`, not `ceiling`. The latter is the notebook's original number, which reads 9–15% too high because fitting several channels to a finite record always explains a little noise.

**A useful bound:** suppression alone already limits the non-linearity. At 30× suppression, everything the FIR cannot explain, sensor noise included, is 1/30² ≈ 0.1% of the target's power.

## 2. Is the coherence real? (`nulls`)

The channels are paired with data they cannot be related to: the same day shifted by more than 50 minutes, or the target of another day. Whatever coherence remains is an artefact.

It is never zero, because finite averaging gives about (number of channels) / (number of averages):

| | 6 channels | 4 channels (MICH) | One channel |
|---|---|---|---|
| Other day | 0.24 | 0.16 | — |
| Time-shifted (less data left, so higher) | 0.39 | 0.25 | 0.05 |

These values mean all is well. An other-day null well above its value would mean the estimate is picking up something common to all days, such as a spectral line.

## 3. Is the coupling steady? (`stationarity`)

A fixed filter assumes the coupling does not change. Each 10-minute block gets a single gain between the CPS combo and the target, and the question is how much it moves.

- **Gain per block:** below 5% scatter is steady, and 5–15% is typical. DARM scatters by 9–13%, but so does a perfectly stationary copy of it, so that is measurement noise rather than drift. A negative gain (SRCL, MICH) is only a sign convention.
- **Coherence per block:** expect 0.98 or more. It is not very informative, because a 10-minute block reads 0.86 (0.57 for MICH) even for noise.
- **Gain vs amplitude:** a slope looks like saturation but **is not evidence of it**. In IMC the slope is just as strong in a purely linear copy of the data.

**PRCL:** ignore its gain panels. Its combo is about 3.5 s out of step with its target (correlation near ±0.17 at zero lag, 0.8–0.9 at +3.5 s), so a gain at zero lag means little. The FIR does not use the combo and is not affected.

## 4. Straight line or curve? (`rank_vs_linear`)

**Pearson** measures how well a straight line fits. **Spearman** measures how well *any* steadily rising curve fits. Saturation, where large motions respond less than they should, raises Spearman relative to Pearson.

The ratio is **not** 1 for a linear relation. Expect:

| Pearson at the peak | 0.60 | 0.75 | 0.90 | 0.95 |
|---|---|---|---|---|
| Spearman/Pearson if linear | 0.970 | 0.979 | 0.991 | 0.995 |

Above that by 0.01–0.02 means the target saturates at about 1.5–2 σ; by 0.04, at about 1 σ. All six cavities average within 0.004 of the linear value.

This test is coarse: at high suppression, a non-linearity too weak to show here can still limit the filter. And neither correlation sees a *symmetric* effect, such as y ~ x², which is why section 5 exists.

On the **residual**, ignore the ratio (it is noise when both numbers are small) and look at the size. The missed power is the correlation squared: 0.1 is 1% of the residual, 0.3 is 9%.

## 5. Is anything non-linear left? (bottom of `headroom`)

**Distance correlation (dCor)** detects any kind of dependence, including symmetric ones. It is applied to the CPS combo and the FIR residual. It also responds to linear dependence, and never reaches exactly zero, so it needs its two references:

- **Unrelated data** (`dcor_null`, about 0.05): what two signals with nothing in common give.
- **If only linear** (`dcor_if_linear`): what the residual's leftover *linear* coupling alone would give.

| What you see | What it means |
|---|---|
| dCor ≈ unrelated data | Nothing left: the FIR took everything this test can see |
| dCor ≈ if only linear, both well above unrelated data | Leftover linear coupling: improve the FIR, not the model type |
| dCor above if only linear | Dependence a linear filter cannot capture: try a non-linear model |
| dCor below if only linear | No sign of non-linearity; the linear estimate ran a little high |

What an excess would be worth, if a non-linear model captured all of it:

| dCor above "if only linear" | Share of residual power | Extra suppression |
|---|---|---|
| 0.02 | 1–3% | about 1% |
| 0.05 | 4–8% | 2–4% |
| 0.10 | 10–20% | 5–12% |
| 0.20 | 25–40% | 15–30% |

**What this test can miss.** It compares one signal (the combo, not every channel) at one time lag. A non-linearity that lives in a single channel the combo leaves out, in a product of two channels, or at a different lag can go unseen. "No excess" is evidence against a non-linearity, not proof.

## What the current results say (Sweep, trained on Noisy)

- **MICH and IMC** are at the linear limit (92–98%). **PRCL and SRCL** are close (91–92%).
- **DARM (84–85%) and FC (74–76%)** have the most room for a better linear filter. FC is also the only cavity whose gain moves clearly more than a stationary copy of it, so its coupling may drift.
- **No cavity shows a sign of non-linearity.** The largest average excess is 0.008 (FC, Quiet), and none of the 180 folders exceeds 0.05.

## Where the ballparks come from

- **dCor:** non-linear terms of the combo (x², x³, |x|) of known strength were added to real residuals from all six cavities, at the lag the test looks at. That is the best case, so treat the table as optimistic. The scatter of a single folder (0.023) is the spread over all 180 folders.
- **Saturation:** a linear copy of one DARM and one IMC folder was clipped at known levels.
- **Gain scatter and slope:** real data compared with copies that have the same spectra but are stationary and linear by construction (random phases).
- **Nulls:** averaging theory, which the measured values match.
- **FIR / limit bands:** judgement, from the spread between the cavities.
