# FIR Microseismic Noise Mitigation (LIGO)

This repo contains the code to learn and suppress microseismic motion from monitoring seismometers using a causal Finite Impulse Response (FIR) engine. It is built as a Python library (`ligo_microseism`) to facilitate stable fitting, leave-one-folder-out (LOFO) cross-validation, and coherence evaluation. This README will guide you through data preparation, training, and evaluation.

### Data preparation
Please use the provided `.txt` and `.npy` files. To regenerate the inputs from LIGO archives, refer to the exact GPS folder timestamps and optical coefficients documented in our reproducibility contract: [data/MANIFEST.md](data/MANIFEST.md).

### Training (FIR LOFO Fitting)
The FIR filter weights are solved using a chunked, Cholesky-based Ridge regression. The pipeline is orchestrated via thin CLI scripts that read defaults from `src/ligo_microseism/config.py` but allow dynamic command-line overrides. Start a blind evaluation or hyperparameter sweep by running:
```bash
python scripts/run_fir.py --cavity DARM --run-type Blind
python scripts/run_fir.py --cavity PRCL --run-type Sweep
```

### Evaluation
Evaluation results are recorded to the results folder with the run script, to visualize use:
```bash
python scripts/make_figures.py
```

### Linearity metrics
These test how close the FIR gets to the best any linear filter could do, and whether what it leaves behind still depends on the CPS channels (which a non-linear model could use). Add them to a run, or compute them from predictions that are already saved without refitting:
```bash
python scripts/run_fir.py --cavity DARM --run-type Sweep --linearity
python scripts/run_fir.py --cavity ALL --run-type Sweep --linearity-only
python scripts/make_figures.py --linearity-only
```
What every number tests, and which values to expect, is explained in [LINEARITY_GUIDE.md](LINEARITY_GUIDE.md). The figures carry a short version underneath, which `make_figures.py --no-captions` leaves off. Results are saved next to the FIR results as `results/<cavity>_<run type>_<training type>_linearity.json/.npz`.


## Future Work
The codebase is ready to run parallel trainings and sweeps via the CLI. We are currently migrating our self-test battery into tests/ to establish a strict pytest harness for causality (using the causality_gap horizon) and future-leakage prevention. We are also working on the graphs and tables to get them ready for publication.