# Quantitative-MRI IVIM Uncertainty & Identifiability Suite

This documentation hub covers three standalone MIT-licensed Python packages for Quantitative Intravoxel Incoherent Motion (IVIM) diffusion MRI and 2D $(b, \mathrm{TE})$ diffusion–relaxometry analysis:

| Package | PyPI Distribution | Version | Role | Source Repository |
| :--- | :--- | :---: | :--- | :--- |
| **`sextant_ivim`** | [`sextant-ivim`](https://pypi.org/project/sextant-ivim/) | `1.2.0` | Segmented and simultaneous bounded NLLS fitting, 2D `(b, TE)` IVIM, analytical Fisher CRLBs, and assumption-free $D^*$ boundary-railing diagnostics | [`akarlin3/sextantIVIM`](https://github.com/akarlin3/sextantIVIM) |
| **`conformal_ivim`** | [`conformal-ivim`](https://pypi.org/project/conformal-ivim/) | `1.3.0` | Finite-sample Split, CQR, Mondrian, and online adaptive conformal intervals, plus label-free deployment shift and voxel OOD monitors | [`akarlin3/conformalIVIM`](https://github.com/akarlin3/conformalIVIM) |
| **`ivimbench`** | [`ivimbench`](https://pypi.org/project/ivimbench/) | `1.6.0` | Synthetic and volumetric Digital Reference Objects (DROs), standardized multi-organ/protocol evaluation, acquisition design, and decision VoI | [`akarlin3/IVIMBench`](https://github.com/akarlin3/IVIMBench) |

Interactive browser sandbox (zero installation):

- **Main Sandbox:** [https://demo.averynik.org](https://demo.averynik.org)
- **IVIM Module:** [https://demo.averynik.org/?mod=ivim](https://demo.averynik.org/?mod=ivim)
- **Scenario Presets:** [Healthy Liver](https://demo.averynik.org/?mod=ivim&scenario=healthy_liver) · [High-$D^*$ Wall (Sparse $b$)](https://demo.averynik.org/?mod=ivim&scenario=high_dstar_wall) · [2D Multi-Echo Rescue](https://demo.averynik.org/?mod=ivim&scenario=multi_echo_rescue)

---

## Installation

Install all three packages together (Python 3.10–3.12, NumPy/SciPy/scikit-learn/Pandas core):

```bash
pip install sextant-ivim conformal-ivim ivimbench
```

Each distribution is also installable independently:

```bash
pip install sextant-ivim     # Stage 1: bounded NLLS, 2D (b, TE) fitting & D* railing diagnostics
pip install conformal-ivim   # Stage 2: Split/CQR/Mondrian/ACI conformal UQ & shift monitoring
pip install ivimbench        # Stage 3: OSIPI/DRO phantoms, BenchmarkSuite & acquisition design
```

---

## End-to-End 3-Package Quickstart

The example below generates an OSIPI TF2.4 cohort (`ivimbench`), detects optimizer boundary railing (`sextant_ivim`), wraps predictions in conformal quantile intervals (`conformal_ivim`), and evaluates marginal and high-$D^*$ tercile coverage (`ivimbench`):

```python
import numpy as np
from conformal_ivim import ConformalIVIM
from ivimbench import BenchmarkSuite, generate_cohort
from sextant_ivim import classify_railing, fit_ivim

# 1. Generate deterministic synthetic training, calibration, and test cohorts (OSIPI 11-b)
co_train = generate_cohort(protocol="osipi", organ="liver", n_voxels=300, snr=40.0, seed=1)
co_cal = generate_cohort(protocol="osipi", organ="liver", n_voxels=250, snr=40.0, seed=2)
co_test = generate_cohort(protocol="osipi", organ="liver", n_voxels=250, snr=40.0, seed=3)

# 2. Fit bounded NLLS and screen for D* boundary railing (zero ground truth required)
fit_test = fit_ivim(
    co_test.bvalues, co_test.signals, method="nlls", bounds_D_star=(0.003, 0.15)
)
rail = classify_railing(fit_test.D_star, bounds=(0.003, 0.15), rel_tol=0.01)
print(f"NLLS D* railed fraction: {100.0 * float(np.mean(rail['railed_mask'])):.1f}%")

# 3. Calibrate distribution-free 90% prediction intervals via Conformalized Quantile Regression
cp = ConformalIVIM(method="cqr", alpha=0.10, b=co_train.bvalues, random_state=42)
cp.fit_calibrate(co_train.signals, co_train.params, co_cal.signals, co_cal.params)
lo, hi = cp.predict_interval(co_test.signals)
pt = cp.predict(co_test.signals)

# 4. Score marginal and D*-tercile conditional coverage on the OSIPI cohort
suite = BenchmarkSuite(protocol="osipi", snr=40.0, alpha=0.10, n_boot=100, seed=42)
report = suite.evaluate(co_test, point_pred=pt, lower=lo, upper=hi, method="CQR")
print(report.to_dataframe()[["parameter", "marginal_coverage", "tercile_cov_high", "abs_width"]])
```

---

## Tutorials

1. **[Tutorial 1: Diagnosing $D^*$ Boundary-Railing](tutorials/boundary-railing.md)** — Quantifying NLLS optimizer collisions at parameter bounds on OSIPI and sparse protocols, bootstrap CIs, and Fisher CRLB curvature checks.
2. **[Tutorial 2: Conformal Intervals & 2D Multi-Echo Rescue](tutorials/conformal-intervals.md)** — Wrapping IVIM estimators in `ConformalIVIM`, measuring high-$D^*$ conditional coverage collapse in 1D single-echo acquisitions, and restoring identifiability with 2D `(b, TE)` sampling.
3. **[Tutorial 3: Label-Free Deployment Shift Monitoring](tutorials/shift-monitoring.md)** — Running `DeploymentValidityMonitor`, importance-weighted conformal intervals, per-voxel `VoxelOODDetector` checks, and `AdaptiveConformalIVIM` under SNR drift and forward-model misspecification.

---

## Reference Publication

If you use these tools in published work, please cite:

- Karlin, A. (2026). *Boundary-railing of conventional NLLS fits as an assumption-free pseudo-diffusion identifiability diagnostic in IVIM MRI.* **NMR in Biomedicine**, `doi:10.1002/nbm.70467` ([ORCID: 0000-0003-3848-6782](https://orcid.org/0000-0003-3848-6782)).
- Karlin, A. (2026). *Distribution-Free Conformal Uncertainty Calibration for IVIM Parameter Maps: Characterizing High-$D^*$ Conditional Coverage Limits in Single- and Multi-Echo Acquisitions.* **Magnetic Resonance in Medicine**.
