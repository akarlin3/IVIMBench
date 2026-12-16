# Tutorial 1: Diagnosing $D^*$ Boundary-Railing

> **Interactive Browser Demo:** Launch the live identifiability explorer at [https://demo.averynik.org/?mod=ivim](https://demo.averynik.org/?mod=ivim) or jump directly to the [High-$D^*$ Wall preset](https://demo.averynik.org/?mod=ivim&scenario=high_dstar_wall).

## Why Boundary-Railing Matters

In single-echo Intravoxel Incoherent Motion (IVIM) MRI, the bi-exponential decay is:

$$
S(b) = S_0 \left[ f \exp(-b D^*) + (1 - f) \exp(-b D) \right]
$$

When true perfusion fraction $f$ is modest, $D^*$ is rapid ($D^* \gtrsim 60 \times 10^{-3}\text{ mm}^2/\text{s}$), low-$b$ sampling is sparse, or SNR drops, $\partial S / \partial D^* \to 0$ across the acquired $b$-values. Bounded non-linear least-squares (NLLS) solvers follow this flat valley until hitting the upper or lower box bound ($D^*_{\min}$ or $D^*_{\max}$).

At an optimizer boundary hit:

1. Point estimates of $D^*$ are censored at the constraint wall.
2. Local finite-difference or asymptotic covariance matrices degenerate or underestimate uncertainty (making uncalibrated Wald/Gaussian intervals over-confident precisely where identifiability fails).
3. Boundary-railing is observable directly from fitted maps without ground-truth parameters.

`classify_railing` tests whether fitted $\hat{D}^*$ lies within relative tolerance $\varepsilon_{\text{rel}}$ of the box bounds:

$$
\min\!\left(|\hat{D}^* - D^*_{\min}|, \; |\hat{D}^* - D^*_{\max}|\right) \le \varepsilon_{\text{rel}} \left(D^*_{\max} - D^*_{\min}\right)
$$

---

## Step 1: Compare OSIPI TF2.4 vs. a Sparse Clinical Protocol

This runnable example generates an 11-$b$ OSIPI TF2.4 cohort at $\text{SNR}=40$ and a sparser 6-$b$ cohort at $\text{SNR}=20$ via `ivimbench.generate_cohort`, fits both with `sextant_ivim.fit_ivim`, and reports boundary-railing fractions with 95% bootstrap confidence intervals via `sextant_ivim.bootstrap_railing_ci`:

```python
import numpy as np
from ivimbench import generate_cohort
from sextant_ivim import bootstrap_railing_ci, classify_railing, fit_ivim

bounds_ds = (0.003, 0.15)
sparse_b = np.array([0.0, 20.0, 50.0, 150.0, 400.0, 800.0])

co_osipi = generate_cohort(protocol="osipi", organ="liver", n_voxels=200, snr=40.0, seed=42)
co_sparse = generate_cohort(protocol=sparse_b, organ="liver", n_voxels=200, snr=20.0, seed=42)

for label, cohort in (("OSIPI 11-b (SNR=40)", co_osipi), ("Sparse 6-b (SNR=20)", co_sparse)):
    fit = fit_ivim(
        cohort.bvalues,
        cohort.signals,
        method="nlls",
        bounds_D_star=bounds_ds,
    )
    diag = classify_railing(fit.D_star, bounds=bounds_ds, rel_tol=0.01)
    pct, ci_lo, ci_hi = bootstrap_railing_ci(diag["railed_mask"], n_boot=2000, seed=42)
    dstar_err = float(np.median(np.abs(fit.D_star - cohort.D_star)))
    print(
        f"{label:<22s} | railed={pct:5.1f}% (95% CI [{ci_lo:4.1f}%, {ci_hi:4.1f}%]) "
        f"| lower={100*np.mean(diag['lower_mask']):4.1f}% "
        f"| upper={100*np.mean(diag['upper_mask']):4.1f}% "
        f"| median |err D*|={dstar_err:.4f}"
    )
```

---

## Step 2: Inspect Analytical Fisher CRLB Curvature

Boundary-railing rises sharply where the Fisher Information Matrix Cramér–Rao lower bound (CRLB) on $D^*$ exceeds the physiological parameter span. You can verify the exact analytical CRLB relative uncertainty ($\mathrm{CV}(D^*) = \sigma_{\mathrm{CRLB}}(D^*) / D^*$) directly with `compute_crlb`:

```python
import numpy as np
from ivimbench import list_protocols
from sextant_ivim import compute_crlb

b_osipi = list_protocols()["osipi"].bvalues
b_sparse = np.array([0.0, 20.0, 50.0, 150.0, 400.0, 800.0])

cases = [
    ("Healthy Liver (OSIPI, SNR=40)", b_osipi, 1.1e-3, 35.0e-3, 0.22, 40.0),
    ("High-D* Wall (Sparse, SNR=24)", b_sparse, 1.1e-3, 85.0e-3, 0.16, 24.0),
]

for name, bvals, d_val, ds_val, f_val, snr_val in cases:
    res = compute_crlb(bvals, D=d_val, D_star=ds_val, f=f_val, snr=snr_val)
    cv_d = float(res["std"][0] / d_val)
    cv_ds = float(res["cv_D_star"])
    cv_f = float(res["std"][2] / f_val)
    print(f"{name:<32s} | CV(D)={cv_d:.3f} | CV(D*)={cv_ds:.3f} | CV(f)={cv_f:.3f}")
```

Notice how `CV(D*)` balloons in the sparse high-$D^*$ regime even when parenchymal diffusivity `D` remains identifiable. To calibrate reliable intervals in that regime or rescue $D^*$ identifiability experimentally, proceed to [Tutorial 2: Conformal Intervals & 2D Multi-Echo Rescue](conformal-intervals.md) or test parameters interactively on [demo.averynik.org/?mod=ivim](https://demo.averynik.org/?mod=ivim).
