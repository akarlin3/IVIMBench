# Tutorial 3: Label-Free Deployment Shift Monitoring

> **Interactive Browser Demo:** Experiment with SNR drift, protocol mismatch, and monitor alarms at [https://demo.averynik.org/?mod=ivim](https://demo.averynik.org/?mod=ivim).

## 1. Two-Sample Batch Monitoring Under SNR & Protocol Drift

Finite-sample conformal coverage assumes that deployed test scans are exchangeable with the calibration cohort. When deployment noise level drops, gradient sampling shifts, or multi-compartment signal departures appear, `DeploymentValidityMonitor` tests exchangeability using unlabeled test signals alone:

- **Observable Summary Space**: regularized Mahalanobis distance and Hotelling $T^2$ two-sample test over 9 acquisition-summary features (`S0`, low-$b$ curvature, high-$b$ log-slope, segmented residuals, and signal norms).
- **Residual Distribution Test**: standardized bi-exponential NLLS signal-fit residuals evaluated relative to calibration null percentiles at controlled false-positive rate `fpr`.

```python
import numpy as np
from conformal_ivim import (
    DEFAULT_B_VALUES,
    DeploymentValidityMonitor,
    simulate_ivim_signal,
)

rng = np.random.default_rng(7)
b = DEFAULT_B_VALUES

def sample_signals(n: int, snr: float = 30.0, family: str = "biexp") -> np.ndarray:
    D = rng.uniform(0.5e-3, 3.0e-3, size=n)
    Dstar = rng.uniform(10.0e-3, 100.0e-3, size=n)
    f = rng.uniform(0.05, 0.40, size=n)
    return simulate_ivim_signal(
        b, D=D, Dstar=Dstar, f=f, snr=snr, noise="rician", family=family, rng=rng
    )

X_cal = sample_signals(200, snr=30.0)
X_nom = sample_signals(150, snr=30.0)
X_snr_drift = sample_signals(150, snr=12.0)
X_triexp = sample_signals(150, snr=30.0, family="triexp")

monitor = DeploymentValidityMonitor(fpr=0.05, n_null=300, seed=0).fit_signals(X_cal, b=b)

for name, X_batch in (
    ("Nominal (ID)", X_nom),
    ("SNR Drift (12)", X_snr_drift),
    ("Tri-exp Misspec", X_triexp),
):
    rep = monitor.evaluate_signals(X_batch)
    print(
        f"{name:<18s} | fires={str(rep['fires']):<5s} | "
        f"Hotelling T2={rep['maha']['hotelling_t2']:7.2f} "
        f"(p={rep['maha']['hotelling_p']:.2e}) | "
        f"resid_z={rep['resid']['std_z_score']:+.2f}"
    )
```

---

## 2. Importance Reweighting, Voxel OOD Screening & Online Adaptation

When observable covariate shift occurs ($P_{\text{test}}(X) \ne P_{\text{cal}}(X)$), you can respond at three complementary levels:

1. **Importance-Weighted Conformal Prediction**: Reweight calibration scores by likelihood ratio $\hat{w}(X) = \mathrm{d}P_{\text{test}} / \mathrm{d}P_{\text{cal}}$ estimated via `estimate_importance_weights`.
2. **Per-Voxel OOD Detection (`VoxelOODDetector`)**: Assign each voxel a finite-sample conformal $p$-value from signal residuals, physical monotonicity violations, and local $k$-NN feature distance, raising a `repeat_scan` alarm when corrupted voxels exceed `repeat_scan_threshold`.
3. **Longitudinal Fraction Tracking (`AdaptiveConformalIVIM`)**: Update $\alpha_t$ across sequential sessions under label feedback (`update`) or unlabeled shift signals (`update_from_shift_score`).

```python
import numpy as np
from conformal_ivim import (
    DEFAULT_B_VALUES,
    AdaptiveConformalIVIM,
    ConformalIVIM,
    VoxelOODDetector,
    estimate_importance_weights,
    extract_observable_features,
    generate_cohort,
    simulate_ivim_signal,
)

b = DEFAULT_B_VALUES
cohort = generate_cohort(n_train=250, n_cal=200, n_test=150, snr_grid=(30,), b=b, seed=42)
X_tr, Y_tr = cohort.signals["train"], cohort.params["train"]
X_cal, Y_cal = cohort.signals["cal"], cohort.params["cal"]
X_nom, Y_nom = cohort.signals["test"], cohort.params["test"]

cp = ConformalIVIM(method="cqr", alpha=0.10, b=b, random_state=0).fit_calibrate(X_tr, Y_tr, X_cal, Y_cal)

# 1. Covariate-shift importance weighting
rng = np.random.default_rng(123)
X_cov_shift = simulate_ivim_signal(
    b,
    D=rng.uniform(0.7e-3, 1.5e-3, size=120),
    Dstar=rng.uniform(45.0e-3, 95.0e-3, size=120),
    f=rng.uniform(0.15, 0.35, size=120),
    snr=20.0,
    rng=rng,
)
_, feat_cal, _ = extract_observable_features(X_cal, b=b)
_, feat_shift, _ = extract_observable_features(X_cov_shift, b=b)
w_cal, w_test, _ = estimate_importance_weights(feat_cal, feat_shift, seed=0)
lo_w, hi_w = cp.predict_interval(X_cov_shift, weights_cal=w_cal, weights_test=w_test)
print("Weighted CQR shapes:", lo_w.shape, hi_w.shape)

# 2. Per-voxel conformal OOD screening
X_corrupted = np.vstack([
    X_nom[:100],
    simulate_ivim_signal(
        b,
        D=np.full(50, 2.6e-3),
        Dstar=np.full(50, 140.0e-3),
        f=np.full(50, 0.45),
        snr=5.0,
        seed=99,
    ),
])
ood = VoxelOODDetector(alpha_ood=0.05, b=b, seed=0).fit(X_cal)
det = ood.detect(X_corrupted, conformal_model=cp)
print(f"Flagged OOD fraction: {det['ood_fraction']:.3f} | Repeat scan alert: {det['repeat_scan']}")

# 3. Longitudinal adaptive tracking (Conformal PID)
aci = AdaptiveConformalIVIM(method="conformal_pid", alpha=0.10, gamma=0.08, b=b, random_state=0)
aci.fit(X_tr, Y_tr).calibrate(X_cal, Y_cal)
step_info = aci.update(X_nom[:50], Y_nom[:50])
print(f"Adaptive fraction coverage={step_info['coverage_t']} | next alpha_t={np.round(step_info['alpha_t'], 3)}")
```
