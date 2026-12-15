# Benchmarking Estimators on OSIPI TF2.4

<!-- AUTHOR PROSE: Outline why marginal coverage alone masks high-D* conditional under-coverage and how BenchmarkSuite stratifies calibration and sharpness. -->

## 1. Score an Estimator on Marginal vs. $D^*$-Tercile Coverage and Sharpness

<!-- AUTHOR PROSE: Walk through BenchmarkReport columns (marginal_coverage, tercile_cov_low/mid/high, norm_width, crlb_efficiency, railing_pct). -->

```python
from ivimbench import BenchmarkSuite, CRLBNormalEstimator, generate_cohort

cohort = generate_cohort(
    protocol="osipi",
    organ="liver",
    n_voxels=300,
    snr=30.0,
    noise_type="rician",
    seed=42,
)

suite = BenchmarkSuite(protocol="osipi", snr=30.0, alpha=0.10, n_boot=500, seed=42)
est = CRLBNormalEstimator(protocol="osipi", sd_convention="honest_crlb")
report = suite.evaluate(cohort, estimator=est, method="CRLB-Honest")

print(report.format_table())
dstar = report["Dstar"]
print(
    f"D* coverage — marginal: {dstar['marginal_coverage']:.3f}, "
    f"terciles (low/mid/high): "
    f"{dstar['tercile_cov_low']:.3f} / {dstar['tercile_cov_mid']:.3f} / {dstar['tercile_cov_high']:.3f}"
)
```

## 2. Side-by-Side Comparison and Split-Conformal Recalibration

<!-- AUTHOR PROSE: Compare uncalibrated floored/honest intervals against distribution-free split-conformal recalibration on held-out calibration data. -->

```python
from ivimbench import calibrate_conformal_intervals

cal_cohort = generate_cohort(
    protocol="osipi",
    organ="liver",
    n_voxels=300,
    snr=30.0,
    noise_type="rician",
    seed=101,
)

est_floored = CRLBNormalEstimator(protocol="osipi", sd_convention="floored_railed")
cal_lo, cal_hi = est_floored.predict_intervals(cal_cohort.signals, alpha=0.10)
test_pt = est_floored.predict(cohort.signals)
test_lo, test_hi = est_floored.predict_intervals(cohort.signals, alpha=0.10)

conf_lo, conf_hi, _ = calibrate_conformal_intervals(
    "cqr",
    cal_true=cal_cohort.params,
    cal_lo=cal_lo,
    cal_hi=cal_hi,
    test_lo=test_lo,
    test_hi=test_hi,
    alpha=0.10,
)

comparison = suite.compare(
    cohort,
    methods={
        "CRLB-Floored": {"point_pred": test_pt, "intervals": (test_lo, test_hi)},
        "CRLB-Honest": {"estimator": est},
        "Split-Conformal": {"point_pred": test_pt, "intervals": (conf_lo, conf_hi)},
    },
)
cols = [
    "method",
    "parameter",
    "marginal_coverage",
    "tercile_cov_low",
    "tercile_cov_high",
    "norm_width",
    "crlb_efficiency",
    "railing_pct",
]
print(comparison[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
```
