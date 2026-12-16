# Tutorial 2: Conformal Intervals & 2D Multi-Echo Rescue

> **Interactive Browser Demo:** Launch the conformal UQ explorer at [https://demo.averynik.org/?mod=ivim](https://demo.averynik.org/?mod=ivim) or inspect the [2D Multi-Echo Rescue preset](https://demo.averynik.org/?mod=ivim&scenario=multi_echo_rescue).

## 1. Wrapping IVIM Estimators in `ConformalIVIM`

Finite-sample split conformal prediction and Conformalized Quantile Regression (CQR) construct distribution-free prediction intervals $[L_k(X), U_k(X)]$ for $k \in \{D, D^*, f\}$ without parametric noise assumptions. Under exchangeability between calibration and test voxels, marginal coverage is guaranteed at level $\ge 1 - \alpha$:

$$
\mathbb{P}\!\left( \theta_k \in [L_k(X_{\text{test}}), \, U_k(X_{\text{test}})] \right) \ge 1 - \alpha
$$

When wrapping a single-echo 1D IVIM estimator, CQR adapts interval widths voxel-by-voxel relative to global split conformal. Conditioning strata on predicted $\hat{D}^*$ regimes (Mondrian conformal calibration) further separates narrow low-$D^*$ intervals from wider high-$D^*$ intervals:

```python
import numpy as np
from conformal_ivim import (
    CLINICAL_B,
    ConformalIVIM,
    NLLSEstimator,
    coverage_by_stratum,
    empirical_coverage,
    evaluate_scan_rescan_scale,
    generate_cohort,
    regime_terciles,
    simulate_ivim_signal,
)

cohort = generate_cohort(
    n_train=300,
    n_cal=200,
    n_test=200,
    snr_grid=(20, 35),
    b=CLINICAL_B,
    seed=42,
)
X_tr, Y_tr = cohort.signals["train"], cohort.params["train"]
X_cal, Y_cal = cohort.signals["cal"], cohort.params["cal"]
X_te, Y_te = cohort.signals["test"], cohort.params["test"]

# 1. Split-conformal wrapping bounded 1D NLLS
split_cp = ConformalIVIM(
    estimator=NLLSEstimator(b=CLINICAL_B),
    method="split",
    alpha=0.10,
).fit_calibrate(X_tr, Y_tr, X_cal, Y_cal)
lo_sp, hi_sp = split_cp.predict_interval(X_te)

# 2. Conformalized Quantile Regression (CQR)
cqr_cp = ConformalIVIM(
    method="cqr",
    alpha=0.10,
    b=CLINICAL_B,
    random_state=0,
).fit_calibrate(X_tr, Y_tr, X_cal, Y_cal)
lo_cqr, hi_cqr = cqr_cp.predict_interval(X_te)

# 3. Observable Mondrian CQR stratified by calibration-derived predicted-D* terciles
pt_cal = cqr_cp.predict(X_cal)
pt_te = cqr_cp.predict(X_te)
edges = np.quantile(pt_cal[:, 1], [1.0 / 3.0, 2.0 / 3.0])
s_cal = np.digitize(pt_cal[:, 1], edges)
s_te = np.digitize(pt_te[:, 1], edges)

mon_cp = ConformalIVIM(method="cqr", alpha=0.10, b=CLINICAL_B, random_state=0)
mon_cp.fit(X_tr, Y_tr)
mon_cp.calibrate(X_cal, Y_cal, strata=s_cal)
lo_mon, hi_mon = mon_cp.predict_interval(X_te, strata=s_te)

true_regimes, _ = regime_terciles(Y_te[:, 1], n=3)
for label, lo, hi in (
    ("Split-NLLS", lo_sp, hi_sp),
    ("CQR", lo_cqr, hi_cqr),
    ("Mondrian-CQR", lo_mon, hi_mon),
):
    marg = empirical_coverage(lo[:, 1], hi[:, 1], Y_te[:, 1])
    by_t = coverage_by_stratum(lo[:, 1], hi[:, 1], Y_te[:, 1], true_regimes)
    med_w = float(np.median(hi[:, 1] - lo[:, 1]))
    print(f"{label:<14s} | D* marginal={marg:.3f} | high-D* tercile={by_t[2]['coverage']:.3f} | width={med_w:.4f}")

# 4. Scan-rescan interval scaling check on paired repeated noise acquisitions
X_rescan = simulate_ivim_signal(
    CLINICAL_B, D=Y_te[:, 0], Dstar=Y_te[:, 1], f=Y_te[:, 2], snr=cohort.snr["test"], seed=99
)
rep_scale = evaluate_scan_rescan_scale(
    split_cp.predict(X_te), split_cp.predict(X_rescan), (lo_sp, hi_sp), alpha=0.10, seed=42
)
print(
    f"Scan-rescan repeatability coverage={rep_scale.repeatability_coverage:.3f}, "
    f"sigma_repeat/width={rep_scale.sigma_repeat_over_width:.3f}"
)
```

---

## 2. Contrasting Single-Echo High-$D^*$ Collapse vs. 2D $(b, \mathrm{TE})$ Rescue

On a fixed single echo time $\mathrm{TE}$, differential transverse relaxation between microvascular blood ($T_{2,p} \approx 150\text{ ms}$) and parenchyma ($T_{2,t} \approx 45\text{–}50\text{ ms}$) biases $f$ upward and flattens $D^*$ curvature in the high-$D^*$ regime:

$$
S(b, \mathrm{TE}) = S_0 \left[ f \exp(-b D^*) \exp\!\left(-\frac{\mathrm{TE}}{T_{2,p}}\right) + (1 - f) \exp(-b D) \exp\!\left(-\frac{\mathrm{TE}}{T_{2,t}}\right) \right]
$$

Joint 2D $(b, \mathrm{TE})$ sampling separates $(T_{2,p}, T_{2,t})$ from $(D, D^*, f)$, reducing the Cramér–Rao lower bound and suppressing $D^*$ boundary-railing under matched acquisition budgets:

```python
import numpy as np
from conformal_ivim import (
    CLINICAL_B,
    ConformalIVIM,
    NLLSEstimator,
    compute_crlb as conformal_crlb,
    coverage_by_stratum,
    empirical_coverage,
    regime_terciles,
    simulate_ivim_signal,
)
from sextant_ivim import compare_1d_vs_2d_railing, fit_t2_ivim, t2_ivim_forward_model

# 1. Analytical CRLB reduction from 1D single-echo to 2D (b, TE)
b_flat = np.tile(CLINICAL_B, 3)
te_flat = np.repeat(np.array([50.0, 80.0, 110.0]), len(CLINICAL_B))

c_1d = conformal_crlb(CLINICAL_B, D=1.1e-3, Dstar=85.0e-3, f=0.16, snr=24.0)
c_2d = conformal_crlb(b_flat, te=te_flat, D=1.1e-3, Dstar=85.0e-3, f=0.16, snr=24.0)
print(f"High-D* CRLB(D*): 1D={c_1d['Dstar']:.4f} vs 2D (b, TE)={c_2d['Dstar']:.4f}")

# 2. Equal-scan-time 1D vs 2D boundary-railing comparison via sextant_ivim
cmp_res = compare_1d_vs_2d_railing(
    bvalues=np.array([0.0, 15.0, 30.0, 60.0, 120.0, 250.0, 500.0, 800.0]),
    te_values=np.array([22.0, 42.0, 70.0, 110.0]),
    D=1.0e-3,
    D_star=25.0e-3,
    f=0.16,
    snr=65.0,
    n_trials=48,
    seed=42,
)
print(
    f"Railing rate: 1D={cmp_res.railing_rate_1d:.1%} -> 2D={cmp_res.railing_rate_2d:.1%} "
    f"| f bias: 1D={cmp_res.f_bias_1d:+.4f} -> 2D={cmp_res.f_bias_2d:+.4f}"
)

# 3. Direct 2D NLLS parameter recovery + Conformal intervals on paired (b, TE) signals
b_grid = np.array([0.0, 20.0, 50.0, 120.0, 300.0, 800.0])
te_grid = np.array([50.0, 80.0, 110.0])
sig_noiseless = t2_ivim_forward_model(
    b_grid, te_grid, D=1.1e-3, D_star=35.0e-3, f=0.20, T2_p=150.0, T2_t=45.0, S0=1.0
)
fit_2d = fit_t2_ivim(sig_noiseless, b_values=b_grid, te_values=te_grid)
print(f"2D noiseless fit: D={fit_2d.D:.5f}, D*={fit_2d.D_star:.4f}, f={fit_2d.f:.3f}, T2_p={fit_2d.T2_p:.1f} ms")

rng = np.random.default_rng(42)

def sample_2d_batch(n: int):
    d = rng.uniform(0.6e-3, 2.5e-3, size=n)
    ds = rng.uniform(12.0e-3, 95.0e-3, size=n)
    fv = rng.uniform(0.08, 0.38, size=n)
    y = np.column_stack([d, ds, fv])
    x = simulate_ivim_signal(b_flat, D=d, Dstar=ds, f=fv, te=te_flat, snr=30.0, noise="rician", rng=rng)
    return x, y

X_cal_2d, Y_cal_2d = sample_2d_batch(200)
X_te_2d, Y_te_2d = sample_2d_batch(200)

cp_2d = ConformalIVIM(
    estimator=NLLSEstimator(b=b_flat, te=te_flat),
    method="split",
    alpha=0.10,
).calibrate(X_cal_2d, Y_cal_2d)
lo_2d, hi_2d = cp_2d.predict_interval(X_te_2d)
regimes_2d, _ = regime_terciles(Y_te_2d[:, 1], n=3)
cov_t = coverage_by_stratum(lo_2d[:, 1], hi_2d[:, 1], Y_te_2d[:, 1], regimes_2d)
print(
    f"2D Split-NLLS | D* marginal={empirical_coverage(lo_2d[:, 1], hi_2d[:, 1], Y_te_2d[:, 1]):.3f} | "
    f"high-D* tercile={cov_t[2]['coverage']:.3f} | median width={np.median(hi_2d[:, 1] - lo_2d[:, 1]):.4f}"
)
```

Continue to [Tutorial 3: Label-Free Deployment Shift Monitoring](shift-monitoring.md) to detect when clinical test acquisitions violate calibration exchangeability.
