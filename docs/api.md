# API Reference

Core public entry points across `sextant_ivim`, `conformal_ivim`, and `ivimbench`.

---

## `sextant_ivim` (`sextant-ivim` v1.2.0)

1D single-echo and 2D `(b, TE)` IVIM forward modeling, bounded NLLS fitting, analytical Fisher Information Matrices / CRLBs, boundary-railing diagnostics, and NIfTI-1 volumetric I/O.

### Fitting & Diagnostics

| Symbol | Role | Primary Return Type / Keys |
| :--- | :--- | :--- |
| `fit_ivim(bvals, signal, *, method='segmented', b_thresh=200.0, bounds_D=(1e-4, 5e-3), bounds_D_star=(3e-3, 0.15), bounds_f=(0.0, 0.7), rail_tol=0.01)` | Segmented two-step or simultaneous bounded NLLS fit across 1D spectra or 2D/3D/4D arrays (`b_values` / `signals` keyword aliases also accepted) | `IVIMFitResult` (`.D`, `.D_star`, `.f`, `.S0`, `.railed_mask`, `.lower_mask`, `.upper_mask`, `.frac_railed`) |
| `fit_t2_ivim(signals, bvalues, te_values, *, b_values=None, bounds=None, b_thresh=200.0, rail_tol=0.01)` | Joint 2D `(b, TE)` relaxation-compensated NLLS estimating `(D, D*, f, T2_p, T2_t, S0)` | `T2IVIMFitResult` (`.D`, `.D_star`, `.f`, `.T2_p`, `.T2_t`, `.S0`, `.railed_mask`) |
| `classify_railing(D_star, bounds_D_star=(3e-3, 0.15), rel_tol=0.01, bounds=None)` | Ground-truth-free detection of estimates within `rel_tol` of box constraints | `dict` (`railed_mask`, `lower_mask`, `upper_mask`) |
| `bootstrap_railing_ci(railed_mask, n_boot=5000, seed=20260613, level=0.95)` | Nonparametric percentile bootstrap confidence interval for railing percentage | `tuple[float, float, float]` `(pct, ci_low, ci_high)` in `[0, 100]` |
| `compute_crlb(bvals, D, D_star, f, snr=50.0, S0=1.0, reg=1e-12)` | Exact analytical 3x3 Fisher Information Matrix and Cramér–Rao lower bounds | `dict` (`std`, `cov`, `fim`, `cv_D_star`) |
| `compute_t2_ivim_crlb(bvalues, te_values, D=0.001, D_star=0.025, f=0.15, T2_p=42.0, T2_t=95.0, snr=None)` | Exact analytical 5x5 (or 6x6 with `include_s0=True`) Fisher matrix and CRLBs | `dict` (`fim`, `cov`, `crlb_std`, `std`, `condition_number`, `cv`, `cv_D_star`) |
| `compare_1d_vs_2d_railing(bvalues=None, te_values=None, *, snr=65.0, n_trials=128, match_scan_time=True, seed=20260613)` | Equal-scan-time Monte Carlo comparison between single-echo 1D and multi-echo 2D IVIM | `RailingComparisonResult` (`.railing_rate_1d`, `.railing_rate_2d`, `.f_bias_1d`, `.f_bias_2d`, `.d_star_rmse_1d`, `.d_star_rmse_2d`) |
| `fit_volume_files(dwi_path, bval_path, out_dir, mask_path=None, te_path=None, n_jobs=1, *, mode='auto', method='segmented')` | Multi-core volumetric fitting from NIfTI-1 + FSL `.bval` (and optional `.te`) files | `dict` of saved output NIfTI map paths and railing statistics |
| `run_audit(seed=42, ...)` | Deterministic Suite I Stage 1 audit contract | `AuditReport` (`.status`, `.verdict`, `.metrics`, `.attestation.report_sha256`) |

---

## `conformal_ivim` (`conformal-ivim` v1.3.0)

Distribution-free conformal prediction intervals, online adaptive tracking, label-free batch shift monitoring, voxel OOD screening, and scan-rescan repeatability verification.

### Classes & Core Functions

| Symbol | Key Methods & Signature | Return Values |
| :--- | :--- | :--- |
| `ConformalIVIM(estimator=None, alpha=0.10, method='auto', b=DEFAULT_B_VALUES, clip_bounds=None, random_state=0)` | `.fit(X_train, Y_train)`, `.calibrate(X_cal, Y_cal, strata=None)`, `.fit_calibrate(...)`, `.predict(X_test)`, `.predict_interval(X_test, alpha=None, weights_cal=None, weights_test=None, strata=None)`, `.evaluate(X_test, Y_test)` | `predict` returns `(N, 3)` array `[D, D*, f]`; `predict_interval` returns `(lower, upper)` `(N, 3)` arrays |
| `AdaptiveConformalIVIM(base_conformal=None, *, alpha=0.10, method='aci', gamma=0.05, b=DEFAULT_B_VALUES, random_state=0)` | `.fit(X_train, Y_train)`, `.calibrate(X_cal, Y_cal, *, fit_monitor=True)`, `.predict_interval(X_test)`, `.update(X_t, Y_t)`, `.update_from_shift_score(X_t)` | `update` returns `dict` with `err_t`, `coverage_t`, `alpha_t`, `quantiles_t`, `mean_width_t` |
| `DeploymentValidityMonitor(fpr=0.05, n_null=400, seed=0)` | `.fit(cal_feat, cal_resid=None, *, b=...)`, `.fit_signals(X_cal, *, b=...)`, `.evaluate(test_feat, ...)`, `.evaluate_signals(X_test)` | `dict` with `fires`, `maha` (`hotelling_t2`, `hotelling_p`), `resid` (`std_z_score`), `auc` |
| `VoxelOODDetector(alpha_ood=0.05, *, b=DEFAULT_B_VALUES, n_neighbors=10, ood_action='widen_to_bounds', repeat_scan_threshold=0.20, seed=0)` | `.fit(cal_signals, cal_resid=None, *, b=...)`, `.detect(X_test, conformal_model=None)`, `.evaluate(signals, *, lower=..., upper=...)` | `dict` with `ood_scores`, `p_values`, `ood_mask`, `ood_fraction`, `repeat_scan`, `adjusted_intervals` |
| `evaluate_scan_rescan_scale(intervals_scan1, params_scan1, params_scan2, seed=42, *, alpha=0.10, n_boot=500)` | Tests interval scale against paired repeated-acquisition test–retest dispersion (also accepts `(params_scan1, params_scan2, intervals_scan1)` argument order) | `RepeatabilityScaleReport` (`.repeatability_coverage`, `.sigma_repeat_over_width`, `.standardized_residual_rms`, `.spearman_r`) |
| `fit_predict_volume(dwi, bvals=None, mask=None, *, method='cqr', alpha=0.10, snr=30.0, n_train=300, n_cal=250, seed=42)` | End-to-end 3D/4D array or NIfTI volumetric point predictions and conformal intervals | `dict` with spatial parameter/interval maps and optional monitor output |
| `generate_cohort(n_train, n_cal, n_test, snr_grid=(10, 20, 30, 50, 100), b=DEFAULT_B_VALUES, seed=20260613, *, family='biexp', organ=None)` | Deterministic train/calibration/test IVIM signal cohort generator | `Cohort` (`.b`, `.signals`, `.params`, `.snr`) |
| `simulate_ivim_signal(b, D, Dstar, f, *, S0=1.0, te=None, snr=30.0, noise='rician', family='biexp', seed=...)` | Vectorized 1D/2D forward model with Gaussian, Rician, or non-central chi noise | `(N, M)` signal array |

---

## `ivimbench` (`ivimbench` v1.6.0)

Synthetic cohorts, 2D/3D Digital Reference Objects, standardized estimator evaluation, acquisition schedule optimization, model-misspecification and repeatability evaluation suites, and clinical decision Value-of-Information metrics.

### Reference Phantoms, Evaluation & Decision Utilities

| Symbol | Key Arguments | Return Value |
| :--- | :--- | :--- |
| `generate_cohort(protocol='osipi', organ='liver', n_voxels=10000, snr=30.0, seed=42, *, noise_type='rician', family='biexp')` | Organ priors (`liver`, `pancreas`, `kidney`, `brain`, `prostate`, `breast`) and OSIPI/clinical protocols | `SyntheticCohort` (`.signals`, `.bvalues`, `.D`, `.D_star`, `.f`, `.params`, `.to_scorer_inputs()`) |
| `generate_dro(shape=(64, 64), organ='liver', protocol='osipi', snr=30.0, *, lesions='default', b1_inhomogeneity=0.0, seed=42)` | Multi-slice spatial 2D/3D DRO with tissue regions and focal lesions | `DigitalReferenceObject` (`.signals`, `.foreground_mask`, `.to_voxels(...)`) |
| `list_protocols()` | Returns built-in clinical and OSIPI $b$-value schedules | `Mapping[str, AcquisitionProtocol]` |
| `BenchmarkSuite(protocol='osipi', snr=30.0, *, alpha=0.10, sd_convention='honest_crlb', n_boot=1000, seed=42)` | `.evaluate(y_true, *, point_pred=..., lower=..., upper=..., std_pred=..., method=...)` and `.compare(y_true, methods)` | `BenchmarkReport` (`.to_dataframe()`, `.parameters`, `.railing`, `.crlb_dstar_wall_ratio`) |
| `SchemeEvaluator(*, organ='liver', snr=30.0, alpha=0.10, n_voxels=300, equal_scan_time_minutes=None, seed=42)` | `.compare(schemes, *, reference=None, include_optimized=False, optimized_n_b=8)` | `SchemeComparisonReport` (`.summary_dataframe`, `.dataframe`) |
| `evaluate_decision_voi(y_true, lower, upper, *, point=None, taus=None, parameter='D', direction='less', cost_ratio=0.20, alpha=0.10, seed=42)` | Threshold decision-regret and net-benefit Value-of-Information curve over $\tau$ | `DecisionVoIReport` (net utility & regret across interval scales) |
| `compute_decision_calibration_gap(intervals=None, truth=None, cost_asymmetry=3.0, threshold_grid=None, *, alpha=0.10, bvalues='osipi', snr=30.0, seed=42)` | Solves utility-optimal $\tau^*$ vs statistical $\tau_{\text{stat}}$ and shift separation AUCs | `DecisionCalibrationGapReport` (`.tau_stat`, `.tau_star`, `.gap`, `.value_of_calibration`, `.value_of_trust_gate`) |
| `export_bids_derivatives(...)` / `generate_html_report(...)` | Zero-dependency BIDS-qMRI NIfTI + JSON derivatives writer and interactive HTML leaderboard | Exported file manifest / HTML file path |
| `run_audit(seed=42, ...)` | Deterministic Suite I Stage 3 audit contract | `AuditReport` (`.status`, `.verdict`, `.metrics`, `.attestation.report_sha256`) |
