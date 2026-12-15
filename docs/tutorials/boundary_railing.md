# Diagnosing $D^*$ Boundary-Railing

<!-- AUTHOR PROSE: Introduce pseudo-diffusion D* weak identifiability and box-constraint boundary-railing as a ground-truth-free diagnostic. -->

## 1. Generate an OSIPI TF2.4 Cohort and Measure $D^*$ Bound-Pinning

<!-- AUTHOR PROSE: Explain the 12-b OSIPI TF2.4 abdominal protocol, Rician magnitude noise at SNR=25, and physiological box bounds. -->

```python
from ivimbench import NLLSEstimator, generate_cohort
from ivimbench.metrics import DEFAULT_PARAM_BOUNDS, evaluate_parameter_railing

cohort = generate_cohort(
    protocol="osipi",
    organ="liver",
    n_voxels=200,
    snr=25.0,
    noise_type="rician",
    seed=42,
)

nlls = NLLSEstimator(protocol="osipi", bounds=DEFAULT_PARAM_BOUNDS)
fit = nlls.solve(cohort.signals)

railing = evaluate_parameter_railing(
    fit.params,
    bounds=DEFAULT_PARAM_BOUNDS,
    n_boot=1000,
    seed=42,
)
dstar_rail = railing["Dstar"]
print(
    f"D* railed: {dstar_rail['railed_pct']:.1f}% "
    f"(95% CI: [{dstar_rail['pct_ci_lo']:.1f}%, {dstar_rail['pct_ci_hi']:.1f}%]) | "
    f"lower={dstar_rail['lower_pct']:.1f}%, upper={dstar_rail['upper_pct']:.1f}%"
)
```

## 2. Compare Fisher–CRLB Efficiency and Dual-SD Conventions

<!-- AUTHOR PROSE: Contrast honest Fisher/CRLB standard errors against collapsed floored SDs on railed voxels and interpret the high-D* CRLB wall ratio. -->

```python
from ivimbench import PARAM_NAMES, crlb_normal_intervals
from ivimbench.metrics import crlb_dstar_wall_ratio, crlb_efficiency_ratio

wall_ratio = crlb_dstar_wall_ratio(cohort.bvalues, cohort.params, snr=25.0)
print(f"High-D* CRLB wall ratio: {wall_ratio:.3f}")

for convention in ("honest_crlb", "floored_railed"):
    lo, hi = crlb_normal_intervals(
        cohort.bvalues,
        fit.params,
        snr=25.0,
        alpha=0.10,
        sd_convention=convention,
    )
    eff = crlb_efficiency_ratio(
        lo,
        hi,
        bvalues=cohort.bvalues,
        y_true=cohort.params,
        snr=25.0,
        alpha=0.10,
    )
    summary = ", ".join(
        f"{p}: eff={eff.crlb_efficiency[i]:.3f} (width/CRLB={eff.sharpness_to_crlb_ratio[i]:.3f})"
        for i, p in enumerate(PARAM_NAMES)
    )
    print(f"[{convention}] {summary}")
```
