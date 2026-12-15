# IVIMBench

**Quantitative-MRI uncertainty calibration, $D^*$ identifiability, acquisition-design, scan–rescan repeatability, and clinical decision-utility benchmark suite for IVIM diffusion MRI.**

$$S(b) = S_0 \left[ f \exp(-b D^*) + (1 - f) \exp(-b D) \right]$$

All cohorts, digital reference objects (DROs), and adaptive closed-loop simulations are 100% synthetic, deterministically seeded with `numpy.random.PCG64`, and PHI-free, built on a lightweight `numpy` / `scipy` / `pandas` core.

!!! tip "Interactive Browser Sandbox"
    Explore $D^*$ boundary-railing, $3 \times 3$ Fisher–CRLB identifiability walls, 2D $(b, \text{TE})$ multi-echo rescue, and split-conformal coverage live in your browser at **[demo.averynik.org](https://demo.averynik.org)**.

## Installation

```bash
pip install ivimbench
```

Optional extras:

```bash
pip install "ivimbench[ecosystem]"   # MIT conformal-ivim conformal calibration bridge
pip install "ivimbench[io]"          # 3D/4D NIfTI & DICOM volume I/O (nibabel, pydicom)
pip install "ivimbench[vis]"         # Publication figure suite (matplotlib, seaborn)
pip install "ivimbench[docs]"        # MkDocs Material documentation toolchain
```

## Quickstart

```python
from ivimbench import BenchmarkSuite, CRLBNormalEstimator, generate_cohort

cohort = generate_cohort(
    protocol="osipi",
    organ="liver",
    n_voxels=200,
    snr=30.0,
    noise_type="rician",
    seed=42,
)

suite = BenchmarkSuite(protocol="osipi", snr=30.0, alpha=0.10, n_boot=500, seed=42)
est = CRLBNormalEstimator(protocol="osipi", sd_convention="honest_crlb")
report = suite.evaluate(cohort, estimator=est, method="CRLB-Honest")

print(report.format_table())
```

## Where Next

- [Diagnosing $D^*$ Boundary-Railing](tutorials/boundary_railing.md) — Measure box-bound pinning and CRLB efficiency on OSIPI TF2.4 cohorts.
- [Benchmarking Estimators on OSIPI TF2.4](tutorials/osipi_benchmark.md) — Compare marginal vs. $D^*$-tercile coverage and split-conformal recalibration.
- [Ecosystem](ecosystem.md) — Unified map across `sextant-ivim`, `conformal-ivim`, `ivimbench`, and `demo.averynik.org`.
- [API Reference](api.md) — Module documentation generated directly from `src/ivimbench/`.
