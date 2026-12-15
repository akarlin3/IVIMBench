# Quantitative IVIM Ecosystem

`IVIMBench` serves as the unified evaluation hub for an open quantitative diffusion MRI stack spanning boundary-railing diagnostics, finite-sample conformal uncertainty calibration, clean-room benchmarking, and an interactive client-side Monte Carlo sandbox.

| Component | Role | License | Links & Citations |
| :--- | :--- | :--- | :--- |
| **`sextant-ivim`** (`sextant-core`) | **Stage 1: Diagnose** — 1D/2D $(b, \text{TE})$ NLLS fitting, Fisher–CRLB & assumption-free $D^*$ boundary-railing diagnostic | `AGPL-3.0-or-later` | [`akarlin3/sextantIVIM`](https://github.com/akarlin3/sextantIVIM) · *NMR in Biomedicine* ([`doi:10.1002/nbm.70467`](https://doi.org/10.1002/nbm.70467)) |
| **`conformal-ivim`** | **Stage 2: Calibrate** — Split, CQR & railed/interior Mondrian conformal intervals + label-free deployment shift monitoring | `MIT` | [`akarlin3/conformalIVIM`](https://github.com/akarlin3/conformalIVIM) · *Magnetic Resonance in Medicine* · Zenodo [`10.5281/zenodo.20694662`](https://doi.org/10.5281/zenodo.20694662) |
| **`ivimbench`** | **Stage 3: Benchmark** — Canonical DRO phantoms, OSIPI TF2.4 / clinical schedules, calibration & repeatability harnesses, acquisition CRLB & decision VoI | `MIT` | [`akarlin3/IVIMBench`](https://github.com/akarlin3/IVIMBench) · [Installation & Quickstart](index.md) |
| **[`demo.averynik.org`](https://demo.averynik.org)** | **Interactive Sandbox** — Browser-native Monte Carlo explorer for $D^*$ boundary-railing, $3 \times 3$ CRLB walls, 2D $(b, \text{TE})$ rescue & split-conformal coverage | Web App | [Launch `demo.averynik.org` ↗](https://demo.averynik.org) |

## License-Safe Integration

Core `ivimbench` is MIT-licensed with strictly `numpy`, `scipy`, and `pandas` dependencies:

```bash
pip install "ivimbench[ecosystem]"
```

Installing `ivimbench[ecosystem]` pulls MIT-licensed `conformal-ivim` (`>=1.3.0`) for Split, CQR, and Mondrian conformal calibration (`ConformalIVIMEstimator`), while `sextant-core` (`AGPL-3.0-or-later`) is never statically declared in `pyproject.toml` and is discovered strictly at runtime via `importlib.util.find_spec` with deterministic pure-NumPy fallbacks (`ivimbench.bridges`).
