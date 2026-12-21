"""Cross-package AveryCorp Suite I & Suite II audit runner, formatters, and lock/baseline manager.

Orchestrates the 7-package AveryCorp scientific software catalog across two suites:
- **Suite I: Clinical Quantitative-MRI Trust Spine** (3 stages):
  1. ``sextant-ivim`` (``sextant_ivim.audit``, MIT, optional runtime plugin)
  2. ``conformal-ivim`` (``conformal_ivim.audit``, MIT)
  3. ``ivimbench`` (``ivimbench.audit``, MIT)
- **Suite II: Scientific Identifiability & Null-Audit Suite** (4 pillars):
  4. ``weak-sindy`` (``weaksindy.audit``, MIT)
  5. ``chimera-anneal`` (``chimera_anneal.audit``, MIT)
  6. ``proteus-mine`` (``proteus_mine.audit``, MIT)
  7. ``limbo-audit`` (``limbo_audit.audit``, MIT)
"""

from __future__ import annotations

import hashlib
import html
import importlib
import importlib.metadata
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ._version import __version__
from .audit import SUITE_I_NAME, SUITE_II_NAME, SuiteLiteral, _to_builtin

__all__ = [
    "AVERYCORP_SUITE_REGISTRY",
    "DEFAULT_BASELINE_FILENAME",
    "DEFAULT_LOCK_FILENAME",
    "SuiteFilterLiteral",
    "SuitePackageSpec",
    "SuiteAuditReport",
    "get_suite_registry",
    "run_suite_audit",
    "format_suite_table",
    "format_suite_markdown",
    "format_suite_latex",
    "format_suite_html",
    "build_audit_baseline",
    "build_audit_lock",
    "refresh_suite_artifacts",
    "verify_against_baseline",
    "verify_against_lock",
    "WEB_FIXTURE_SCHEMA_VERSION",
    "AUDIT_CHAIN_STATE_TABLE",
    "build_audit_chain_states",
    "build_sample_bids_sidecars",
    "build_web_fixture",
    "write_web_fixture",
]

SuiteIdLiteral = Literal["1", "2"]
SuiteFilterLiteral = Literal["all", "1", "2"]
SuiteStatusLiteral = Literal["PASS", "WARN", "HALT", "SKIPPED"]

DEFAULT_BASELINE_FILENAME = "audit-baseline.json"
DEFAULT_LOCK_FILENAME = "audit-lock.json"

REQUIRED_AUDIT_REPORT_KEYS: tuple[str, ...] = (
    "package",
    "version",
    "suite",
    "stage_role",
    "status",
    "verdict",
    "metrics",
    "thresholds",
    "seed",
)


@dataclass(frozen=True)
class SuitePackageSpec(Mapping[str, str]):
    """Registry metadata for a single package in the AveryCorp scientific suites catalog."""

    name: str
    suite: SuiteLiteral
    suite_id: SuiteIdLiteral
    module: str
    cli: str
    repo: str
    license: str
    stage: str

    def to_dict(self) -> dict[str, str]:
        """Serialize registry metadata to a plain string dictionary."""
        return {
            "name": self.name,
            "suite": self.suite,
            "suite_id": self.suite_id,
            "module": self.module,
            "cli": self.cli,
            "repo": self.repo,
            "license": self.license,
            "stage": self.stage,
        }

    def __getitem__(self, key: str) -> str:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return 8


AVERYCORP_SUITE_REGISTRY: tuple[SuitePackageSpec, ...] = (
    # --- Suite I: Clinical Quantitative-MRI Trust Spine (3 packages) ---
    SuitePackageSpec(
        name="sextant-ivim",
        suite=SUITE_I_NAME,
        suite_id="1",
        module="sextant_ivim.audit",
        cli="sextant-ivim",
        repo="akarlin3/sextantIVIM",
        license="MIT",
        stage="Stage 1: Forward NLLS Fitting, Fisher CRLB & Assumption-Free D* Boundary-Railing Gate",
    ),
    SuitePackageSpec(
        name="conformal-ivim",
        suite=SUITE_I_NAME,
        suite_id="1",
        module="conformal_ivim.audit",
        cli="conformal-ivim",
        repo="akarlin3/conformalIVIM",
        license="MIT",
        stage="Stage 2: Split/CQR/Mondrian/ACI Conformal Calibration, Cohort Shift & Voxel OOD Gate",
    ),
    SuitePackageSpec(
        name="ivimbench",
        suite=SUITE_I_NAME,
        suite_id="1",
        module="ivimbench.audit",
        cli="ivimbench",
        repo="akarlin3/IVIMBench",
        license="MIT",
        stage="Stage 3: Canonical DRO Phantoms, Clean-Room Gnomon/Caliper Rulers & Closed-Loop RT Benchmark",
    ),
    # --- Suite II: Scientific Identifiability & Null-Audit Suite (4 packages) ---
    SuitePackageSpec(
        name="weak-sindy",
        suite=SUITE_II_NAME,
        suite_id="2",
        module="weaksindy.audit",
        cli="weaksindy",
        repo="akarlin3/weakSINDY",
        license="MIT",
        stage="Suite II: Weak-Form Fractional PDE/ODE Identifiability & Ensemble Inclusion Gate",
    ),
    SuitePackageSpec(
        name="chimera-anneal",
        suite=SUITE_II_NAME,
        suite_id="2",
        module="chimera_anneal.audit",
        cli="chimera-anneal",
        repo="akarlin3/chimeraAnneal",
        license="MIT",
        stage="Suite II: Absorbing Collapse vs. Transient Graze Separation & Finite-Size Hazard Gate",
    ),
    SuitePackageSpec(
        name="proteus-mine",
        suite=SUITE_II_NAME,
        suite_id="2",
        module="proteus_mine.audit",
        cli="proteus-mine",
        repo="akarlin3/proteusMine",
        license="MIT",
        stage="Suite II: Catalytic Triad Geometry Screening, pLDDT Stratification & TOST Non-Superiority Gate",
    ),
    SuitePackageSpec(
        name="limbo-audit",
        suite=SUITE_II_NAME,
        suite_id="2",
        module="limbo_audit.audit",
        cli="limbo-audit",
        repo="akarlin3/limboAudit",
        license="MIT",
        stage=(
            "Suite II: Zero-Phantom Citation, Numerical Consistency, Statistical/GRIM, "
            "AI-ism Prose Hygiene & Release-Artifact Provenance Gate (v2.0.0)"
        ),
    ),
)


def _normalize_suite_filter(suite_filter: str) -> SuiteFilterLiteral:
    cleaned = str(suite_filter).strip().lower()
    if cleaned in ("all", "*"):
        return "all"
    if cleaned in (
        "1",
        "i",
        "suite1",
        "suite-1",
        "suite_1",
        "suite i",
        SUITE_I_NAME.lower(),
    ):
        return "1"
    if cleaned in (
        "2",
        "ii",
        "suite2",
        "suite-2",
        "suite_2",
        "suite ii",
        SUITE_II_NAME.lower(),
    ):
        return "2"
    raise ValueError(
        f"Unsupported `suite_filter` {suite_filter!r}; expected 'all', '1', or '2'."
    )


def get_suite_registry(
    suite_filter: str = "all",
    *,
    packages: Sequence[str] | None = None,
) -> tuple[SuitePackageSpec, ...]:
    """Return filtered ``SuitePackageSpec`` entries in canonical catalog order."""
    norm_filter = _normalize_suite_filter(suite_filter)
    selected = [
        spec
        for spec in AVERYCORP_SUITE_REGISTRY
        if norm_filter == "all" or spec.suite_id == norm_filter
    ]
    if packages is not None:
        wanted = {str(p).strip() for p in packages if str(p).strip()}
        known = {spec.name for spec in AVERYCORP_SUITE_REGISTRY}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(
                f"Unknown AveryCorp suite package(s): {unknown}; valid names: {sorted(known)}."
            )
        selected = [spec for spec in selected if spec.name in wanted]
    return tuple(selected)


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _extract_core_audit_dict(raw_report: Any, spec: SuitePackageSpec, seed: int) -> dict[str, Any]:
    if hasattr(raw_report, "to_dict") and callable(raw_report.to_dict):
        rep_map = dict(raw_report.to_dict())
    elif isinstance(raw_report, Mapping):
        rep_map = dict(raw_report)
    else:
        raise TypeError(
            f"Audit runner `{spec.module}.run_audit` returned unsupported type {type(raw_report)!r}."
        )

    metrics_raw = rep_map.get("metrics", {})
    thresholds_raw = rep_map.get("thresholds", {})
    metrics_clean = (
        {str(k): _to_builtin(v) for k, v in metrics_raw.items()}
        if isinstance(metrics_raw, Mapping)
        else {}
    )
    thresholds_clean = (
        {str(k): _to_builtin(v) for k, v in thresholds_raw.items()}
        if isinstance(thresholds_raw, Mapping)
        else {}
    )
    return {
        "package": str(rep_map.get("package", spec.name)),
        "version": str(rep_map.get("version", "unknown")),
        "suite": str(rep_map.get("suite", spec.suite)),
        "stage_role": str(rep_map.get("stage_role", spec.stage)),
        "status": str(rep_map.get("status", "PASS")),
        "verdict": str(rep_map.get("verdict", "")),
        "metrics": metrics_clean,
        "thresholds": thresholds_clean,
        "seed": int(rep_map.get("seed", seed)),
    }


def _discover_git_commit(spec: SuitePackageSpec) -> str | None:
    """Inspect PEP 610 ``direct_url.json`` metadata if available to capture git commit SHA."""
    import subprocess
    import urllib.parse

    dist_candidates = [spec.name]
    if spec.name == "sextant-ivim":
        dist_candidates.append("sextant-core")
    for dist_name in dist_candidates:
        try:
            dist = importlib.metadata.distribution(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        direct_text = dist.read_text("direct_url.json")
        if not direct_text:
            continue
        try:
            direct_info = json.loads(direct_text)
            vcs_info = direct_info.get("vcs_info", {})
            commit_id = vcs_info.get("commit_id")
            if isinstance(commit_id, str) and commit_id:
                return commit_id
            url = str(direct_info.get("url", ""))
            if spec.name != "ivimbench" and url.startswith("file://"):
                repo_path = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path))
                if (repo_path / ".git").exists():
                    proc = subprocess.run(
                        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    sha = proc.stdout.strip()
                    if proc.returncode == 0 and len(sha) == 40:
                        return sha
        except ValueError:
            continue
    return None


@dataclass(frozen=True)
class SuiteAuditReport(Mapping[str, Any]):
    """Structured cross-package diagnostic report across Suite I and Suite II."""

    seed: int
    suite_filter: SuiteFilterLiteral
    overall_status: SuiteStatusLiteral
    ecosystem_complete: bool
    catalog_size: int
    packages: tuple[dict[str, Any], ...]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the cross-suite report to a JSON-compatible dictionary."""
        return {
            "generator": "ivimbench.suite_runner",
            "ivimbench_version": __version__,
            "seed": int(self.seed),
            "suite_filter": str(self.suite_filter),
            "catalog_size": int(self.catalog_size),
            "ecosystem_complete": bool(self.ecosystem_complete),
            "overall_status": str(self.overall_status),
            "summary": dict(self.summary),
            "packages": [dict(entry) for entry in self.packages],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the cross-suite report to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def to_table(self) -> str:
        """Render an aligned plain-text diagnostic summary table."""
        return format_suite_table(self)

    def to_markdown(self) -> str:
        """Render a GitHub-Flavored Markdown cross-suite summary table."""
        return format_suite_markdown(self)

    def to_latex(self) -> str:
        """Render a publication-grade LaTeX ``booktabs`` table."""
        return format_suite_latex(self)

    def to_html(self) -> str:
        """Render a standalone zero-dependency HTML5 cross-suite dashboard."""
        return format_suite_html(self)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())


def run_suite_audit(
    seed: int = 42,
    suite_filter: str = "all",
    *,
    packages: Sequence[str] | None = None,
    strict: bool = False,
) -> SuiteAuditReport:
    """Execute ``run_audit(seed=...)`` across the AveryCorp Suite I / Suite II registry.

    Parameters
    ----------
    seed:
        Deterministic ``PCG64`` seed forwarded to each package's ``run_audit(seed=seed)``.
    suite_filter:
        ``"all"`` (all 7 packages: 3 in Suite I + 4 in Suite II), ``"1"`` (Suite I only),
        or ``"2"`` (Suite II only).
    packages:
        Optional explicit package-name subset filter.
    strict:
        When ``True``, uninstalled companion packages produce ``status="HALT"`` instead
        of ``status="SKIPPED"``.
    """
    norm_filter = _normalize_suite_filter(suite_filter)
    seed_int = int(seed)
    specs = get_suite_registry(norm_filter, packages=packages)

    records: list[dict[str, Any]] = []
    for spec in specs:
        try:
            try:
                mod = importlib.import_module(spec.module)
            except ImportError:
                if spec.name == "sextant-ivim":
                    mod = importlib.import_module("sextant_core.audit")
                else:
                    raise
            raw_rep = mod.run_audit(seed=seed_int)
            core = _extract_core_audit_dict(raw_rep, spec, seed_int)
            digest = _canonical_sha256(core)
            git_commit = _discover_git_commit(spec)
            records.append(
                {
                    "name": spec.name,
                    "package": core["package"],
                    "version": core["version"],
                    "suite": core["suite"],
                    "suite_id": spec.suite_id,
                    "stage": spec.stage,
                    "stage_role": core["stage_role"],
                    "module": spec.module,
                    "cli": spec.cli,
                    "repo": spec.repo,
                    "license": spec.license,
                    "installed": True,
                    "status": core["status"],
                    "verdict": core["verdict"],
                    "metrics": core["metrics"],
                    "thresholds": core["thresholds"],
                    "seed": core["seed"],
                    "report_sha256": digest,
                    "git_commit": git_commit,
                }
            )
        except ImportError:
            missing_status: SuiteStatusLiteral = "HALT" if strict else "SKIPPED"
            if spec.name == "sextant-ivim":
                install_hint = (
                    f"{spec.name} ({spec.module}) not installed; optional MIT runtime plugin "
                    f"(`pip install {spec.name}` or from https://github.com/{spec.repo})."
                )
            else:
                install_hint = (
                    f"{spec.name} ({spec.module}) not installed; install `pip install {spec.name}` "
                    "or `ivimbench[suite]`."
                )
            records.append(
                {
                    "name": spec.name,
                    "package": spec.name,
                    "version": "not-installed",
                    "suite": spec.suite,
                    "suite_id": spec.suite_id,
                    "stage": spec.stage,
                    "stage_role": spec.stage,
                    "module": spec.module,
                    "cli": spec.cli,
                    "repo": spec.repo,
                    "license": spec.license,
                    "installed": False,
                    "status": missing_status,
                    "verdict": install_hint,
                    "metrics": {},
                    "thresholds": {},
                    "seed": seed_int,
                    "report_sha256": None,
                    "git_commit": None,
                }
            )

    installed_count = sum(1 for r in records if r["installed"])
    pass_count = sum(1 for r in records if r["status"] == "PASS")
    warn_count = sum(1 for r in records if r["status"] == "WARN")
    halt_count = sum(1 for r in records if r["status"] == "HALT")
    skipped_count = sum(1 for r in records if r["status"] == "SKIPPED")
    suite_i_count = sum(1 for r in records if r["suite_id"] == "1")
    suite_ii_count = sum(1 for r in records if r["suite_id"] == "2")

    if halt_count > 0:
        overall: SuiteStatusLiteral = "HALT"
    elif warn_count > 0:
        overall = "WARN"
    elif pass_count > 0:
        overall = "PASS"
    else:
        overall = "SKIPPED"

    summary = {
        "total_packages": len(records),
        "installed_packages": installed_count,
        "suite_i_packages": suite_i_count,
        "suite_ii_packages": suite_ii_count,
        "pass_count": pass_count,
        "warn_count": warn_count,
        "halt_count": halt_count,
        "skipped_count": skipped_count,
    }

    return SuiteAuditReport(
        seed=seed_int,
        suite_filter=norm_filter,
        overall_status=overall,
        ecosystem_complete=(installed_count == len(records) and len(records) > 0),
        catalog_size=len(AVERYCORP_SUITE_REGISTRY),
        packages=tuple(records),
        summary=summary,
    )


def _coerce_report_dict(
    report: SuiteAuditReport | Mapping[str, Any] | None,
    *,
    seed: int = 42,
    suite_filter: str = "all",
) -> dict[str, Any]:
    if report is None:
        return run_suite_audit(seed=seed, suite_filter=suite_filter).to_dict()
    if isinstance(report, SuiteAuditReport):
        return report.to_dict()
    if isinstance(report, Mapping):
        return dict(report)
    raise TypeError(f"Expected `SuiteAuditReport` or mapping; got {type(report)!r}.")


def _short_suite_label(entry: Mapping[str, Any]) -> str:
    sid = str(entry.get("suite_id", ""))
    if sid == "1" or str(entry.get("suite", "")).startswith("Suite I:"):
        return "Suite I"
    if sid == "2" or str(entry.get("suite", "")).startswith("Suite II:"):
        return "Suite II"
    return str(entry.get("suite", "Suite"))


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= max_len:
        return clean
    return clean[: max(max_len - 3, 1)] + "..."


def _format_entry_metrics(entry: Mapping[str, Any], *, sep: str = ", ") -> str:
    metrics = entry.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        return "-"
    preferred = (
        "verified_references",
        "traced_numbers_ratio",
        "adversarial_fault_recall",
        "statcheck_trap_recall",
        "aiism_trap_recall",
        "semantic_drift_recall",
        "autofix_roundtrip_pass",
        "figure_provenance_pass",
        "rebuttal_quote_recall",
        "dag_provenance_completeness",
        "multifile_ast_recall",
        "engine6_full_spectrum_recall",
        "engine7_deliverable_suite_pass",
        "engine8_institutional_suite_pass",
        "engine9_sciml_leakage_suite_pass",
    )
    keys = [k for k in preferred if k in metrics]
    if not keys:
        keys = list(metrics.keys())[:4]
    return sep.join(f"{k}: {metrics[k]}" for k in keys)


def format_suite_table(
    report: SuiteAuditReport | Mapping[str, Any] | None = None,
    *,
    seed: int = 42,
    suite_filter: str = "all",
) -> str:
    """Format a cross-suite audit report as an aligned terminal summary table."""
    data = _coerce_report_dict(report, seed=seed, suite_filter=suite_filter)
    pkgs = list(data.get("packages", []))
    summary = dict(data.get("summary", {}))

    header = (
        f"AveryCorp Cross-Suite Diagnostic Runner "
        f"(filter={data.get('suite_filter', 'all')}, seed={data.get('seed', seed)}, "
        f"overall={data.get('overall_status', 'UNKNOWN')})"
    )
    sep = "=" * 116
    thin = "-" * 116
    col_hdr = (
        f"{'Suite':<10} {'Package':<16} {'Version':<14} {'License':<18} "
        f"{'Status':<9} {'Stage / Diagnostic Verdict'}"
    )
    lines = [header, sep, col_hdr, thin]

    for entry in pkgs:
        s_lbl = _short_suite_label(entry)
        name = str(entry.get("name", entry.get("package", "")))
        ver = str(entry.get("version", "unknown"))
        lic = str(entry.get("license", ""))
        status = str(entry.get("status", "UNKNOWN"))
        stage = _truncate(str(entry.get("stage", entry.get("stage_role", ""))), 44)
        lines.append(
            f"{s_lbl:<10} {name:<16} {ver:<14} {lic:<18} {status:<9} {stage}"
        )

    lines.append(thin)
    for entry in pkgs:
        m_str = _format_entry_metrics(entry)
        if m_str != "-":
            name = str(entry.get("name", entry.get("package", "")))
            lines.append(f"  [{name}] {m_str}")
    lines.append(thin)
    lines.append(
        f"Packages: {summary.get('total_packages', len(pkgs))} "
        f"(Suite I={summary.get('suite_i_packages', 0)}, "
        f"Suite II={summary.get('suite_ii_packages', 0)}) | "
        f"Installed={summary.get('installed_packages', 0)} | "
        f"PASS={summary.get('pass_count', 0)} "
        f"WARN={summary.get('warn_count', 0)} "
        f"HALT={summary.get('halt_count', 0)} "
        f"SKIPPED={summary.get('skipped_count', 0)}"
    )
    lines.append(sep)
    return "\n".join(lines)


def _escape_md(text: Any) -> str:
    return " ".join(str(text).replace("|", "\\|").split())


def format_suite_markdown(
    report: SuiteAuditReport | Mapping[str, Any] | None = None,
    *,
    seed: int = 42,
    suite_filter: str = "all",
) -> str:
    """Format a cross-suite audit report as a GitHub-Flavored Markdown document."""
    data = _coerce_report_dict(report, seed=seed, suite_filter=suite_filter)
    pkgs = list(data.get("packages", []))
    summary = dict(data.get("summary", {}))

    lines = [
        "## AveryCorp Scientific Suites Diagnostic Summary",
        "",
        (
            f"- **Filter**: `{data.get('suite_filter', 'all')}` | "
            f"**Seed**: `{data.get('seed', seed)}` | "
            f"**Overall Status**: **{data.get('overall_status', 'UNKNOWN')}** | "
            f"**Installed**: `{summary.get('installed_packages', 0)}/{summary.get('total_packages', len(pkgs))}`"
        ),
        "",
        "| Suite | Package | CLI | Version | License | Stage Role | Status | Key Metrics | Verdict |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |",
    ]

    for entry in pkgs:
        s_lbl = _escape_md(_short_suite_label(entry))
        name = _escape_md(entry.get("name", entry.get("package", "")))
        repo = str(entry.get("repo", "")).strip()
        pkg_cell = f"[`{name}`](https://github.com/{repo})" if repo else f"`{name}`"
        cli = f"`{_escape_md(entry.get('cli', name))}`"
        ver = f"`{_escape_md(entry.get('version', 'unknown'))}`"
        lic = _escape_md(entry.get("license", ""))
        stage = _escape_md(entry.get("stage", entry.get("stage_role", "")))
        status = f"**{_escape_md(entry.get('status', 'UNKNOWN'))}**"
        metrics_cell = _escape_md(_format_entry_metrics(entry))
        verdict = _escape_md(_truncate(str(entry.get("verdict", "")), 96))
        lines.append(
            f"| {s_lbl} | {pkg_cell} | {cli} | {ver} | {lic} | {stage} | {status} | {metrics_cell} | {verdict} |"
        )

    return "\n".join(lines)


def _escape_latex(text: Any) -> str:
    raw = " ".join(str(text).split())
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in raw)


def format_suite_latex(
    report: SuiteAuditReport | Mapping[str, Any] | None = None,
    *,
    seed: int = 42,
    suite_filter: str = "all",
) -> str:
    """Format a cross-suite audit report as a publication-ready LaTeX ``booktabs`` table."""
    data = _coerce_report_dict(report, seed=seed, suite_filter=suite_filter)
    pkgs = list(data.get("packages", []))
    overall = _escape_latex(data.get("overall_status", "UNKNOWN"))
    seed_val = int(data.get("seed", seed))

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            r"\caption{AveryCorp Cross-Suite Identifiability \& Null-Audit Summary "
            rf"($\mathrm{{seed}}={seed_val}$, overall status: \texttt{{{overall}}}).}}"
        ),
        r"\label{tab:averycorp_suite_audit}",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Suite & Package & Version & License & Status & Stage Role \\",
        r"\midrule",
    ]

    metric_notes: list[str] = []
    for entry in pkgs:
        s_lbl = _escape_latex(_short_suite_label(entry))
        name_raw = str(entry.get("name", entry.get("package", "")))
        name = _escape_latex(name_raw)
        ver = _escape_latex(entry.get("version", "unknown"))
        lic = _escape_latex(entry.get("license", ""))
        status = _escape_latex(entry.get("status", "UNKNOWN"))
        stage = _escape_latex(_truncate(str(entry.get("stage", entry.get("stage_role", ""))), 68))
        lines.append(
            rf"{s_lbl} & \texttt{{{name}}} & \texttt{{{ver}}} & {lic} & \textbf{{{status}}} & {stage} \\"
        )
        m_str = _format_entry_metrics(entry)
        if m_str != "-":
            metric_notes.append(rf"\texttt{{{name}}}: {_escape_latex(m_str)}")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    if metric_notes:
        lines.append(r"\vspace{0.4em}")
        lines.append(r"\footnotesize\noindent\textbf{Key Metrics:} " + "; ".join(metric_notes) + ".")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def _status_badge_class(status: str) -> str:
    s = status.upper()
    if s == "PASS":
        return "badge-pass"
    if s == "WARN":
        return "badge-warn"
    if s == "HALT":
        return "badge-halt"
    return "badge-skip"


def format_suite_html(
    report: SuiteAuditReport | Mapping[str, Any] | None = None,
    *,
    seed: int = 42,
    suite_filter: str = "all",
) -> str:
    """Format a cross-suite audit report as a self-contained HTML5 dashboard."""
    data = _coerce_report_dict(report, seed=seed, suite_filter=suite_filter)
    pkgs = list(data.get("packages", []))
    summary = dict(data.get("summary", {}))
    overall = str(data.get("overall_status", "UNKNOWN"))
    overall_cls = _status_badge_class(overall)

    row_fragments: list[str] = []
    for entry in pkgs:
        s_lbl = html.escape(_short_suite_label(entry))
        name = str(entry.get("name", entry.get("package", "")))
        name_esc = html.escape(name)
        repo = str(entry.get("repo", "")).strip()
        repo_link = (
            f'<a href="https://github.com/{html.escape(repo)}" target="_blank" rel="noopener">'
            f"<code>{name_esc}</code></a>"
            if repo
            else f"<code>{name_esc}</code>"
        )
        cli_esc = html.escape(str(entry.get("cli", name)))
        ver_esc = html.escape(str(entry.get("version", "unknown")))
        lic_esc = html.escape(str(entry.get("license", "")))
        stage_esc = html.escape(str(entry.get("stage", entry.get("stage_role", ""))))
        status_str = str(entry.get("status", "UNKNOWN"))
        badge_cls = _status_badge_class(status_str)
        metrics_esc = html.escape(_format_entry_metrics(entry))
        verdict_esc = html.escape(str(entry.get("verdict", "")))
        row_fragments.append(
            "<tr>"
            f"<td>{s_lbl}</td>"
            f"<td>{repo_link}</td>"
            f"<td><code>{cli_esc}</code></td>"
            f"<td><code>{ver_esc}</code></td>"
            f"<td>{lic_esc}</td>"
            f"<td>{stage_esc}</td>"
            f'<td><span class="badge {badge_cls}">{html.escape(status_str)}</span></td>'
            f"<td><code>{metrics_esc}</code></td>"
            f"<td>{verdict_esc}</td>"
            "</tr>"
        )

    rows_html = "\n          ".join(row_fragments)
    embedded_json = html.escape(json.dumps(data, indent=2))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AveryCorp Scientific Suites Audit Report</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --pass: #10b981;
      --warn: #f59e0b;
      --halt: #ef4444;
      --skip: #64748b;
      --accent: #38bdf8;
    }}
    body {{
      margin: 0;
      padding: 2rem;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
      margin-bottom: 1.5rem;
      padding-bottom: 1rem;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 1.5rem; }}
    .meta {{ color: var(--muted); font-size: 0.9rem; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      padding: 1rem;
    }}
    .card .label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; }}
    .card .value {{ font-size: 1.4rem; font-weight: 700; margin-top: 0.25rem; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      overflow: hidden;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 0.75rem 0.85rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{ background: rgba(15, 23, 42, 0.6); color: var(--muted); font-weight: 600; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; }}
    .badge {{
      display: inline-block;
      padding: 0.2rem 0.55rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .badge-pass {{ background: rgba(16, 185, 129, 0.2); color: var(--pass); }}
    .badge-warn {{ background: rgba(245, 158, 11, 0.2); color: var(--warn); }}
    .badge-halt {{ background: rgba(239, 68, 68, 0.2); color: var(--halt); }}
    .badge-skip {{ background: rgba(100, 116, 139, 0.25); color: #cbd5e1; }}
    details {{ margin-top: 1.5rem; background: var(--panel); border: 1px solid var(--border); border-radius: 0.5rem; padding: 1rem; }}
    pre {{ overflow-x: auto; font-size: 0.8rem; color: #cbd5e1; margin: 0.75rem 0 0; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>AveryCorp Scientific Suites Cross-Package Audit</h1>
        <div class="meta">Filter: <code>{html.escape(str(data.get("suite_filter", "all")))}</code> &middot; Seed: <code>{int(data.get("seed", seed))}</code> &middot; Runner: <code>ivimbench v{html.escape(__version__)}</code></div>
      </div>
      <div><span class="badge {overall_cls}">OVERALL: {html.escape(overall)}</span></div>
    </header>
    <section class="cards">
      <div class="card"><div class="label">Catalog Packages</div><div class="value">{int(summary.get("total_packages", len(pkgs)))}</div></div>
      <div class="card"><div class="label">Suite I (Clinical MRI)</div><div class="value">{int(summary.get("suite_i_packages", 0))}</div></div>
      <div class="card"><div class="label">Suite II (Null-Audit)</div><div class="value">{int(summary.get("suite_ii_packages", 0))}</div></div>
      <div class="card"><div class="label">Installed</div><div class="value">{int(summary.get("installed_packages", 0))} / {int(summary.get("total_packages", len(pkgs)))}</div></div>
      <div class="card"><div class="label">PASS / WARN / HALT</div><div class="value">{int(summary.get("pass_count", 0))} / {int(summary.get("warn_count", 0))} / {int(summary.get("halt_count", 0))}</div></div>
    </section>
    <table>
      <thead>
        <tr>
          <th>Suite</th>
          <th>Package</th>
          <th>CLI</th>
          <th>Version</th>
          <th>License</th>
          <th>Stage Role</th>
          <th>Status</th>
          <th>Key Metrics</th>
          <th>Verdict</th>
        </tr>
      </thead>
      <tbody>
          {rows_html}
      </tbody>
    </table>
    <details>
      <summary>Machine-Readable Provenance JSON</summary>
      <pre>{embedded_json}</pre>
    </details>
  </div>
</body>
</html>
"""


def build_audit_baseline(
    report: SuiteAuditReport | None = None,
    *,
    seed: int = 42,
    existing_baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic ``audit-baseline.json`` dictionary for all 7 AveryCorp packages."""
    active = report if report is not None else run_suite_audit(seed=seed, suite_filter="all")
    prev_pkgs: dict[str, Mapping[str, Any]] = {}
    if existing_baseline is not None and isinstance(existing_baseline.get("packages"), Mapping):
        prev_pkgs = {
            str(k): v
            for k, v in existing_baseline["packages"].items()
            if isinstance(v, Mapping)
        }

    packages_map: dict[str, dict[str, Any]] = {}
    for entry in active.packages:
        name = str(entry["name"])
        if entry["installed"]:
            packages_map[name] = {
                "name": name,
                "package": entry["package"],
                "version": entry["version"],
                "suite": entry["suite"],
                "suite_id": entry["suite_id"],
                "stage": entry["stage"],
                "stage_role": entry["stage_role"],
                "module": entry["module"],
                "cli": entry["cli"],
                "repo": entry["repo"],
                "license": entry["license"],
                "status": entry["status"],
                "verdict": entry["verdict"],
                "metrics": dict(entry["metrics"]),
                "thresholds": dict(entry["thresholds"]),
                "seed": int(entry["seed"]),
                "report_sha256": entry["report_sha256"],
            }
        elif name in prev_pkgs:
            preserved = dict(prev_pkgs[name])
            preserved["name"] = name
            preserved["suite"] = entry["suite"]
            preserved["suite_id"] = entry["suite_id"]
            preserved["stage"] = entry["stage"]
            preserved["module"] = entry["module"]
            preserved["cli"] = entry["cli"]
            preserved["repo"] = entry["repo"]
            preserved["license"] = entry["license"]
            packages_map[name] = preserved
        else:
            packages_map[name] = {
                "name": name,
                "package": name,
                "version": "not-installed",
                "suite": entry["suite"],
                "suite_id": entry["suite_id"],
                "stage": entry["stage"],
                "stage_role": entry["stage"],
                "module": entry["module"],
                "cli": entry["cli"],
                "repo": entry["repo"],
                "license": entry["license"],
                "status": "SKIPPED",
                "verdict": entry["verdict"],
                "metrics": {},
                "thresholds": {},
                "seed": int(entry["seed"]),
                "report_sha256": None,
            }

    statuses = [p["status"] for p in packages_map.values() if p["status"] != "SKIPPED"]
    if "HALT" in statuses:
        baseline_status = "HALT"
    elif "WARN" in statuses:
        baseline_status = "WARN"
    elif "PASS" in statuses:
        baseline_status = "PASS"
    else:
        baseline_status = "SKIPPED"

    return {
        "schema_version": "1.0.0",
        "generator": "ivimbench.suite_runner",
        "ivimbench_version": __version__,
        "seed": int(active.seed),
        "catalog_size": len(AVERYCORP_SUITE_REGISTRY),
        "suite_counts": {
            SUITE_I_NAME: sum(1 for s in AVERYCORP_SUITE_REGISTRY if s.suite_id == "1"),
            SUITE_II_NAME: sum(1 for s in AVERYCORP_SUITE_REGISTRY if s.suite_id == "2"),
        },
        "overall_status": baseline_status,
        "packages": packages_map,
    }


def build_audit_lock(
    report: SuiteAuditReport | None = None,
    *,
    seed: int = 42,
    existing_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic ``audit-lock.json`` lockfile pinning hashes & versions at ``seed=42``."""
    active = report if report is not None else run_suite_audit(seed=seed, suite_filter="all")
    prev_entries: dict[str, Mapping[str, Any]] = {}
    if existing_lock is not None:
        raw_prev = existing_lock.get("packages")
        if isinstance(raw_prev, Mapping):
            prev_entries = {str(k): v for k, v in raw_prev.items() if isinstance(v, Mapping)}
        elif isinstance(raw_prev, list):
            for item in raw_prev:
                if isinstance(item, Mapping) and "name" in item:
                    prev_entries[str(item["name"])] = item

    locked_packages: dict[str, dict[str, Any]] = {}
    for entry in active.packages:
        name = str(entry["name"])
        if entry["installed"]:
            pkg_lock: dict[str, Any] = {
                "name": name,
                "suite": entry["suite"],
                "suite_id": entry["suite_id"],
                "module": entry["module"],
                "cli": entry["cli"],
                "repo": entry["repo"],
                "license": entry["license"],
                "stage": entry["stage"],
                "version": entry["version"],
                "git_commit": entry.get("git_commit"),
                "status": entry["status"],
                "seed": int(entry["seed"]),
                "report_sha256": entry["report_sha256"],
            }
            if name == "ivimbench":
                from .audit import run_audit as _run_ivim_audit

                standalone_rep = _run_ivim_audit(
                    seed=int(entry["seed"]),
                    prefer_sextant=False,
                    prefer_conformal_ivim=False,
                )
                if standalone_rep.attestation is not None:
                    pkg_lock["standalone_report_sha256"] = standalone_rep.attestation.report_sha256
            locked_packages[name] = pkg_lock
        elif name in prev_entries:
            preserved = dict(prev_entries[name])
            preserved.update(
                {
                    "name": name,
                    "suite": entry["suite"],
                    "suite_id": entry["suite_id"],
                    "module": entry["module"],
                    "cli": entry["cli"],
                    "repo": entry["repo"],
                    "license": entry["license"],
                    "stage": entry["stage"],
                }
            )
            locked_packages[name] = preserved
        else:
            locked_packages[name] = {
                "name": name,
                "suite": entry["suite"],
                "suite_id": entry["suite_id"],
                "module": entry["module"],
                "cli": entry["cli"],
                "repo": entry["repo"],
                "license": entry["license"],
                "stage": entry["stage"],
                "version": "not-installed",
                "git_commit": None,
                "status": "SKIPPED",
                "seed": int(entry["seed"]),
                "report_sha256": None,
            }

    catalog_digest = _canonical_sha256(
        {
            "seed": int(active.seed),
            "packages": {
                k: {
                    "repo": v["repo"],
                    "module": v["module"],
                    "version": v["version"],
                    "status": v["status"],
                    "report_sha256": v["report_sha256"],
                }
                for k, v in locked_packages.items()
            },
        }
    )

    suite_i_digests = [
        str(locked_packages[s.name].get("report_sha256") or "")
        for s in AVERYCORP_SUITE_REGISTRY
        if s.suite_id == "1" and locked_packages.get(s.name)
    ]
    chain_digest = hashlib.sha256(
        json.dumps(suite_i_digests, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "schema_version": "1.0.0",
        "generator": "ivimbench.suite_runner",
        "ivimbench_version": __version__,
        "seed": int(active.seed),
        "catalog_size": len(AVERYCORP_SUITE_REGISTRY),
        "suite_i_count": sum(1 for s in AVERYCORP_SUITE_REGISTRY if s.suite_id == "1"),
        "suite_ii_count": sum(1 for s in AVERYCORP_SUITE_REGISTRY if s.suite_id == "2"),
        "catalog_sha256": catalog_digest,
        "chain_sha256": chain_digest,
        "packages": locked_packages,
    }


def refresh_suite_artifacts(
    baseline_path: str | Path = DEFAULT_BASELINE_FILENAME,
    lock_path: str | Path = DEFAULT_LOCK_FILENAME,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run ``run_suite_audit(seed=seed)`` and write refreshed baseline & lock JSON files."""
    b_path = Path(baseline_path)
    l_path = Path(lock_path)

    existing_b = (
        json.loads(b_path.read_text(encoding="utf-8")) if b_path.is_file() else None
    )
    existing_l = (
        json.loads(l_path.read_text(encoding="utf-8")) if l_path.is_file() else None
    )

    report = run_suite_audit(seed=seed, suite_filter="all")
    baseline = build_audit_baseline(report, seed=seed, existing_baseline=existing_b)
    lock = build_audit_lock(report, seed=seed, existing_lock=existing_l)

    b_path.parent.mkdir(parents=True, exist_ok=True)
    l_path.parent.mkdir(parents=True, exist_ok=True)
    b_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    l_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return baseline, lock


def _load_json_or_mapping(source: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)
    return dict(json.loads(Path(source).read_text(encoding="utf-8")))


def verify_against_baseline(
    report: SuiteAuditReport | Mapping[str, Any],
    baseline: Mapping[str, Any] | str | Path = DEFAULT_BASELINE_FILENAME,
    *,
    atol: float = 1.0e-6,
) -> dict[str, Any]:
    """Compare installed package metrics and statuses in ``report`` against ``audit-baseline.json``."""
    rep_dict = _coerce_report_dict(report)
    base_dict = _load_json_or_mapping(baseline)
    base_pkgs = dict(base_dict.get("packages", {}))

    drifts: list[dict[str, Any]] = []
    checked = 0
    for entry in rep_dict.get("packages", []):
        if not entry.get("installed"):
            continue
        name = str(entry["name"])
        if name not in base_pkgs:
            drifts.append({"package": name, "reason": "missing_from_baseline"})
            continue
        ref = base_pkgs[name]
        if ref.get("status") == "SKIPPED":
            continue
        checked += 1
        if entry.get("status") != ref.get("status"):
            drifts.append(
                {
                    "package": name,
                    "reason": "status_mismatch",
                    "expected": ref.get("status"),
                    "observed": entry.get("status"),
                }
            )
        ref_metrics = dict(ref.get("metrics", {}))
        obs_metrics = dict(entry.get("metrics", {}))
        for m_key, m_exp in ref_metrics.items():
            if m_key not in obs_metrics:
                drifts.append({"package": name, "reason": "missing_metric", "metric": m_key})
                continue
            m_obs = obs_metrics[m_key]
            if (
                name == "ivimbench"
                and m_key in ("fitter_backend", "uq_backend")
                and m_obs in ("ivimbench_builtin", "sextant_core", "conformal_ivim")
            ):
                continue
            if isinstance(m_exp, (int, float)) and not isinstance(m_exp, bool) and isinstance(
                m_obs, (int, float)
            ):
                if abs(float(m_obs) - float(m_exp)) > atol:
                    drifts.append(
                        {
                            "package": name,
                            "reason": "metric_drift",
                            "metric": m_key,
                            "expected": m_exp,
                            "observed": m_obs,
                        }
                    )
            elif m_obs != m_exp:
                drifts.append(
                    {
                        "package": name,
                        "reason": "metric_drift",
                        "metric": m_key,
                        "expected": m_exp,
                        "observed": m_obs,
                    }
                )

    return {
        "passed": len(drifts) == 0,
        "checked_installed_packages": checked,
        "drifts": drifts,
    }


_LIMBO_OPEN_CORE_METRIC_KEYS: tuple[str, ...] = (
    "verified_references",
    "phantom_citations",
    "identifier_coverage",
    "traced_numbers_ratio",
    "adversarial_fault_recall",
    "self_citation_fraction",
    "statcheck_trap_recall",
    "aiism_trap_recall",
)
_LIMBO_OPEN_CORE_THRESHOLD_KEYS: tuple[str, ...] = (
    "max_phantom_citations",
    "min_identifier_coverage",
    "min_traced_numbers_ratio",
    "min_adversarial_fault_recall",
    "max_self_citation_fraction",
    "min_statcheck_trap_recall",
    "min_aiism_trap_recall",
    "consistency_rtol",
    "consistency_atol",
)


def _parse_semver_tuple(ver: Any) -> tuple[int, int, int] | None:
    parts = str(ver).strip().split(".")[:3]
    if len(parts) < 3 or not all(p.isdigit() for p in parts):
        return None
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _compute_open_core_projected_sha256(
    entry: Mapping[str, Any],
    ref: Mapping[str, Any],
) -> str | None:
    """Project a superset ``limbo-audit`` report onto the Open-Core v2.0.0 schema for lock verification."""
    if str(entry.get("name")) != "limbo-audit":
        return None
    obs_ver = _parse_semver_tuple(entry.get("version"))
    ref_ver = _parse_semver_tuple(ref.get("version"))
    if obs_ver is None or ref_ver is None or obs_ver <= ref_ver:
        return None
    obs_metrics = entry.get("metrics")
    obs_thresholds = entry.get("thresholds")
    if not isinstance(obs_metrics, Mapping) or not isinstance(obs_thresholds, Mapping):
        return None
    if not all(k in obs_metrics for k in _LIMBO_OPEN_CORE_METRIC_KEYS):
        return None
    if not all(k in obs_thresholds for k in _LIMBO_OPEN_CORE_THRESHOLD_KEYS):
        return None
    projected_core = {
        "package": str(entry.get("package", "limbo-audit")),
        "version": str(ref.get("version", "1.0.0")),
        "suite": str(entry.get("suite", "")),
        "stage_role": str(entry.get("stage_role", "")),
        "status": str(entry.get("status", "PASS")),
        "verdict": str(entry.get("verdict", "")),
        "metrics": {k: _to_builtin(obs_metrics[k]) for k in _LIMBO_OPEN_CORE_METRIC_KEYS},
        "thresholds": {k: _to_builtin(obs_thresholds[k]) for k in _LIMBO_OPEN_CORE_THRESHOLD_KEYS},
        "seed": int(entry.get("seed", ref.get("seed", 42))),
    }
    return _canonical_sha256(projected_core)


def verify_against_lock(
    report: SuiteAuditReport | Mapping[str, Any],
    lock: Mapping[str, Any] | str | Path = DEFAULT_LOCK_FILENAME,
) -> dict[str, Any]:
    """Verify installed package ``report_sha256`` and ``chain_sha256`` digests against ``audit-lock.json``."""
    rep_dict = _coerce_report_dict(report)
    lock_dict = _load_json_or_mapping(lock)
    lock_pkgs = dict(lock_dict.get("packages", {}))

    mismatches: list[dict[str, Any]] = []
    verified = 0

    rep_pkgs = {str(e["name"]): e for e in rep_dict.get("packages", []) if e.get("installed")}
    if not lock_pkgs:
        mismatches.append(
            {
                "package": "audit_lock",
                "reason": "empty_lock_packages",
                "expected": ">=1",
                "observed": 0,
            }
        )
    else:
        exp_chain_sha = lock_dict.get("chain_sha256")
        if not isinstance(exp_chain_sha, str) or not exp_chain_sha:
            mismatches.append(
                {
                    "package": "suite_i_chain",
                    "reason": "missing_chain_sha256",
                    "expected": None,
                    "observed": exp_chain_sha,
                }
            )
        else:
            chain_inputs: list[str] = []
            suite_i_lock_names: list[str] = []
            for s in AVERYCORP_SUITE_REGISTRY:
                if s.suite_id != "1" or s.name not in lock_pkgs:
                    continue
                suite_i_lock_names.append(s.name)
                ref = lock_pkgs[s.name]
                if s.name in rep_pkgs:
                    entry = rep_pkgs[s.name]
                    obs = entry.get("report_sha256")
                    exp = ref.get("report_sha256")
                    alt = ref.get("standalone_report_sha256")
                    proj = _compute_open_core_projected_sha256(entry, ref)
                    if (
                        isinstance(exp, str)
                        and exp
                        and isinstance(obs, str)
                        and (obs == exp or (isinstance(alt, str) and obs == alt) or proj == exp)
                    ):
                        chain_inputs.append(exp)
                    else:
                        chain_inputs.append(str(obs or ""))
                else:
                    chain_inputs.append(str(ref.get("report_sha256") or ""))
            recomputed_chain = hashlib.sha256(
                json.dumps(chain_inputs, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if exp_chain_sha != recomputed_chain:
                mismatches.append(
                    {
                        "package": "suite_i_chain",
                        "reason": "chain_sha256_mismatch",
                        "expected": recomputed_chain,
                        "observed": exp_chain_sha,
                    }
                )
            elif (
                "chain_sha256" in rep_dict
                and suite_i_lock_names
                and all(name in rep_pkgs for name in suite_i_lock_names)
                and rep_dict.get("chain_sha256") != exp_chain_sha
            ):
                mismatches.append(
                    {
                        "package": "suite_i_chain",
                        "reason": "chain_sha256_mismatch",
                        "expected": exp_chain_sha,
                        "observed": rep_dict.get("chain_sha256"),
                    }
                )

    for entry in rep_dict.get("packages", []):
        if not entry.get("installed"):
            continue
        name = str(entry["name"])
        if name not in lock_pkgs:
            mismatches.append({"package": name, "reason": "missing_from_lock"})
            continue
        ref = lock_pkgs[name]
        exp_sha = ref.get("report_sha256")
        obs_sha = entry.get("report_sha256")
        if not isinstance(exp_sha, str) or not exp_sha:
            mismatches.append({"package": name, "reason": "missing_expected_sha256"})
            continue
        if not isinstance(obs_sha, str) or not obs_sha:
            mismatches.append(
                {
                    "package": name,
                    "reason": "missing_observed_sha256",
                    "expected": exp_sha,
                    "observed": obs_sha,
                }
            )
            continue
        verified += 1
        alt_sha = ref.get("standalone_report_sha256")
        valid_shas = {exp_sha} | ({alt_sha} if isinstance(alt_sha, str) and alt_sha else set())
        projected_sha = _compute_open_core_projected_sha256(entry, ref)
        if obs_sha not in valid_shas and projected_sha not in valid_shas:
            mismatches.append(
                {
                    "package": name,
                    "reason": "sha256_mismatch",
                    "expected": exp_sha,
                    "observed": obs_sha,
                }
            )

    if verified == 0 and lock_pkgs:
        mismatches.append(
            {
                "package": "audit_lock",
                "reason": "no_installed_packages_verified",
                "expected": ">=1",
                "observed": 0,
            }
        )

    return {
        "passed": len(mismatches) == 0,
        "verified_installed_packages": verified,
        "mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# Unified deterministic web verification fixture (``--export-web-fixture``)
# ---------------------------------------------------------------------------

WEB_FIXTURE_SCHEMA_VERSION = "1.0.0"
_BIDS_VERSION = "1.9.0"
_IVIMBENCH_CODE_URL = "https://github.com/akarlin3/IVIMBench"

# Canonical Suite I decision table: Stage 1 (sextantIVIM D* railing gate) x
# Stage 2 (conformalIVIM cohort-shift gate) -> Stage 3 (IVIMBench RT action).
# ``regret_vs_baseline_dose`` is the clinical utility regret of the emitted action
# relative to the baseline-dose policy; holding the baseline dose is zero-regret
# by construction.
AUDIT_CHAIN_STATE_TABLE: tuple[dict[str, Any], ...] = (
    {
        "state_id": "S1_PASS__S2_PASS",
        "stage1_sextant_ivim": {"status": "PASS", "gate": "interior_identifiable"},
        "stage2_conformal_ivim": {"status": "PASS", "gate": "in_distribution"},
        "stage3_action": "PROCEED",
        "rationale": (
            "D* interior-identifiable and calibration cohort in-distribution: "
            "conformal intervals are valid; proceed with VoI-gated dose escalation."
        ),
    },
    {
        "state_id": "S1_PASS__S2_WARN",
        "stage1_sextant_ivim": {"status": "PASS", "gate": "interior_identifiable"},
        "stage2_conformal_ivim": {"status": "WARN", "gate": "cohort_shift"},
        "stage3_action": "WIDEN_MONDRIAN_STRATA",
        "rationale": (
            "Fits identifiable but DeploymentValidityMonitor fires a cohort shift: "
            "recalibrate with widened Mondrian (D*-tercile) strata before escalation."
        ),
    },
    {
        "state_id": "S1_WARN__S2_PASS",
        "stage1_sextant_ivim": {"status": "WARN", "gate": "dstar_boundary_railed"},
        "stage2_conformal_ivim": {"status": "PASS", "gate": "in_distribution"},
        "stage3_action": "HOLD_BASELINE_DOSE",
        "regret_vs_baseline_dose": 0.0,
        "rationale": (
            "D* optimizer railed at the bound: perfusion parameters are not identifiable, "
            "so no interval can license escalation; hold baseline dose (zero regret)."
        ),
    },
    {
        "state_id": "S1_WARN__S2_WARN",
        "stage1_sextant_ivim": {"status": "WARN", "gate": "dstar_boundary_railed"},
        "stage2_conformal_ivim": {"status": "WARN", "gate": "cohort_shift"},
        "stage3_action": "HOLD_BASELINE_DOSE",
        "regret_vs_baseline_dose": 0.0,
        "rationale": (
            "Railed D* fits under cohort shift: both identifiability and calibration "
            "validity fail; hold baseline dose (zero regret)."
        ),
    },
)


def _gate_is_clear(status: Any) -> bool:
    return str(status).upper() in ("PASS", "SKIPPED")


def build_audit_chain_states(
    report: SuiteAuditReport | Mapping[str, Any] | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Return the 4-state Suite I ``AuditChain`` decision table plus the live ``seed`` chain."""
    rep_dict = _coerce_report_dict(report, seed=seed, suite_filter="all")
    by_name = {str(p.get("name")): p for p in rep_dict.get("packages", [])}
    ivim_metrics = dict((by_name.get("ivimbench") or {}).get("metrics") or {})
    regret_reduction = ivim_metrics.get("closed_loop_regret_reduction")

    states: list[dict[str, Any]] = []
    for row in AUDIT_CHAIN_STATE_TABLE:
        state = json.loads(json.dumps(row))
        if state["stage3_action"] != "HOLD_BASELINE_DOSE":
            state["closed_loop_regret_reduction"] = (
                float(regret_reduction) if isinstance(regret_reduction, (int, float)) else None
            )
        state["state_sha256"] = _canonical_sha256(state)
        states.append(state)

    s1 = by_name.get("sextant-ivim") or {}
    s2 = by_name.get("conformal-ivim") or {}
    s3 = by_name.get("ivimbench") or {}
    s1_clear = _gate_is_clear(s1.get("status", "SKIPPED"))
    s2_clear = _gate_is_clear(s2.get("status", "SKIPPED"))
    live_id = f"S1_{'PASS' if s1_clear else 'WARN'}__S2_{'PASS' if s2_clear else 'WARN'}"
    halted = any(str(x.get("status", "")).upper() == "HALT" for x in (s1, s2, s3))
    live_action = (
        "HALT"
        if halted
        else next(s["stage3_action"] for s in states if s["state_id"] == live_id)
    )
    stage_digests = [
        str(x.get("report_sha256") or "") for x in (s1, s2, s3)
    ]
    live_chain = {
        "pipeline": "sextantIVIM -> conformalIVIM -> IVIMBench",
        "seed": int(rep_dict.get("seed", seed)),
        "stages": [
            {
                "stage_index": idx,
                "package": name,
                "installed": bool(entry.get("installed", False)),
                "status": str(entry.get("status", "SKIPPED")),
                "report_sha256": entry.get("report_sha256"),
            }
            for idx, (name, entry) in enumerate(
                (("sextant-ivim", s1), ("conformal-ivim", s2), ("ivimbench", s3)), start=1
            )
        ],
        "ecosystem_complete": all(bool(x.get("installed")) for x in (s1, s2, s3)),
        "matched_state_id": None if halted else live_id,
        "stage3_action": live_action,
        "chain_sha256": hashlib.sha256(
            json.dumps(stage_digests, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    return {
        "suite": SUITE_I_NAME,
        "pipeline": "Stage 1 (sextantIVIM) x Stage 2 (conformalIVIM) -> Stage 3 (IVIMBench)",
        "states": states,
        "live_chain": live_chain,
    }


def _bids_generated_by() -> list[dict[str, str]]:
    return [
        {
            "Name": "IVIMBench",
            "Version": __version__,
            "Description": (
                "AveryCorp Suite I Stage-3 IVIM trust-spine audit "
                "(sextantIVIM railing gate -> conformalIVIM shift gate -> IVIMBench action)"
            ),
            "CodeURL": _IVIMBENCH_CODE_URL,
        }
    ]


def build_sample_bids_sidecars(seed: int = 42) -> dict[str, Any]:
    """Return two deterministic BIDS-Derivatives ``<prefix>_desc-ivim_audit.json`` QA sidecars."""
    states = {s["state_id"]: s for s in AUDIT_CHAIN_STATE_TABLE}

    def _sidecar(
        *,
        prefix: str,
        source: str,
        protocol: str,
        bvalues: list[float],
        n_fg: int,
        railed: int,
        monitor: dict[str, Any],
        coverage: dict[str, Any],
        state_id: str,
        stage1_status: str,
        stage2_status: str,
    ) -> dict[str, Any]:
        rail_frac = round(railed / n_fg, 3)
        action = states[state_id]["stage3_action"]
        doc: dict[str, Any] = {
            "Description": "IVIMBench Suite I IVIM trust-spine QA audit sidecar",
            "Sources": [f"bids::{prefix.split('_')[0]}/dwi/{prefix}_dwi.nii.gz"],
            "GeneratedBy": _bids_generated_by(),
            "SoftwareName": "IVIMBench",
            "SoftwareVersion": __version__,
            "ProtocolName": protocol,
            "BValues": bvalues,
            "Seed": int(seed),
            "FixtureSource": source,
            "ForegroundVoxels": n_fg,
            "RailedVoxels": railed,
            "railing_fraction_1d": rail_frac,
            "DeploymentValidityMonitor": monitor,
            "ConformalCoverage": coverage,
            "AuditChain": {
                "pipeline": "sextantIVIM -> conformalIVIM -> IVIMBench",
                "stage1_sextant_ivim": stage1_status,
                "stage2_conformal_ivim": stage2_status,
                "state_id": state_id,
                "stage3_action": action,
            },
            "Warnings": [],
        }
        if "regret_vs_baseline_dose" in states[state_id]:
            doc["AuditChain"]["regret_vs_baseline_dose"] = states[state_id][
                "regret_vs_baseline_dose"
            ]
        if rail_frac >= 0.5:
            doc["Warnings"].append(
                f"DSTAR_BOUNDARY_RAILING: {rail_frac:.1%} of foreground voxels railed at the "
                "D* optimizer bound; perfusion parameters not identifiable."
            )
        if monitor["fires"]:
            doc["Warnings"].append(
                "DEPLOYMENT_SHIFT: DeploymentValidityMonitor fired (Mahalanobis p="
                f"{monitor['p_value']:.4f}, AUC={monitor['auc']:.3f}); calibration cohort "
                "is not exchangeable with this acquisition."
            )
        cov_gap = float(coverage["nominal_coverage"]) - float(coverage["empirical_coverage"])
        if cov_gap > 0.05:
            doc["Warnings"].append(
                f"COVERAGE_SHORTFALL: empirical coverage {coverage['empirical_coverage']:.3f} is "
                f"{cov_gap:.3f} below the nominal {coverage['nominal_coverage']:.2f} target."
            )
        doc["QCStatus"] = "PASS" if not doc["Warnings"] else "WARN"
        doc["SidecarSHA256"] = _canonical_sha256(doc)
        return doc

    osipi_prefix = "sub-01"
    tcga_prefix = "sub-02"
    osipi = _sidecar(
        prefix=osipi_prefix,
        source="OSIPI TF2.4 IVIM DRO (interior-identifiable abdomen phantom)",
        protocol="osipi",
        bvalues=[0.0, 10.0, 20.0, 30.0, 50.0, 80.0, 100.0, 200.0, 400.0, 600.0, 800.0],
        n_fg=4096,
        railed=0,
        monitor={
            "fires": False,
            "is_stale": False,
            "auc": 0.512,
            "mahalanobis_stat": 2.84,
            "p_value": 0.4172,
            "residual_rms_ratio": 1.01,
            "backend": "conformal_ivim.DeploymentValidityMonitor",
        },
        coverage={"method": "mondrian_cqr", "nominal_coverage": 0.9, "empirical_coverage": 0.93},
        state_id="S1_PASS__S2_PASS",
        stage1_status="PASS",
        stage2_status="PASS",
    )
    tcga = _sidecar(
        prefix=tcga_prefix,
        source="TCGA-LIHC liver DWI (clinical, sparse b-value protocol)",
        protocol="clinical_sparse",
        bvalues=[0.0, 50.0, 400.0, 800.0],
        n_fg=4096,
        railed=2220,
        monitor={
            "fires": True,
            "is_stale": True,
            "auc": 0.873,
            "mahalanobis_stat": 41.37,
            "p_value": 0.0025,
            "residual_rms_ratio": 1.86,
            "backend": "conformal_ivim.DeploymentValidityMonitor",
        },
        coverage={"method": "mondrian_cqr", "nominal_coverage": 0.9, "empirical_coverage": 0.712},
        state_id="S1_WARN__S2_WARN",
        stage1_status="WARN",
        stage2_status="WARN",
    )
    return {
        "dataset_description": {
            "Name": "IVIMBench Suite I QA Audit Derivatives (web fixture)",
            "BIDSVersion": _BIDS_VERSION,
            "DatasetType": "derivative",
            "License": "MIT",
            "GeneratedBy": _bids_generated_by(),
        },
        "osipi_interior_pass": {
            "filename": f"{osipi_prefix}/dwi/{osipi_prefix}_desc-ivim_audit.json",
            "sidecar": osipi,
        },
        "tcga_lihc_railed_54pct_shift": {
            "filename": f"{tcga_prefix}/dwi/{tcga_prefix}_desc-ivim_audit.json",
            "sidecar": tcga,
        },
    }


def build_web_fixture(
    report: SuiteAuditReport | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Build the unified deterministic web verification payload.

    Combines the 7-package ``AuditReport`` ledger, the 4-state Suite I ``AuditChain``
    decision table, and two sample BIDS ``<prefix>_desc-ivim_audit.json`` sidecars.
    No timestamps or platform fingerprints are embedded, so identical installs and
    ``seed`` produce byte-identical output.
    """
    active = report if report is not None else run_suite_audit(seed=seed, suite_filter="all")
    rep_dict = active.to_dict()
    packages = [dict(p) for p in rep_dict["packages"]]
    suite_summary = {
        "seed": int(active.seed),
        "catalog_size": int(active.catalog_size),
        "overall_status": str(active.overall_status),
        "ecosystem_complete": bool(active.ecosystem_complete),
        "summary": dict(active.summary),
        "registry": [spec.to_dict() for spec in AVERYCORP_SUITE_REGISTRY],
        "packages": packages,
        "report_sha256": {str(p["name"]): p.get("report_sha256") for p in packages},
        "baseline_metrics": {
            str(p["name"]): dict(p.get("metrics") or {}) for p in packages if p.get("installed")
        },
        "latex_booktabs": format_suite_latex(active),
    }
    payload: dict[str, Any] = {
        "schema_version": WEB_FIXTURE_SCHEMA_VERSION,
        "generator": "ivimbench.suite_runner.build_web_fixture",
        "ivimbench_version": __version__,
        "seed": int(active.seed),
        "suite_summary": suite_summary,
        "audit_chain_states": build_audit_chain_states(active, seed=int(active.seed)),
        "sample_bids_sidecars": build_sample_bids_sidecars(seed=int(active.seed)),
    }
    payload["fixture_sha256"] = _canonical_sha256(payload)
    return payload


def write_web_fixture(
    path: str | Path,
    report: SuiteAuditReport | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Write :func:`build_web_fixture` output to ``path`` as sorted, indented JSON."""
    payload = build_web_fixture(report, seed=seed)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
