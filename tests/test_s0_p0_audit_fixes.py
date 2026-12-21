"""Regression tests for escalated S0/P0 audit fixes in IVIMBench."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ivimbench.audit import (
    SUITE_I_NAME,
    AuditAttestation,
    AuditReport,
    build_suite1_audit_chain,
    compute_chain_sha256,
    verify_suite_audit_lock,
)
from ivimbench.io.clinical_bridge import export_slicer_rt_bundle
from ivimbench.suite_runner import verify_against_lock

REPO_ROOT = Path(__file__).resolve().parent.parent


def _synthetic_fit(n: int, f_point: float, f_lo: float, f_hi: float) -> dict[str, np.ndarray]:
    point = np.tile(np.array([[1.0e-3, 20.0e-3, f_point]]), (n, 1))
    lower = np.tile(np.array([[0.8e-3, 15.0e-3, f_lo]]), (n, 1))
    upper = np.tile(np.array([[1.2e-3, 25.0e-3, f_hi]]), (n, 1))
    return {
        "point": point,
        "lower": lower,
        "upper": upper,
        "ci_width": upper - lower,
        "dstar_railed": np.zeros(n, dtype=bool),
        "ood_mask": np.zeros(n, dtype=bool),
    }


def _vol_meta(n: int) -> dict[str, Any]:
    return {
        "mask": np.ones((n, 1, 1), dtype=bool),
        "shape": (n, 1, 1),
        "affine": np.eye(4, dtype=np.float64),
    }


def test_slicer_rt_bridge_fails_closed_and_is_monotonic(tmp_path: Path) -> None:
    n = 100
    wide = _synthetic_fit(n, f_point=0.10, f_lo=0.02, f_hi=0.19)
    res_wide = export_slicer_rt_bundle(
        tmp_path / "wide_pass",
        "01",
        wide,
        {"overall_status": "PASS", "chain_sha256": "a" * 64},
        _vol_meta(n),
        decision_threshold=0.12,
        direction="less",
    )
    assert res_wide.n_rt_eligible_voxels == 0

    tight_one = _synthetic_fit(n, f_point=0.10, f_lo=0.02, f_hi=0.19)
    tight_one["upper"][0, 2] = 0.11
    tight_one["ci_width"] = tight_one["upper"] - tight_one["lower"]
    res_tight = export_slicer_rt_bundle(
        tmp_path / "tight_one",
        "02",
        tight_one,
        {"overall_status": "PASS", "chain_sha256": "a" * 64},
        _vol_meta(n),
        decision_threshold=0.12,
        direction="less",
    )
    assert res_tight.n_rt_eligible_voxels == 1

    # direction="greater" must also avoid fallback
    wide_gt = _synthetic_fit(n, f_point=0.20, f_lo=0.10, f_hi=0.25)
    res_wide_gt = export_slicer_rt_bundle(
        tmp_path / "wide_gt",
        "03",
        wide_gt,
        {"overall_status": "PASS", "chain_sha256": "a" * 64},
        _vol_meta(n),
        decision_threshold=0.15,
        direction="greater",
    )
    assert res_wide_gt.n_rt_eligible_voxels == 0

    # FAIL, ERROR, HALT, or missing status must emit 0 eligible voxels AND deny escalation in action plan
    clear = _synthetic_fit(n, f_point=0.06, f_lo=0.04, f_hi=0.08)
    for idx, chain in enumerate(
        (
            {"overall_status": "FAIL"},
            {"overall_status": "ERROR"},
            {"overall_status": "HALT"},
            {},
        )
    ):
        res_blocked = export_slicer_rt_bundle(
            tmp_path / f"blocked_{idx}",
            f"{10 + idx}",
            clear,
            chain,
            _vol_meta(n),
            decision_threshold=0.12,
            direction="less",
        )
        assert res_blocked.n_rt_eligible_voxels == 0
        plan = json.loads(res_blocked.paths["rt_action_plan"].read_text(encoding="utf-8"))
        assert plan["audit_gate"]["escalation_permitted"] is False
        assert plan["decision_rule"]["prescription_boost_gy"] == 2.0

    for idx, allowed_status in enumerate(("PASS", "WARN")):
        res_allowed = export_slicer_rt_bundle(
            tmp_path / f"allowed_{idx}",
            f"{30 + idx}",
            clear,
            {"overall_status": allowed_status, "chain_sha256": "a" * 64},
            _vol_meta(n),
            decision_threshold=0.12,
            direction="less",
        )
        assert res_allowed.n_rt_eligible_voxels == n
        plan = json.loads(res_allowed.paths["rt_action_plan"].read_text(encoding="utf-8"))
        assert plan["audit_gate"]["escalation_permitted"] is True
        assert plan["decision_rule"]["prescription_boost_gy"] == 2.5

    with pytest.raises(ValueError, match="direction"):
        export_slicer_rt_bundle(
            tmp_path / "bad_dir",
            "20",
            clear,
            {"overall_status": "PASS"},
            _vol_meta(n),
            direction="invalid",
        )


def test_verify_against_lock_and_suite_lock_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_path = REPO_ROOT / "audit-lock.json"
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))

    res_none = verify_against_lock(
        {"packages": [{"name": "ivimbench", "installed": False, "report_sha256": "tampered"}]},
        lock_path,
    )
    assert res_none["passed"] is False
    assert res_none["verified_installed_packages"] == 0
    assert any(m["reason"] == "no_installed_packages_verified" for m in res_none["mismatches"])

    res_empty = verify_against_lock({"packages": []}, {"packages": {}})
    assert res_empty["passed"] is False
    assert any(m["reason"] == "empty_lock_packages" for m in res_empty["mismatches"])

    with pytest.raises(AssertionError, match="No installed stages"):
        verify_suite_audit_lock({"chain_sha256": "0" * 64, "stages": []}, lock_path)

    ivim_ref = lock_data["packages"]["ivimbench"]
    valid_stage = {
        "installed": True,
        "package": "ivimbench",
        "attestation": {"report_sha256": ivim_ref["report_sha256"]},
    }
    with pytest.raises(AssertionError, match="chain_sha256 mismatch"):
        verify_suite_audit_lock({"chain_sha256": "0" * 64, "stages": [valid_stage]}, lock_path)

    # Matching recomputed chain succeeds
    ok = verify_suite_audit_lock(
        {"chain_sha256": compute_chain_sha256([valid_stage]), "stages": [valid_stage]},
        lock_path,
    )
    assert ok["verified"] is True

    # build_suite1_audit_chain resolves sextant_ivim.audit before sextant_core
    import importlib.machinery

    fake_pkg: Any = types.ModuleType("sextant_ivim")
    fake_pkg.__spec__ = importlib.machinery.ModuleSpec("sextant_ivim", None)
    fake_audit: Any = types.ModuleType("sextant_ivim.audit")
    fake_audit.__spec__ = importlib.machinery.ModuleSpec("sextant_ivim.audit", None)

    def _fake_run_audit(seed: int = 42) -> AuditReport:
        return AuditReport(
            package="sextant-ivim",
            version="1.2.0",
            suite=SUITE_I_NAME,
            stage_role="Stage 1",
            status="PASS",
            verdict="OK",
            metrics={},
            thresholds={},
            seed=int(seed),
            attestation=AuditAttestation(
                input_sha256="1" * 64,
                report_sha256="2" * 64,
                platform_fingerprint={"python": "3.12"},
            ),
        )

    fake_audit.run_audit = _fake_run_audit
    fake_pkg.audit = fake_audit
    monkeypatch.setitem(sys.modules, "sextant_ivim", fake_pkg)
    monkeypatch.setitem(sys.modules, "sextant_ivim.audit", fake_audit)
    monkeypatch.setitem(sys.modules, "sextant_core", None)
    monkeypatch.setitem(sys.modules, "sextant_core.audit", None)
    monkeypatch.setattr("ivimbench.audit.run_audit", _fake_run_audit)

    chain = build_suite1_audit_chain(seed=42)
    assert chain.stages[0]["package"] == "sextant-ivim"
    assert chain.stages[0]["installed"] is True
