"""Regression tests for Round 1 S0/P0 audit fixes in IVIMBench."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ivimbench.audit import verify_suite_audit_lock
from ivimbench.io.clinical_bridge import _normalize_subject_id
from ivimbench.io.volumes import save_parameter_maps
from ivimbench.osipi import fetch_osipi_dro
from ivimbench.reporting.html_report import generate_volume_viewer_html
from ivimbench.suite_runner import verify_against_lock


def test_ib_02_verify_against_lock_fails_closed() -> None:
    report = {
        "packages": [
            {
                "name": "ivimbench",
                "installed": True,
                "report_sha256": None,
            }
        ]
    }
    lock = {
        "packages": {
            "ivimbench": {"report_sha256": None},
        }
    }
    res = verify_against_lock(report, lock)
    assert res["passed"] is False


def test_ib_02_verify_suite_audit_lock_rejects_null_sha(tmp_path: Path) -> None:
    chain_sha = hashlib.sha256(json.dumps([""], separators=(",", ":")).encode("utf-8")).hexdigest()
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "chain_sha256": chain_sha,
                "packages": {"ivimbench": {"report_sha256": None}},
            }
        ),
        encoding="utf-8",
    )
    chain = {
        "stages": [
            {
                "installed": True,
                "package": "ivimbench",
                "attestation": {"report_sha256": None},
            }
        ]
    }
    with pytest.raises(AssertionError, match="missing report_sha256"):
        verify_suite_audit_lock(chain, lock_path)


def test_ib_03_html_report_escapes_script_tag_xss(tmp_path: Path) -> None:
    shape = (2, 2, 2)
    zeros = np.zeros(shape, dtype=float)
    out = tmp_path / "viewer.html"
    generate_volume_viewer_html(
        volumes={
            "D_map": zeros,
            "Dstar_map": zeros,
            "f_map": zeros,
            "ci_width_map": zeros,
            "railed_mask": np.zeros(shape, dtype=bool),
        },
        out_path=out,
        subject_id="</script><script>alert(1)</script>",
    )
    html = out.read_text(encoding="utf-8")
    assert "</script><script>alert(1)</script>" not in html
    assert "\\u003c/script\\u003e" in html


def test_ib_03_normalize_subject_id_rejects_traversal() -> None:
    with pytest.raises(ValueError, match="Invalid subject_id"):
        _normalize_subject_id("../etc/passwd")
    assert _normalize_subject_id("sub-01") == "01"


def test_ib_04_save_parameter_maps_and_osipi_reject_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid prefix"):
        save_parameter_maps(
            tmp_path,
            {
                "point": np.zeros((1, 3)),
                "ci_width": np.zeros((1, 3)),
                "dstar_railed": np.zeros((1,), dtype=bool),
            },
            {
                "mask": np.ones((1, 1, 1), dtype=bool),
                "affine": np.eye(4),
            },
            prefix="../escape_",
        )

    with pytest.raises(ValueError, match="Invalid cache filename"):
        fetch_osipi_dro(
            url="https://example.com/x.zip",
            filename="../escape.zip",
            cache_dir=tmp_path,
            downloader=lambda u, p: p.write_bytes(b"x"),
            verify_md5=False,
        )
