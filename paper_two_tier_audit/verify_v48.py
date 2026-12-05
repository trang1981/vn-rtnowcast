"""Integrity and numerical checks for the clean V4.8 replication run."""
from __future__ import annotations

import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Third-party source files are not redistributed in the public release; they are
# re-downloaded by fetch_sources.py. A re-downloaded file whose bytes differ from the
# 30 Nov 2026 capture is reported as a new source version (warning), and the
# numerical assertions in verify_outputs() then decide whether results still match.
THIRD_PARTY = ("work_v47/repo/vn-rtnowcast-main/external/nso/reports/",
               "work_v47/repo/vn-rtnowcast-main/external/philly/",
               "work_v47/repo/vn-rtnowcast-main/data/monthly_market.csv")


def _third_party(rel: str) -> bool:
    return rel.replace("\\", "/").startswith(THIRD_PARTY)


def verify_inputs(root: Path) -> None:
    listed = (root/"INPUT_SHA256.txt").read_text(encoding="utf-8").splitlines()
    changed = []
    for line in listed:
        expected, rel = line.split("  ", 1)
        path = root/rel
        if not path.is_file():
            hint = " (run `python fetch_sources.py` first)" if _third_party(rel) else ""
            raise AssertionError(f"Static input missing: {rel}{hint}")
        if digest(path) != expected:
            if _third_party(rel):
                changed.append(rel)
                continue
            raise AssertionError(f"Static input changed: {rel}")
    if changed:
        print(f"WARNING: {len(changed)} re-downloaded third-party file(s) differ from the "
              "30 Nov 2026 capture and are treated as a new source version; see "
              "changed_sources.txt. Numerical checks follow.")
        (root/"changed_sources.txt").write_text("\n".join(changed)+"\n")
    source = root/"work_v47/analysis_release_audit/external/us_daily"
    provenance = json.loads((source/"source_provenance.json").read_text())
    for sid, info in provenance["series"].items():
        for kind in ("periods", "first"):
            assert digest(source/f"{sid}_{kind}.csv") == info[f"{kind}_csv_sha256"]
    expected_audit = json.loads((root/"expected/audit_summary.json").read_text())
    repo = root/"work_v47/repo/vn-rtnowcast-main"
    for rel, expected in expected_audit["inputs_sha256"].items():
        if _third_party("work_v47/repo/vn-rtnowcast-main/"+rel):
            continue  # already reported above
        assert digest(repo/rel) == expected, f"Original archive/US source changed: {rel}"
    print(f"PASS integrity: {len(listed)} packaged static files, six ALFRED CSVs, "
          "and all archived as-of audit inputs")


def compare(expected, actual, path: str) -> int:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert expected.keys() == actual.keys(), (path, expected.keys(), actual.keys())
        return sum(compare(v, actual[k], f"{path}.{k}") for k, v in expected.items())
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), path
        return sum(compare(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(expected, actual)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert isinstance(actual, (int, float)), path
        assert math.isclose(float(expected), float(actual), rel_tol=2e-7, abs_tol=2e-7), \
            (path, expected, actual)
        return 1
    assert expected == actual, (path, expected, actual)
    return 1


def output_json(root: Path, name: str) -> dict:
    return json.loads((root/"p1_p5_results"/name).read_text())


def verify_outputs(root: Path) -> None:
    checks = 0
    audit = root/"work_v47/analysis_release_audit"
    for name, output, selected in (
        ("audit_summary.json", audit/"results/audit_summary.json",
         ("late_source_injection_rejected", "Vietnam", "United_States", "timesfm_checkpoint_revision", "inputs_sha256")),
        ("extension_summary.json", audit/"extension_results/extension_summary.json",
         ("Vietnam", "United_States", "official_day_crosscheck", "source_hashes")),
    ):
        expected = json.loads((root/"expected"/name).read_text())
        actual = json.loads(output.read_text())
        for key in selected:
            checks += compare(expected[key], actual[key], f"{name}.{key}")

    for name in ("p1_p5_summary.json", "p5_public_source_second_pass_summary.json",
                 "p5_recovery_refit_summary.json", "p5_amended_18_protocol_summary.json",
                 "p5_amended_18_gate_summary.json"):
        expected = json.loads((root/"expected"/name).read_text())
        actual = output_json(root, name)
        checks += compare(expected, actual, name)

    frozen = pd.read_csv(root/"expected/V4.7_matched_forecasts.csv")
    fresh = pd.read_csv(root/"sources/V4.7_matched_forecasts.csv")
    pd.testing.assert_frame_equal(frozen, fresh, check_exact=False, rtol=2e-7, atol=2e-7)
    ledger = pd.read_csv(root/"p1_p5_results/p5_amended_18_ledger.csv")
    assert len(ledger) == 710 and ledger.value_first.notna().sum() == 558
    reviewed = pd.read_csv(root/"p1_p5_results/P5_18_confirmed_current_source.csv")
    assert len(reviewed) == 18 and reviewed.source_url.nunique() == 14
    events = pd.read_csv(root/"p1_p5_results/p5_amended_18_vn_publication_events.csv")
    forecasts = pd.read_csv(root/"p1_p5_results/p5_amended_18_gate_forecasts.csv")
    assert len(events) == 62 and len(forecasts) == 93

    paths = ["p5_amended_18_ledger.csv", "p5_amended_18_monthly.csv",
             "p5_amended_18_protocol_forecasts.csv", "p5_amended_18_gate_forecasts.csv"]
    expected_hashes = json.loads((root/"expected/p5_amended_18_sha256.json").read_text())
    actual_hashes = {name: digest(root/"p1_p5_results"/name) for name in paths}
    assert actual_hashes == expected_hashes, {
        name: {"frozen": expected_hashes[name], "rerun": actual_hashes[name]}
        for name in paths if actual_hashes[name] != expected_hashes[name]
    }
    (root/"p1_p5_results/p5_amended_18_sha256.json").write_text(
        json.dumps(actual_hashes, indent=2), encoding="utf-8")
    report = {"status": "PASS", "numeric_assertions": checks,
              "n_vietnam_forecasts": len(forecasts), "n_vietnam_report_events": len(events),
              "n_source_cells": len(ledger), "n_populated_cells": int(ledger.value_first.notna().sum()),
              "n_manually_inspected_recoveries": len(reviewed),
              "n_distinct_source_reports_for_recoveries": reviewed.source_url.nunique(),
              "source_frozen_output_sha256_match": True,
              "python": platform.python_version(), "numpy": np.__version__,
              "pandas": pd.__version__, "scipy": scipy.__version__,
              "scikit_learn": sklearn.__version__,
              "scope": "Raw Vietnam report cache and US ALFRED/Philadelphia rerun; pinned TimesFM predictions consumed as inputs."}
    (root/"replication_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PASS outputs: {checks} numerical/value checks and four exact generated SHA-256 hashes")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    verify_inputs(here)
    verify_outputs(here)
