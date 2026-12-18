"""Prepare an Etchant parser task from a pinned, read-only Git snapshot.

Run with Cascade's Python environment. No provider is contacted; the output
manifest is compatible with `cascade-cli eval`.
"""
import argparse
import io
import json
import subprocess
import tarfile
from pathlib import Path

import yaml

PROMPT = """Extend etchant/kicad/drc_report.py's summary parser to accept singular
and plural labels for DRC violation(s), unconnected pad(s), and Footprint error(s).
Accept arbitrary spaces/tabs between the words and between Found and the count.
Accept ordinary unsigned decimal counts and correctly grouped comma thousands
(1,234; 12,345,678), but ignore malformed groups such as 1,23 and signed counts.
Preserve the public API, category counts, and existing behavior. Do not change
tests or configuration. Read the parser and its tests before editing. Verify with
python3 -m pytest -q tests/test_drc_report.py tests/test_drc_summary_formats.py.
Only etchant/kicad/drc_report.py should need modification."""

REGRESSIONS = '''import pytest
from etchant.kicad.drc_report import parse_drc_text

@pytest.mark.parametrize("label,field", [
    ("DRC violation", "total_violations"), ("unconnected pad", "unconnected_pads"),
    ("Footprint error", "footprint_errors"),
])
@pytest.mark.parametrize("count,expected", [("1",1),("0",0),("1,234",1234),("12,345,678",12345678)])
def test_summary_formats(label, field, count, expected):
    spaced = label.replace(" ", "\\t  ")
    for suffix in ("", "s"):
        report = parse_drc_text(f"** Found\\t  {count}\\t{spaced}{suffix} **\\r\\n[clearance]: example\\r\\n")
        assert getattr(report, field) == expected
        assert report.violations_by_category == {"clearance":1}

@pytest.mark.parametrize("count", ["1,23", "12,34,567", "1,,234", "-1", "+2"])
def test_malformed_counts_are_ignored(count):
    assert parse_drc_text(f"** Found {count} DRC violations **").total_violations == 0
'''


def prepare(source, output, revision="HEAD"):
    source, output = Path(source).resolve(), Path(output).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "--verify", revision + "^{commit}"],
                                     cwd=source, text=True).strip()
    archive = subprocess.check_output(["git", "archive", commit], cwd=source)
    output.mkdir(parents=True, exist_ok=False)
    fixture = output / "fixture"
    fixture.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as handle:
        handle.extractall(fixture, filter="data")
    target = fixture / "etchant/kicad/drc_report.py"
    if not target.is_file():
        raise ValueError("The selected revision does not contain Etchant's DRC parser")
    (fixture / "tests/test_drc_summary_formats.py").write_text(REGRESSIONS)
    protected = [str(p.relative_to(fixture)) for p in sorted((fixture / "tests").rglob("*")) if p.is_file()]
    protected.append("pyproject.toml")
    manifest = {"tasks": [{"id": "etchant-drc-summary-formats", "fixture": "./fixture",
                          "prompt": PROMPT, "verify": [
                              "python3 -m pytest -q tests/test_drc_report.py tests/test_drc_summary_formats.py"],
                          "expected_files": ["etchant/kicad/drc_report.py"],
                          "protected_files": protected, "timeout": 180}]}
    (output / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    (output / "source.json").write_text(json.dumps({"source": str(source), "commit": commit}, indent=2))
    return output / "manifest.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    print(prepare(args.source, args.output, args.revision))
