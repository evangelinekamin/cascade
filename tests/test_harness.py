import json
from dataclasses import replace

from cascade.harness import compare_reports, run_harness_benchmark, summarize_run
from cascade.providers.usage import Usage


def test_offline_harness_report_is_ordered_and_error_free():
    report = run_harness_benchmark(
        repeats=1,
        calls_per_repeat=3,
        delay_seconds=0,
    )

    assert report.results_ordered is True
    assert report.tool_errors == 0
    assert report.schema_bytes > 0
    assert report.serial_seconds >= 0
    assert report.parallel_seconds >= 0


def test_run_metrics_normalize_usage_and_tool_health():
    metrics = summarize_run(
        [
            {"output": '{"result":"ok"}'},
            {"output": '{"error":"bad args"}'},
            {"output": "[already read above: a.py]"},
        ],
        Usage(input=10, output=4, cache_read=30, cache_write=10, cost=0.02),
        1.25,
    )

    assert metrics.tool_calls == 3
    assert metrics.tool_errors == 1
    assert metrics.duplicate_reads == 1
    assert metrics.cache_ratio == 0.6
    assert metrics.cost == 0.02


def test_report_comparison_uses_signed_percent_changes():
    """Direction of change, pinned rather than measured.

    compare_reports is pure, so this needs a current and a baseline that differ
    in a known direction -- not a live benchmark. Deriving the baseline from a
    real measurement made the test flaky under load: with delay_seconds=0 the
    machine can report a speedup of 0, the baseline clamps to 0.001, and the
    assertion inverts through no fault of the code under test.
    """
    measured = run_harness_benchmark(repeats=1, calls_per_repeat=2, delay_seconds=0)
    report = replace(measured, parallel_seconds=2.0, speedup=4.0)
    baseline = report.to_dict()
    baseline["parallel_seconds"] = 4.0  # the baseline was slower...
    baseline["speedup"] = 2.0  # ...and less parallel

    deltas = compare_reports(report, json.loads(json.dumps(baseline)))

    assert deltas["parallel_seconds_pct"] == -50.0
    assert deltas["speedup_pct"] == 100.0
