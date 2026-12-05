import json

from src import monitor


def test_identical_data_shows_no_drift(reference, reference_mae):
    summary = monitor.summarize(monitor.run_report(reference, reference), reference_mae)
    assert summary["drift_share"] == 0
    assert summary["drifted_columns"] == []
    assert abs(summary["mae_change"]) < 1e-6
    assert monitor.decide(summary)[0] == "OK"


def test_week_1_normal_traffic_is_ok(summaries):
    assert monitor.decide(summaries["week_1"]) == ("OK", [])


def test_week_2_unit_bug_hurts_the_model(summaries):
    s = summaries["week_2"]
    assert s["drifted_columns"] == ["MedInc"]  # only one feature moved...
    assert s["mae_change"] > 0.5  # ...but the model got much worse
    status, reasons = monitor.decide(s)
    assert status == "ALERT" and "MAE" in reasons[0]


def test_week_3_new_region_is_drift_alert(summaries):
    s = summaries["week_3"]
    assert {"Latitude", "Longitude"} <= set(s["drifted_columns"])
    status, reasons = monitor.decide(s)
    assert status == "ALERT" and any("drift" in r for r in reasons)


def test_drift_share_matches_drifted_columns(summaries):
    # Our per-column rule must agree with Evidently's own count.
    for s in summaries.values():
        assert s["drift_share"] == round(len(s["drifted_columns"]) / 8, 3)


def test_decide_thresholds():
    calm = {"drift_share": 0.125, "drifted_columns": ["MedInc"], "mae_change": 0.10}
    assert monitor.decide(calm)[0] == "OK"
    assert monitor.decide({**calm, "drift_share": 0.25})[0] == "ALERT"
    assert monitor.decide({**calm, "mae_change": 0.21})[0] == "ALERT"


def test_gate_passes_on_normal_week(project_on_disk):
    assert monitor.main(["--batch", "week_1", "--gate"]) == 0
    reports = project_on_disk / "reports"
    assert (reports / "week_1.html").stat().st_size > 10_000
    assert json.loads((reports / "week_1_summary.json").read_text())["status"] == "OK"


def test_gate_fails_on_bad_week(project_on_disk):
    assert monitor.main(["--batch", "week_2", "--gate"]) == 1
    assert monitor.main(["--batch", "week_2"]) == 0  # without --gate it only reports
