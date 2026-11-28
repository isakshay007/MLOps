import json
from collections import Counter

import pytest

import monitor


@pytest.fixture(scope="module")
def events(tmp_path_factory):
    log = tmp_path_factory.mktemp("logs") / "ml_monitoring.log"
    monitor.run(log)
    return log, [json.loads(line) for line in log.read_text().splitlines()]


def test_every_line_is_a_json_event(events):
    _, evs = events
    assert len(evs) == 49
    for e in evs:
        assert {"@timestamp", "logged_at", "event", "run_id", "year"} <= set(e)
        assert e["@timestamp"] == f"{e['year']}-07-01T00:00:00Z"
    assert len({e["run_id"] for e in evs}) == 1


def test_event_counts(events):
    _, evs = events
    assert Counter(e["event"] for e in evs) == {
        "dataset_loaded": 1, "model_trained": 2, "drift_check": 18,
        "batch_evaluation": 18, "alert": 9, "run_finished": 1}


def test_one_critical_alert_triggers_retraining(events):
    _, evs = events
    critical = [e for e in evs if e["event"] == "alert" and e["severity"] == "critical"]
    assert [a["year"] for a in critical] == [2016]
    assert critical[0]["mae"] > critical[0]["mae_limit"]
    retrained = [e for e in evs if e["event"] == "model_trained" and e["model_version"] != "baseline"]
    assert retrained[0]["model_version"] == "retrained-2016"
    assert retrained[0]["train_years"] == [2014, 2015, 2016]


def test_retrained_model_beats_frozen_baseline(events):
    _, evs = events
    mae = {(e["year"], e["role"]): e["mae"] for e in evs if e["event"] == "batch_evaluation"}
    for year in range(2017, 2021):
        assert mae[(year, "production")] < mae[(year, "frozen baseline")]
    for year in range(2012, 2017):  # same model until the retrain
        assert mae[(year, "production")] == mae[(year, "frozen baseline")]


def test_drift_reference_moves_after_retraining(events):
    _, evs = events
    refs = {e["year"]: e["reference_years"] for e in evs if e["event"] == "drift_check"}
    assert refs[2016] == [2009, 2010, 2011]
    assert refs[2017] == [2014, 2015, 2016]


def test_each_run_starts_a_fresh_log(events):
    log, _ = events
    monitor.run(log)
    assert len(log.read_text().splitlines()) == 49


def test_alert_threshold_is_configurable(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "ALERT_MAE_FACTOR", 100.0)
    evs = monitor.run(tmp_path / "x.log")
    assert not [e for e in evs if e["event"] == "alert" and e["severity"] == "critical"]
    assert [e for e in evs if e["event"] == "model_trained"][-1]["model_version"] == "baseline"
