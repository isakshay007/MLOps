"""Static checks on the dashboard, index templates and pipeline configs (no running stack needed)."""
import json

import build_dashboard as bd
from conftest import LAB_DIR

OBJECTS = [json.loads(line) for line in (LAB_DIR / "kibana" / "dashboard.ndjson").read_text().splitlines()]


def test_committed_ndjson_matches_generator():
    # Fails if build_dashboard.py was changed without regenerating dashboard.ndjson
    assert OBJECTS == json.loads(json.dumps(bd.objects))


def test_all_references_resolve():
    ids = {(o["type"], o["id"]) for o in OBJECTS}
    for obj in OBJECTS:
        for ref in obj["references"]:
            assert (ref["type"], ref["id"]) in ids, f"{obj['id']} -> {ref}"


def test_dashboard_has_every_panel():
    dashboard = next(o for o in OBJECTS if o["type"] == "dashboard")
    panels = json.loads(dashboard["attributes"]["panelsJSON"])
    assert len(panels) == len(dashboard["references"]) == 6


def test_vega_charts_read_existing_indices_and_fields():
    templates = {p.stem: json.loads(p.read_text()) for p in (LAB_DIR / "elasticsearch" / "templates").glob("*.json")}
    for obj in OBJECTS:
        vis = json.loads(obj["attributes"].get("visState", "{}"))
        if vis.get("type") != "vega":
            continue
        spec = json.loads(vis["params"]["spec"])
        index = spec["data"]["url"]["index"]
        assert index in templates
        mapped = templates[index]["template"]["mappings"]["properties"]
        for field in spec["data"]["url"]["body"].get("_source", []):
            assert field in mapped, f"{obj['id']} reads unmapped field {field}"


def test_templates_map_metrics_as_numbers():
    props = json.loads((LAB_DIR / "elasticsearch" / "templates" / "ml-monitoring.json").read_text())["template"]["mappings"]["properties"]
    for field in ("mae", "rmse", "r2", "bias", "psi", "ks_statistic", "cv_mae"):
        assert props[field]["type"] == "float"
    assert props["@timestamp"]["type"] == "date"


def test_logstash_writes_to_templated_indices():
    conf = (LAB_DIR / "logstash" / "pipeline" / "logstash.conf").read_text()
    assert 'index => "ml-monitoring"' in conf and 'index => "air-quality"' in conf
    assert "port => 5044" in conf
    filebeat = (LAB_DIR / "filebeat" / "filebeat.yml").read_text()
    assert "logstash:5044" in filebeat
