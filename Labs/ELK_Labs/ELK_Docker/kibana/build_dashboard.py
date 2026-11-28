"""
Builds kibana/dashboard.ndjson: the data views, visualizations, saved searches and dashboard
that setup/kibana-setup.sh imports into Kibana. The dashboard is defined here as code, so it
is versioned and reviewable instead of being clicked together by hand.

    python kibana/build_dashboard.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "dashboard.ndjson"
DASHBOARD_ID = "air-quality-ml-monitoring"
ML_VIEW, AQ_VIEW = "ml-monitoring-view", "air-quality-view"


def data_view(obj_id, title, name, plain_numbers=(), small_numbers=()):
    """`plain_numbers` show without a thousands separator (2016, not 2,016); `small_numbers`
    keep 6 decimals so tiny p-values don't round to 0."""
    formats = {f: {"id": "number", "params": {"pattern": "0"}} for f in plain_numbers}
    formats.update({f: {"id": "number", "params": {"pattern": "0.[000000]"}} for f in small_numbers})
    return {"type": "index-pattern", "id": obj_id,
            "attributes": {"title": title, "name": name, "timeFieldName": "@timestamp",
                           "fieldFormatMap": json.dumps(formats)}, "references": []}


def vega(obj_id, title, spec):
    """A Vega-Lite visualization; `spec` is a dict and its data comes straight from Elasticsearch."""
    vis_state = {"title": title, "type": "vega", "aggs": [],
                 "params": {"spec": json.dumps(spec, indent=2)}}
    return {"type": "visualization", "id": obj_id,
            "attributes": {"title": title, "visState": json.dumps(vis_state), "uiStateJSON": "{}",
                           "description": "", "kibanaSavedObjectMeta": {"searchSourceJSON": "{}"}},
            "references": []}


def markdown(obj_id, title, text):
    vis_state = {"title": title, "type": "markdown", "aggs": [],
                 "params": {"markdown": text, "fontSize": 12, "openLinksInNewTab": False}}
    return {"type": "visualization", "id": obj_id,
            "attributes": {"title": title, "visState": json.dumps(vis_state), "uiStateJSON": "{}",
                           "description": "", "kibanaSavedObjectMeta": {"searchSourceJSON": "{}"}},
            "references": []}


def saved_search(obj_id, title, query, columns, sort_field="year"):
    search_source = {"query": {"query": query, "language": "kuery"}, "filter": [],
                     "indexRefName": "kibanaSavedObjectMeta.searchSourceJSON.index"}
    return {"type": "search", "id": obj_id,
            "attributes": {"title": title, "columns": columns, "sort": [[sort_field, "asc"]],
                           "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(search_source)}},
            "references": [{"name": "kibanaSavedObjectMeta.searchSourceJSON.index",
                            "type": "index-pattern", "id": ML_VIEW}]}


def es_hits(index, query, fields, size=500):
    """Vega data block that reads raw documents (hits) from an index."""
    return {"url": {"index": index, "body": {"size": size, "query": query, "_source": fields}},
            "format": {"property": "hits.hits"}}


def from_source(*fields):
    return [{"calculate": f"datum._source['{f}']", "as": f} for f in fields]


VEGA_LITE = "https://vega.github.io/schema/vega-lite/v5.json"
YEAR_AXIS = {"field": "year", "type": "ordinal", "title": "Year"}

mae_chart = {
    "$schema": VEGA_LITE,
    "title": "Model error (MAE, µg/m³) per year",
    "data": es_hits("ml-monitoring", {"term": {"event": "batch_evaluation"}}, ["year", "mae", "role", "model_version"]),
    "transform": from_source("year", "mae", "role", "model_version"),
    "layer": [
        {"mark": {"type": "line", "point": True, "strokeWidth": 2},
         "encoding": {"x": YEAR_AXIS, "y": {"field": "mae", "type": "quantitative", "title": "MAE"},
                      "color": {"field": "role", "type": "nominal", "title": "Model",
                                "scale": {"domain": ["frozen baseline", "production"], "range": ["#e7664c", "#54b399"]}},
                      "tooltip": [{"field": "year"}, {"field": "model_version", "title": "version"},
                                  {"field": "mae", "title": "MAE"}]}},
    ],
}

drift_chart = {
    "$schema": VEGA_LITE,
    "title": "Drift (PSI) vs the production model's training data",
    "data": es_hits("ml-monitoring", {"term": {"event": "drift_check"}},
                    ["year", "feature", "psi", "ks_pvalue", "drift_level"]),
    "transform": from_source("year", "feature", "psi", "ks_pvalue", "drift_level"),
    "layer": [
        {"mark": {"type": "line", "point": True, "strokeWidth": 2},
         "encoding": {"x": YEAR_AXIS,
                      "y": {"field": "psi", "type": "quantitative", "title": "PSI (log scale)",
                            "scale": {"type": "log"}, "axis": {"values": [0.05, 0.1, 0.25, 0.5, 1, 2, 5], "grid": False}},
                      "color": {"field": "feature", "type": "nominal", "title": "Feature",
                                "scale": {"domain": ["no2", "pm25"], "range": ["#d6bf57", "#6092c0"]}},
                      "tooltip": [{"field": "year"}, {"field": "feature"}, {"field": "psi"},
                                  {"field": "ks_pvalue", "title": "KS p-value"}, {"field": "drift_level"}]}},
        {"data": {"values": [{"y": 0.1, "label": "moderate (0.1)"}, {"y": 0.25, "label": "major (0.25)"}]},
         "mark": {"type": "rule", "strokeDash": [6, 4], "color": "#888"},
         "encoding": {"y": {"field": "y", "type": "quantitative"}}},
    ],
}

pollution_chart = {
    "$schema": VEGA_LITE,
    "title": "NYC average PM2.5 and NO2 by year (42 neighbourhoods, raw data)",
    "data": {
        "url": {"index": "air-quality", "body": {
            "size": 0,
            "query": {"bool": {"filter": [
                {"term": {"geo_type": "UHF42"}},
                {"terms": {"name": ["Fine Particulate Matter (PM2.5)", "Nitrogen Dioxide (NO2)"]}},
                {"prefix": {"time_period": "Annual Average"}}]}},
            # Group by the period name ("Annual Average 2009"): the CSV's start dates for annual
            # averages are inconsistent (1 Dec of the year before for early years, 1 Jan later)
            "aggs": {"pollutant": {"terms": {"field": "name"}, "aggs": {
                "years": {"terms": {"field": "time_period", "size": 30},
                          "aggs": {"avg_value": {"avg": {"field": "value"}}}}}}}}},
        "format": {"property": "aggregations.pollutant.buckets"},
    },
    "transform": [
        {"flatten": ["years.buckets"], "as": ["bucket"]},
        {"calculate": "datum.key == 'Fine Particulate Matter (PM2.5)' ? 'PM2.5 (µg/m³)' : 'NO2 (ppb)'", "as": "pollutant"},
        {"calculate": "toNumber(slice(datum.bucket.key, -4))", "as": "year"},
        {"calculate": "datum.bucket.avg_value.value", "as": "average"},
        {"filter": "datum.average != null"},
    ],
    "mark": {"type": "line", "point": True, "strokeWidth": 2},
    "encoding": {"x": YEAR_AXIS, "y": {"field": "average", "type": "quantitative", "title": "Average level"},
                 "color": {"field": "pollutant", "type": "nominal", "title": "Pollutant",
                           "scale": {"domain": ["NO2 (ppb)", "PM2.5 (µg/m³)"], "range": ["#d6bf57", "#6092c0"]}},
                 "tooltip": [{"field": "pollutant"}, {"field": "year"},
                             {"field": "average", "format": ".2f"}]},
}

INTRO = """### NYC air quality: ML model monitoring

A **Gradient Boosting** model predicts a neighbourhood's **PM2.5** from its **NO2**, season and borough.
It was trained on **2009-2011** and each later year is replayed as a new batch:

* **Drift** is measured against the current model's training data with **PSI** and a **KS test**
  (PSI ≥ 0.25 = major).
* When drift is major **and** the model's MAE is above 2 × its cross-validated MAE, a **critical alert**
  fires and the model is **retrained** on the last 3 years.
* The frozen baseline is kept to show what would have happened without retraining.

Data: NYC Environment & Health Data Portal (`logstash_ingest_data/Air_Quality.csv`)."""

objects = [
    data_view(ML_VIEW, "ml-monitoring", "ML monitoring events", plain_numbers=["year", "train_years", "reference_years"],
              small_numbers=["ks_pvalue"]),
    data_view(AQ_VIEW, "air-quality", "NYC air quality (raw)"),
    markdown("intro", "About this dashboard", INTRO),
    vega("mae-by-year", "Model error per year", mae_chart),
    vega("drift-by-year", "Drift per year", drift_chart),
    vega("pollution-by-year", "Pollution trend", pollution_chart),
    saved_search("alerts", "Critical alerts and model training", "event:model_trained or severity:critical",
                 ["year", "event", "severity", "model_version", "message", "train_years"]),
    saved_search("drift-checks", "Drift checks", "event:drift_check",
                 ["year", "feature", "psi", "ks_pvalue", "mean_change_pct", "drift_level", "reference_years"]),
]

# (object id, panel type, x, y, w, h) on Kibana's 48-column grid
LAYOUT = [
    ("intro", "visualization", 0, 0, 16, 15),
    ("mae-by-year", "visualization", 16, 0, 32, 15),
    ("drift-by-year", "visualization", 0, 15, 24, 15),
    ("pollution-by-year", "visualization", 24, 15, 24, 15),
    ("alerts", "search", 0, 30, 48, 14),
    ("drift-checks", "search", 0, 44, 48, 14),
]
panels, references = [], []
for i, (obj_id, kind, x, y, w, h) in enumerate(LAYOUT):
    panels.append({"type": kind, "panelIndex": str(i), "gridData": {"x": x, "y": y, "w": w, "h": h, "i": str(i)},
                   "embeddableConfig": {}, "panelRefName": f"panel_{i}"})
    references.append({"name": f"panel_{i}", "type": kind, "id": obj_id})

objects.append({
    "type": "dashboard", "id": DASHBOARD_ID,
    "attributes": {
        "title": "Air Quality ML Monitoring",
        "description": "PM2.5 model error, data drift, alerts and retraining for NYC air quality 2009-2020",
        "panelsJSON": json.dumps(panels),
        "optionsJSON": json.dumps({"useMargins": True, "hidePanelTitles": False}),
        "timeRestore": True, "timeFrom": "2008-01-01T00:00:00.000Z", "timeTo": "2021-12-31T00:00:00.000Z",
        "refreshInterval": {"pause": True, "value": 0},
        "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps({"query": {"query": "", "language": "kuery"}, "filter": []})},
    },
    "references": references,
})

if __name__ == "__main__":
    OUT.write_text("".join(json.dumps(o) + "\n" for o in objects))
    print(f"Wrote {len(objects)} saved objects to {OUT}")
