"""
Replays NYC air quality data year by year as if a deployed PM2.5 model were seeing it live,
and writes one JSON object per line to logs/ml_monitoring.log for Filebeat to ship to ELK.

For every year after the training window it:
  1. checks NO2 and PM2.5 drift against the production model's training data (PSI + KS test),
  2. evaluates the frozen baseline model and the current production model,
  3. raises an alert when drift is major AND the production model's MAE has grown past
     ALERT_MAE_FACTOR x its cross-validated MAE, and then
  4. retrains the production model on the latest RETRAIN_WINDOW years.

`@timestamp` is the date the data describes (1 July of each year), so Kibana's time axis
shows 2009-2020; `logged_at` is when the event was actually written.

    python ml/monitor.py [--log-file logs/ml_monitoring.log] [--delay 0.2]
"""
import argparse
import datetime
import json
import os
import sys
import time
import uuid
from pathlib import Path

import air_quality as aq

BASELINE_YEARS = [2009, 2010, 2011]
RETRAIN_WINDOW = 3
ALERT_MAE_FACTOR = float(os.environ.get("ALERT_MAE_FACTOR", "2.0"))
DEFAULT_LOG = Path(__file__).resolve().parent.parent / "logs" / "ml_monitoring.log"


class EventLog:
    """Appends JSON events to the log file (one per line) and keeps them for the summary."""

    def __init__(self, path, run_id, delay):
        self.path, self.run_id, self.delay = Path(path), run_id, delay
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Start a fresh file each run; Filebeat sees a new file and ships it from the start
        self.path.unlink(missing_ok=True)
        self.events = []

    def emit(self, event, year, **fields):
        record = {
            "@timestamp": f"{year}-07-01T00:00:00Z",
            "logged_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "run_id": self.run_id,
            "year": year,
            **fields,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        self.events.append(record)
        time.sleep(self.delay)  # spread events out a little so the stream looks live
        return record


def run(log_path=DEFAULT_LOG, delay=0.0, csv_path=aq.RAW_CSV):
    table = aq.load_table(csv_path)
    log = EventLog(log_path, run_id=uuid.uuid4().hex[:8], delay=delay)
    years = [int(y) for y in sorted(table["year"].unique())]
    log.emit("dataset_loaded", BASELINE_YEARS[-1], rows=len(table), areas=int(table["area_id"].nunique()),
             first_year=int(years[0]), last_year=int(years[-1]), source=Path(csv_path).name)

    baseline, info = aq.train(table, BASELINE_YEARS)
    log.emit("model_trained", BASELINE_YEARS[-1], model_version="baseline", reason="initial training",
             model="GradientBoostingRegressor", params=aq.MODEL_PARAMS, **info)
    production, production_info, production_version = baseline, info, "baseline"

    for year in [y for y in years if y > BASELINE_YEARS[-1]]:
        batch = table[table["year"] == year]
        reference = table[table["year"].isin(production_info["train_years"])]

        drifts = [aq.check_drift(reference, batch, f) for f in aq.DRIFT_FEATURES]
        for d in drifts:
            log.emit("drift_check", int(year), reference_years=production_info["train_years"],
                     model_version=production_version, **d)

        log.emit("batch_evaluation", int(year), model_version="baseline", role="frozen baseline",
                 **aq.evaluate(baseline, batch))
        result = aq.evaluate(production, batch)
        log.emit("batch_evaluation", int(year), model_version=production_version, role="production", **result)

        major = [d["feature"] for d in drifts if d["drift_level"] == "major"]
        mae_limit = round(ALERT_MAE_FACTOR * production_info["cv_mae"], 3)
        if major and result["mae"] > mae_limit:
            log.emit("alert", int(year), severity="critical", model_version=production_version,
                     drifted_features=major, mae=result["mae"], mae_limit=mae_limit,
                     message=f"Major drift in {', '.join(major)} and MAE {result['mae']} > {mae_limit}: retraining")
            window = [y for y in years if year - RETRAIN_WINDOW < y <= year]
            production, production_info = aq.train(table, window)
            production_version = f"retrained-{year}"
            log.emit("model_trained", int(year), model_version=production_version,
                     reason=f"alert in {year}", model="GradientBoostingRegressor",
                     params=aq.MODEL_PARAMS, **production_info)
        elif major:
            log.emit("alert", int(year), severity="warning", model_version=production_version,
                     drifted_features=major, mae=result["mae"], mae_limit=mae_limit,
                     message=f"Major drift in {', '.join(major)}, but MAE {result['mae']} is within {mae_limit}")
    log.emit("run_finished", int(years[-1]), events=len(log.events) + 1, final_model_version=production_version)
    return log.events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--log-file", default=os.environ.get("LOG_FILE", DEFAULT_LOG))
    parser.add_argument("--delay", type=float, default=float(os.environ.get("EVENT_DELAY", "0")),
                        help="Seconds to wait between events")
    args = parser.parse_args(argv)

    events = run(args.log_file, args.delay)
    evals = [e for e in events if e["event"] == "batch_evaluation"]
    for e in evals:
        if e["role"] == "production":
            base = next(b for b in evals if b["year"] == e["year"] and b["role"] == "frozen baseline")
            print(f"{e['year']}: baseline MAE {base['mae']:.2f} | production ({e['model_version']}) MAE {e['mae']:.2f}")
    alerts = [e for e in events if e["event"] == "alert"]
    print(f"{len(events)} events written to {args.log_file}; "
          f"{sum(a['severity'] == 'critical' for a in alerts)} critical / "
          f"{sum(a['severity'] == 'warning' for a in alerts)} warning alerts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
