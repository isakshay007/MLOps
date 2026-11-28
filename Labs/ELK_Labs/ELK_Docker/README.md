# ELK Lab: Monitoring an Air Quality ML Model with Elasticsearch, Logstash and Kibana

[![ELK Lab - Air Quality ML Monitoring](https://github.com/isakshay007/MLOps/actions/workflows/elk_lab_air_quality.yml/badge.svg)](https://github.com/isakshay007/MLOps/actions/workflows/elk_lab_air_quality.yml)

Based on [ELK_Labs/ELK_Docker from raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps/tree/main/Labs/ELK_Labs/ELK_Docker).

A model predicts **PM2.5 pollution** in New York City neighbourhoods. As NYC's air got cleaner from 2009 to 2020, the data drifted away from what the model was trained on. This lab replays that history year by year. It measures the drift with real statistical tests and raises an alert when the model degrades, then retrains it. Every step is logged as a JSON event, shipped through **Filebeat → Logstash → Elasticsearch**, and shown on a **Kibana dashboard** that is created automatically when the stack starts.

![Kibana dashboard created by this lab](assets/kibana_dashboard.png)

---

## My modifications

| Area | Original lab | This version |
|---|---|---|
| **Dataset** | Iris (training script) and synthetic `make_classification` data (drift script). `Air_Quality.csv` was in the folder but **never used** | The lab's **NYC Air Quality** data: 42 neighbourhoods × summer/winter × 2009–2020 = 1,008 rows of NO₂ and PM2.5, plus all 16,122 raw rows indexed for exploration |
| **Model** | Logistic Regression on Iris, with random noise and random settings every 2 minutes (some setting combinations crash on current scikit-learn) | **Gradient Boosting regressor** predicting a neighbourhood's PM2.5 from its NO₂, season and borough. Trained once on 2009–2011, then retrained only when monitoring says so |
| **Drift detection** | **Simulated**: it randomly changed 5% of rows and logged that it "detected" drift | **Measured**: each year is compared with the current model's training data using the **Population Stability Index (PSI)** and a **two-sample Kolmogorov–Smirnov test**, labelled none / moderate / major |
| **Alerting and retraining** | None | **Critical alert** when drift is major **and** MAE > 2 × the model's cross-validated MAE, which triggers **retraining** on the last 3 years. A frozen baseline is kept to show the difference |
| **Logs** | Plain text, parsed with grok patterns. F1 and rates were stored as **strings**, the rates were logged as arrays the pattern couldn't read, and "statistical change" was cut to "statistical" | **Structured JSON events** with typed fields, so no grok is needed |
| **Elasticsearch fields** | Whatever Logstash guessed; numbers were text, so Kibana couldn't chart them | **Index templates** define every field type (floats, integers, keywords, dates) before data arrives |
| **Event time** | `@timestamp` was ingestion time | `@timestamp` is the year the data describes, so Kibana's time axis runs 2009–2020 |
| **Re-runs** | Every run duplicated all documents | Logstash uses **deterministic document ids** (fingerprints and CSV row ids), so re-running updates documents instead of duplicating them |
| **Log shipping** | `filebeat.yml` wasn't used by any service and pointed at TLS certificates and passwords that didn't exist | Working **Filebeat** service → Logstash `beats` input (port 5044) |
| **Dashboard** | None; you built charts by hand | **Dashboard as code**: `kibana/build_dashboard.py` generates the data views, 3 Vega charts, a notes panel and 2 tables. It's imported automatically on startup |
| **Stack** | Elasticsearch / Logstash / Kibana **7.16.2** (2021), `version: '3.6'`, ports 9300 and 9600 open to the network, no health checks, `restart: always` | **9.5.3**, health checks, one-time setup services, services started in dependency order, ports bound to `127.0.0.1`, deprecated Kibana settings replaced |
| **Metricbeat** | Monitored the stack and Docker (needs the Docker socket) | Removed, so everything fits in Docker's default **4 GB** |
| **Run time** | 20 + 10 minutes of `sleep` loops | Whole history replayed in about **10 seconds**; full stack up in under **3 minutes** |
| **Tests** | None | **29 pytest tests**: data shaping, PSI/KS maths, drift levels, model and alert behaviour, log format, dashboard references, templates and configs |
| **CI** | None | GitHub Actions runs the tests, then starts the **whole stack**. It checks document counts, field types, the 2016 alert, the dashboard and that re-runs don't duplicate |
| **README** | None in this folder | This file |

---

## How it works

```mermaid
flowchart LR
    CSV[(Air_Quality.csv)] --> ML[ml-pipeline<br/>monitor.py]
    ML -- JSON lines --> LOG[logs/ml_monitoring.log]
    LOG --> FB[Filebeat] -- beats :5044 --> LS[Logstash]
    CSV -- file input + csv filter --> LS
    LS -- ml-monitoring --> ES[(Elasticsearch)]
    LS -- air-quality --> ES
    ES --> KB[Kibana dashboard]
    SETUP1[es-setup<br/>index templates] -.-> ES
    SETUP2[kibana-setup<br/>dashboard import] -.-> KB
```

For each year from 2012 to 2020, `ml/monitor.py`:

1. compares that year's **NO₂** and **PM2.5** with the current model's training years: PSI and a KS test → `drift_check` events;
2. scores the **frozen baseline** and the **production** model on that year → `batch_evaluation` events (MAE, RMSE, R², bias);
3. if drift is **major** and the production MAE is above **2 × its cross-validated MAE** → a `critical` alert and a retrain on the last 3 years (`model_trained`). Major drift with an acceptable MAE gives a `warning`.

| Event | Key fields |
|---|---|
| `dataset_loaded` | rows, areas, first_year, last_year |
| `model_trained` | model_version, train_years, rows, cv_mae, params, reason |
| `drift_check` | feature, psi, ks_statistic, ks_pvalue, reference_mean, current_mean, mean_change_pct, drift_level, reference_years |
| `batch_evaluation` | model_version, role (frozen baseline / production), mae, rmse, r2, bias |
| `alert` | severity, drifted_features, mae, mae_limit, message |
| `run_finished` | events, final_model_version |

---

## Results

From a full run of the stack on Nov 28, 2026 (Docker 29.8, Elastic 9.5.3). CI repeats the same run.

### Pollution fell, and the data drifted

NYC's average PM2.5 dropped from about **11** µg/m³ (2009) to **6.5** (2020), and NO₂ from about **26** to **17** ppb ("Pollution trend" panel above). Compared with the 2009–2011 training data, drift was **major** for both features in every year from 2012:

| Year | NO₂ PSI | PM2.5 PSI | PM2.5 KS p-value | Drift |
|---|---|---|---|---|
| 2012 | 0.47 | 2.06 | 1.3e-17 | major |
| 2014 | 0.41 | 1.29 | 2.3e-06 | major |
| 2016 | 1.61 | 6.70 | 4.3e-45 | major |
| 2017* | 0.07 | 0.96 | 1.8e-03 | NO₂ none, PM2.5 major |
| 2020* | 0.30 | 4.26 | 1.2e-28 | major |

\* After the 2016 retrain, drift is measured against 2014–2016, so NO₂ drift drops back to "none" in 2017.

### The model degraded, the alert fired, and retraining fixed it

| Year | Frozen baseline MAE | Production MAE | What happened |
|---|---|---|---|
| 2012 | 1.12 | 1.12 (baseline) | warning: major drift, MAE within limit 1.93 |
| 2013 | 0.73 | 0.73 | warning |
| 2014 | 1.47 | 1.47 | warning |
| 2015 | 1.39 | 1.39 | warning |
| **2016** | **2.48** | **2.48** | **critical: MAE 2.48 > 1.93 → retrained on 2014–2016** |
| 2017 | 2.37 | **1.21** (retrained-2016) | warning |
| 2018 | 2.40 | **0.77** | warning |
| 2019 | 2.80 | **0.95** | warning |
| 2020 | 3.52 | **1.73** | warning |

Over 2017–2020 the retrained model's average error is **1.16** against **2.77** for the frozen baseline, **58% lower**. The frozen model over-predicts more each year (bias +3.5 in 2020), because it learned from dirtier air.

### End-to-end checks

| Check | Result |
|---|---|
| `pytest tests` | **29 passed** |
| `docker compose up -d --build` from an empty database | All services healthy, dashboard imported, in **168 s** |
| Documents in Elasticsearch | `ml-monitoring`: **49** events; `air-quality`: **16,122** rows (every CSV row) |
| Field types | `mae`, `psi`, `ks_statistic`... mapped as `float`; `@timestamp` 2011–2020 |
| `docker compose run --rm ml-pipeline` again | Still **49** documents (updated, not duplicated) |
| Kibana dashboard | All 6 panels render (screenshot above) |

---

## Folder structure

```
ELK_Docker/
├── ml/
│   ├── air_quality.py        # Data shaping, model, PSI/KS drift checks (new)
│   ├── monitor.py            # Replays 2012-2020, writes JSON events (replaces train_model.py and drift_detection.py)
│   ├── Dockerfile            # python:3.12-slim image for the ml-pipeline service (new)
│   ├── requirements.txt      # Pinned (new)
│   └── requirements-test.txt
├── logstash/pipeline/logstash.conf   # beats + CSV inputs, JSON/CSV parsing, idempotent ids (rewritten)
├── filebeat/filebeat.yml     # Ships logs/*.log to Logstash (rewritten; the old one was unused)
├── elasticsearch/templates/  # Index templates with field types (new)
├── kibana/
│   ├── build_dashboard.py    # Dashboard as code (new)
│   └── dashboard.ndjson      # Generated saved objects, imported at startup (new)
├── setup/                    # es-setup.sh and kibana-setup.sh, run by one-shot services (new)
├── logstash_ingest_data/Air_Quality.csv   # From the course (now actually used)
├── tests/                    # 29 pytest tests (new)
├── assets/kibana_dashboard.png
├── docker-compose.yml        # Rewritten for 9.5.3
└── README.md                 # (new)
```

The CI workflow is at the repository root in [`.github/workflows/elk_lab_air_quality.yml`](../../../.github/workflows/elk_lab_air_quality.yml).

---

## Running the lab

You need Docker with at least 4 GB of memory.

```bash
git clone https://github.com/isakshay007/MLOps.git
cd MLOps/Labs/ELK_Labs/ELK_Docker

docker compose up -d --build
```

After about 3 minutes, `docker compose logs kibana-setup` prints `Dashboard ready`. Open
**http://localhost:5601/app/dashboards#/view/air-quality-ml-monitoring**. There's no login, because security is off for this local lab.

```bash
docker compose run --rm ml-pipeline                          # replay the history again
docker compose run --rm -e ALERT_MAE_FACTOR=3 ml-pipeline    # stricter or looser alert threshold
curl "localhost:9200/ml-monitoring/_search?q=severity:critical&pretty"   # query the events directly
```

Change the dashboard by editing `kibana/build_dashboard.py`, then:

```bash
python kibana/build_dashboard.py && docker compose up kibana-setup
```

Run the tests without Docker:

```bash
pip install -r ml/requirements.txt -r ml/requirements-test.txt
pytest -v tests
```

Stop with `docker compose down` (add `-v` to also delete the Elasticsearch data).
