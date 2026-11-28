# My Lab Submissions (IE-7374 MLOps)

Fork of [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps). Each lab is worked on in place, at the same path as the course repo, with my own modifications on top. Submit the lab folder link from the table below.

| Assignment | Lab | Status | Submission link | My modifications |
|------------|-----|--------|-----------------|------------------|
| Lab Assignment 1 | Github_Labs / Lab1 | Graded: full marks (feedback: submit lab folder links from the full course repo) | [Labs/Github_Labs/Lab1](https://github.com/isakshay007/MLOps/tree/main/Labs/Github_Labs/Lab1) | Banking & loan calculator with `loans.csv` dataset, 26 new pytest + 7 new unittest cases, fixed CI workflows running on Python 3.10–3.12 |
| Lab Assignment 2 | API_Labs / FastAPI_Labs | Submitted Oct 18, 2026 | [Labs/API_Labs/FastAPI_Labs](https://github.com/isakshay007/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs) | Wine dataset + Random Forest instead of Iris + Decision Tree; class name, confidence and probabilities in responses; `/model-info` and `/predict/batch`; input range validation; saved test metrics + 5-fold CV; 13 API tests; CI on Python 3.10–3.12 (passing) |
| Lab Assignment 3 | Docker_Labs / Lab1 | Ready to submit (CI passing) | [Labs/Docker_Labs/Lab1](https://github.com/isakshay007/MLOps/tree/main/Labs/Docker_Labs/Lab1) | Diabetes regression + Gradient Boosting Regressor instead of Iris + Random Forest; RMSE/MAE/R² vs a mean baseline + 5-fold CV saved to `metrics.json`; model kept on a mounted volume; `train` and `predict` modes; settings via env vars; multi-stage Dockerfile on `python:3.12-slim` (2.06 GB → 545 MB), non-root user, pinned packages, `.dockerignore`; 24 pytest tests in a build stage that blocks the image; CI builds, trains, predicts and pushes to GHCR |
| Lab Assignment 4 | Airflow_Labs / Lab_1 | Submitted Nov 15, 2026 | [Labs/Airflow_Labs/Lab_1](https://github.com/isakshay007/MLOps/tree/main/Labs/Airflow_Labs/Lab_1) | Palmer Penguins + Gaussian Mixture (k picked by BIC) instead of credit-card data + K-Means (elbow); ARI vs real species 0.96 vs K-Means 0.79; fixed bugs (saved the k=49 model, predicted on unscaled data); 9-task TaskFlow DAG with a data-quality gate, branch on a quality threshold, run params and retries; HTML report dashboard; no pickles in XCom; custom Airflow 3.3.2 image + LocalExecutor compose; 18 tests (incl. DAG integrity); CI runs the whole DAG |
| Lab Assignment 5 | ELK_Labs / ELK_Docker | Ready to submit | [Labs/ELK_Labs/ELK_Docker](https://github.com/isakshay007/MLOps/tree/main/Labs/ELK_Labs/ELK_Docker) | NYC Air Quality (the lab's unused CSV) + Gradient Boosting PM2.5 model instead of Iris/synthetic Logistic Regression; real drift detection (PSI + KS test) instead of simulated; critical alert + retraining (2017–2020 MAE 1.16 vs 2.77 frozen); structured JSON logs, index templates, idempotent ids; working Filebeat → Logstash; Kibana dashboard as code (3 Vega charts + tables); stack 7.16 → 9.5.3 with health checks; 29 pytest tests; CI starts the whole stack and checks it |

## Workflow per lab

1. Sync with the course repo: `git fetch upstream && git merge upstream/main`
2. Work inside the lab's own folder only, e.g. `Labs/<Category>/<LabN>/`
3. Make it different from the original (dataset, model, features, tests, dashboard) and list the changes in that lab's `README.md`
4. Any GitHub Actions workflow goes in `.github/workflows/` at the repo root, named after the lab (e.g. `lab1_banking_*.yml`, `fastapi_lab_wine_tests.yml`), with a `paths:` filter on the lab folder
5. Commit, push, and submit the folder link
