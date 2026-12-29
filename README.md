# ChurnGuard — Telco Customer Churn Prediction

An end-to-end machine learning project that estimates customer churn risk from telecom customer attributes. A scikit-learn logistic regression pipeline is served through a FastAPI REST API and a Streamlit dashboard.

**Stack:** Python · Pandas · NumPy · scikit-learn · FastAPI · Streamlit · Joblib

## What it does

- Predicts churn probability and a binary churn label for individual customers.
- Scores multiple customers from a CSV file.
- Highlights model features that increase or decrease the predicted risk.
- Provides an interactive dashboard and API health check.

## Model performance

The following results are recorded in [artifacts/metrics.json](artifacts/metrics.json), using an 80/20 stratified train/test split (random state 42):

| Metric | Reported test result |
| --- | ---: |
| ROC-AUC | 0.842 |
| Accuracy | 80.55% |
| F1-score (churn class) | 0.604 |
| Precision (churn class) | 0.657 |
| Recall (churn class) | 0.559 |

Confusion matrix (1,409 test records):

| Actual / Predicted | No churn | Churn |
| --- | ---: | ---: |
| No churn | 926 | 109 |
| Churn | 165 | 209 |

These are repository-reported results, not independently reproduced. Improving recall and fitting all preprocessing on the training split only are important next steps before treating these results as a reliable benchmark.

## System overview

```text
Telco CSV → preprocessing + logistic regression → saved model
                                                      ↓
Customer inputs / batch CSV → FastAPI → probability + label + factors
                                 ↑
                         Streamlit dashboard
```

## Run locally

### 1. Clone and install dependencies

```bash
git clone https://github.com/Ziad-Shrife/churnguard-telco.git
cd churnguard-telco
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install pandas numpy scikit-learn joblib fastapi uvicorn python-multipart streamlit requests
```

### 2. Train or restore the model

Obtain the Telco Customer Churn dataset separately and save it as `data/telco.csv`. The dataset is not included in the repository. To train the model and generate local artifacts:

```bash
python ml/train.py
```

### 3. Start the API

```bash
uvicorn backend.main:app --reload --port 8000
```

Interactive API docs: http://localhost:8000/docs

### 4. Start the dashboard in a second terminal

Activate the same virtual environment and run:

```bash
streamlit run frontend/app.py
```

Open http://localhost:8501.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Service status |
| POST | `/predict` | Predict one customer from JSON |
| POST | `/batch_predict_csv` | Score customers from an uploaded CSV |

Example request payloads: [single.json](sample_requests/single.json) and [batch.csv](sample_requests/batch.csv).

## Demo

### Single-customer prediction dashboard

![ChurnGuard dashboard](https://github.com/user-attachments/assets/9162b3b8-36db-4d61-8890-af6da6756f7c)

### Batch CSV scoring

![Batch prediction](https://github.com/user-attachments/assets/d79624bf-8eb6-48dd-887b-62474a3a8e5c)

## Project structure

```text
backend/          FastAPI inference service
frontend/         Streamlit application
ml/               Model training pipeline
artifacts/        Saved model and reported metrics
sample_requests/  Example inference inputs
data/             Local dataset location
```

## Next steps

- Evaluate class imbalance and threshold selection against recall, precision and business costs.
- Refactor preprocessing to avoid train/test leakage and reproduce metrics.
- Add request schema validation, dependency pinning, automated tests and CI.
- Add Docker packaging and model monitoring before considering production deployment.

This is a portfolio prototype for learning and demonstrating an end-to-end ML workflow, not a production churn decision system.
