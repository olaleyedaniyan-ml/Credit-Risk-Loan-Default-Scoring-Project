# Credit Risk & Loan Default Scoring API

An end-to-end machine-learning portfolio project that trains and compares three classifiers, selects the best model by precision-recall AUC, tunes the decision threshold for F1, saves the complete preprocessing-and-model pipeline, and serves predictions through FastAPI.

> Educational portfolio project only. This API must not be used as the sole basis for real lending decisions.

## Project structure

```text
credit-risk-api/
├── app.py
├── train_model.py
├── requirements.txt
├── render.yaml
├── README.md
├── .gitignore
├── data/
│   └── loans_full_schema.csv       # local only
├── models/
│   └── credit_risk_model.joblib    # produced by training
└── sample_request.json
```

## Modelling workflow

1. Create the adverse-risk target from loan status.
2. Engineer income, DTI, utilisation, account-ratio, credit-history and public-record features.
3. Split the data with stratification.
4. Compare Logistic Regression, Random Forest and Extra Trees.
5. Choose the model with the highest hold-out PR-AUC.
6. Tune its prediction threshold for the best F1 score.
7. save the fitted scikit-learn pipeline, feature order and threshold with Joblib.

## Local setup

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install -r requirements.txt
```

Place `loans_full_schema.csv` inside `data/`, then train:

```bash
python train_model.py
```

Start the API:

```bash
uvicorn app:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

## Endpoints

- `GET /` basic service information
- `GET /healthz` health check
- `POST /predict` credit-risk prediction

Use `sample_request.json` as a Swagger request example. A prediction of `1` means the predicted probability is at or above the saved operating threshold. It is not a guarantee of default.

## Deploy on Render

1. Run training locally so `models/credit_risk_model.joblib` exists.
2. Push the project to a GitHub repository. Do not commit the raw CSV.
3. Create a Render Web Service from the repository, or let `render.yaml` configure it.
4. Build command: `pip install -r requirements.txt`.
5. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
6. After deployment, open your Render URL with `/docs` appended.

## Git commands

```bash
git init
git add .
git commit -m "Build credit risk prediction API"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

## Portfolio talking points

- Prevented leakage by excluding post-origination outcomes and lender-generated underwriting outputs.
- Used a single fitted pipeline so API preprocessing matches training preprocessing.
- Evaluated an imbalanced target with PR-AUC rather than accuracy alone.
- Stored the operating threshold alongside the model for reproducible predictions.
- Added strict request validation, automatic OpenAPI documentation and a health endpoint.

## Suggested screenshots

Add screenshots of model comparison results, confusion matrix, feature importance, Swagger `/docs`, and the live Render service.

## Limitations and responsible use

The model reflects the supplied dataset, target definition and 2018-based credit-history calculation. Before real-world use, assess data quality, drift, calibration, fairness, explainability, privacy, security and applicable lending rules. Do not include protected characteristics or use this demonstration as an automated credit-decision system.
