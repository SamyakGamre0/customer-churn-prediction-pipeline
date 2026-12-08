# Customer Churn Prediction Service

An end-to-end machine learning pipeline and production-ready REST API for predicting customer churn risk using **Scikit-Learn** and **FastAPI**.

---

## Objective & Business Context

Customer churn—the rate at which subscribers cancel or fail to renew their service—directly erodes recurring revenue and increases customer acquisition costs. For subscription-based telecom and SaaS businesses, retaining an existing customer is significantly more cost-effective than acquiring a new one.

By scoring active accounts with calibrated churn probabilities and assigning actionable risk tiers (`High Risk`, `Medium Risk`, `Low Risk`), retention and customer success teams can:
- Proactively target high-risk subscribers with tailored contract incentives or technical support outreach before cancellation occurs.
- Prioritize retention budgets toward accounts with the highest likelihood of churn and highest monthly spend.
- Continuously evaluate and retrain models via a reproducible Scikit-Learn pipeline decoupled from serving logic.

---

## Project Structure

```text
customer-churn-prediction-pipeline/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI REST service (/health, /predict, /docs)
├── data/
│   └── churn_data.csv       # Generated synthetic Telco churn dataset (1,500 rows)
├── models/
│   └── best_model.joblib    # Serialized best Scikit-Learn Pipeline
├── src/
│   ├── __init__.py
│   ├── preprocessing.py     # Data cleaning, feature engineering, ColumnTransformer
│   └── train.py             # 5-fold GridSearchCV training, evaluation, and export
├── generate_data.py         # Synthetic Telco-style dataset generator
├── test_api.py              # End-to-end FastAPI endpoint verification script
├── requirements.txt         # Locked Python dependencies
├── .gitignore
└── README.md
```

---

## Key Features & Data Pipeline

### 1. Synthetic Dataset Generation (`generate_data.py`)
- Generates **1,500** reproducible Telco-style customer records (`seed=42`) saved to `data/churn_data.csv` with a realistic **27.73%** churn rate (`416` churned / `1,084` retained).
- Models realistic feature relationships across `tenure` (1–72 months), `MonthlyCharges`, `TotalCharges`, `Contract`, `PaymentMethod`, `InternetService`, and `TechSupport`.
- Injects **24** messy `TotalCharges` entries (blank strings, `" "` whitespace strings, and `NaN` values) to simulate real-world data quality issues.

### 2. Data Cleaning & Leakage-Safe Splitting (`src/preprocessing.py`)
- Drops non-predictive identifier `customerID` and converts `Churn` (`Yes`/`No`) to binary (`1`/`0`).
- Strips whitespace/empty strings in `TotalCharges`, coerces to numeric (`NaN` on invalid/blank), and applies a **stratified 80/20 train-test split** (`1,200` train / `300` test) *before* computing median imputation statistics so test-set values never leak into training.

### 3. Engineered Features
- `tenure_group`: Bins customer tenure into `'0-12m'`, `'13-24m'`, `'25-48m'`, and `'>48m'`.
- `avg_monthly_spend`: Computes `TotalCharges / (tenure + 1)` to capture normalized historical spend without division-by-zero errors.
- `is_month_to_month`: Binary indicator (`1` if `Contract == 'Month-to-month'`, else `0`).

### 4. Preprocessing Pipeline
Combines numeric and categorical transformations in a Scikit-Learn `ColumnTransformer` (producing **22** transformed features):
- **Numerical** (`tenure`, `MonthlyCharges`, `TotalCharges`, `avg_monthly_spend`, `is_month_to_month`): `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical** (`Contract`, `PaymentMethod`, `InternetService`, `TechSupport`, `tenure_group`): `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

---

## Model Comparison & Evaluation

All candidate classifiers were wrapped in a Scikit-Learn `Pipeline` (`preprocessor` + `classifier`) and tuned using **5-fold Stratified `GridSearchCV`** optimizing for **ROC-AUC**. Results on the held-out stratified test set (`300` samples):

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1-Score | Best Tuned Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Logistic Regression** *(Selected)* | 0.8426 | **0.8599** | 0.7167 | 0.5181 | 0.6014 | `C=0.01`, `solver='lbfgs'` |
| Random Forest Classifier | 0.8440 | 0.8570 | 0.6750 | 0.6506 | 0.6626 | `n_estimators=100`, `max_depth=5`, `min_samples_split=10` |
| Gradient Boosting Classifier | 0.8293 | 0.8462 | 0.6712 | 0.5904 | 0.6282 | `n_estimators=100`, `max_depth=3`, `learning_rate=0.05` |

The winning pipeline (`LogisticRegression`, Test ROC-AUC = **0.8599**) is bundled with the fitted `ColumnTransformer` and exported to `models/best_model.joblib`.

---

## API Specification

Interactive Swagger UI documentation is available at `http://127.0.0.1:8000/docs` when the server is running.

### `GET /health`
Returns service health and confirms whether the serialized model pipeline is loaded.

**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### `POST /predict`
Enriches raw customer attributes with engineered features (`tenure_group`, `avg_monthly_spend`, `is_month_to_month`) and returns churn prediction, calibrated probability, and risk tier.

- **Risk Segment Rules:**
  - `High Risk`: `churn_probability >= 0.7`
  - `Medium Risk`: `0.3 <= churn_probability < 0.7`
  - `Low Risk`: `churn_probability < 0.3`

**Sample Request Payload (`CustomerInput`):**
```json
{
  "tenure": 6,
  "MonthlyCharges": 89.50,
  "TotalCharges": 537.00,
  "Contract": "Month-to-month",
  "PaymentMethod": "Electronic check",
  "InternetService": "Fiber optic",
  "TechSupport": "No"
}
```

**Sample Response (`200 OK`):**
```json
{
  "churn_prediction": 1,
  "churn_probability": 0.6286,
  "risk_segment": "Medium Risk"
}
```

---

## Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(If using a virtual environment, activate `.venv` first, e.g., `.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS/Linux.)*

### 2. Generate Data & Train the Model *(Optional — artifacts already included)*
```bash
python generate_data.py
python src/preprocessing.py
python src/train.py
```

### 3. Run the FastAPI Server
```bash
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/docs` in your browser to explore and test endpoints interactively.

### 4. Run API Integration Tests
In a separate terminal while the server is running:
```bash
python test_api.py
```
