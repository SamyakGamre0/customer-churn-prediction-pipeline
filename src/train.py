"""Model training, hyperparameter tuning, evaluation, and export pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import load_and_preprocess_data

MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
RANDOM_STATE = 42


def get_model_configs() -> dict[str, dict[str, Any]]:
    """Define candidate classifiers and their GridSearchCV parameter grids."""
    return {
        "LogisticRegression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
        },
        "RandomForestClassifier": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [5, 10, None],
                "classifier__min_samples_split": [2, 10],
            },
        },
        "GradientBoostingClassifier": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
            },
        },
    }


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    cv_roc_auc: float,
    best_params: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute test-set classification metrics for a fitted pipeline."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    return {
        "Model": model_name,
        "CV ROC-AUC": cv_roc_auc,
        "Test ROC-AUC": roc_auc_score(y_test, y_prob),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "best_params": best_params,
        "pipeline": pipeline,
    }


def print_comparison_table(results: list[dict[str, Any]]) -> None:
    """Print a clean formatted comparison table of model evaluation metrics."""
    header = (
        f"{'Model':<28} | {'CV ROC-AUC':>10} | {'Test ROC-AUC':>12} | "
        f"{'Precision':>9} | {'Recall':>8} | {'F1-Score':>8}"
    )
    separator = "-" * len(header)

    print("\n" + separator)
    print("Model Evaluation Comparison (Test Set)")
    print(separator)
    print(header)
    print(separator)
    for row in results:
        print(
            f"{row['Model']:<28} | "
            f"{row['CV ROC-AUC']:>10.4f} | "
            f"{row['Test ROC-AUC']:>12.4f} | "
            f"{row['Precision']:>9.4f} | "
            f"{row['Recall']:>8.4f} | "
            f"{row['F1-Score']:>8.4f}"
        )
    print(separator + "\n")


def train_and_evaluate(
    model_output_path: Path = MODEL_OUTPUT_PATH,
) -> tuple[str, Pipeline, list[dict[str, Any]]]:
    """Train, tune with 5-fold CV (roc_auc), evaluate, and export the best pipeline."""
    X_train, X_test, y_train, y_test, preprocessor_pipeline = load_and_preprocess_data()
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_configs = get_model_configs()

    results: list[dict[str, Any]] = []

    for model_name, cfg in model_configs.items():
        full_pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor_pipeline)),
                ("classifier", cfg["estimator"]),
            ]
        )

        grid_search = GridSearchCV(
            estimator=full_pipeline,
            param_grid=cfg["param_grid"],
            scoring="roc_auc",
            cv=cv_strategy,
            n_jobs=1,
            refit=True,
        )
        grid_search.fit(X_train, y_train)

        metrics = evaluate_model(
            model_name=model_name,
            pipeline=grid_search.best_estimator_,
            cv_roc_auc=float(grid_search.best_score_),
            best_params=grid_search.best_params_,
            X_test=X_test,
            y_test=y_test,
        )
        results.append(metrics)
        print(f"[{model_name}] Best params: {grid_search.best_params_}")

    results.sort(key=lambda r: r["Test ROC-AUC"], reverse=True)
    print_comparison_table(results)

    best_result = results[0]
    best_model_name = str(best_result["Model"])
    best_pipeline: Pipeline = best_result["pipeline"]

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)

    print(
        f"Selected Best Model: {best_model_name} "
        f"(Test ROC-AUC = {best_result['Test ROC-AUC']:.4f})"
    )
    print(f"Saved bundled pipeline to: {model_output_path}")

    return best_model_name, best_pipeline, results


if __name__ == "__main__":
    train_and_evaluate()
