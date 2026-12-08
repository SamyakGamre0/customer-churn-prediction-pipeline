"""Synthetic Telco-style customer churn dataset generator."""

from __future__ import annotations

import string
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_N_SAMPLES = 1500
DEFAULT_RANDOM_SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "churn_data.csv"


def generate_customer_ids(n_samples: int, rng: np.random.Generator) -> list[str]:
    """Generate unique Telco-style customer IDs (e.g., '7590-VHVEG')."""
    letters = np.array(list(string.ascii_uppercase))
    ids: set[str] = set()
    ordered_ids: list[str] = []

    while len(ordered_ids) < n_samples:
        digits = f"{rng.integers(1000, 10000)}"
        suffix = "".join(rng.choice(letters, size=5))
        cid = f"{digits}-{suffix}"
        if cid not in ids:
            ids.add(cid)
            ordered_ids.append(cid)

    return ordered_ids


def generate_telco_churn_dataset(
    n_samples: int = DEFAULT_N_SAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a realistic synthetic Telco customer churn DataFrame."""
    rng = np.random.default_rng(seed)

    customer_ids = generate_customer_ids(n_samples, rng)

    # Contract type distribution similar to Telco Churn
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.22, 0.23],
    )

    # Tenure (1-72 months) correlated with contract length
    tenure = np.empty(n_samples, dtype=int)
    for idx, c in enumerate(contract):
        if c == "Month-to-month":
            val = int(rng.gamma(shape=1.6, scale=11.0)) + 1
        elif c == "One year":
            val = int(rng.normal(loc=40.0, scale=15.0))
        else:  # Two year
            val = int(rng.normal(loc=56.0, scale=13.0))
        tenure[idx] = int(np.clip(val, 1, 72))

    # Internet service distribution
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_samples,
        p=[0.34, 0.44, 0.22],
    )

    # TechSupport depends on having internet service and contract stability
    tech_support = np.empty(n_samples, dtype=object)
    for idx, (net, c) in enumerate(zip(internet_service, contract)):
        if net == "No":
            tech_support[idx] = "No internet service"
        else:
            p_yes = 0.55 if c == "Two year" else (0.42 if c == "One year" else 0.26)
            tech_support[idx] = "Yes" if rng.random() < p_yes else "No"

    # PaymentMethod correlated with contract type
    payment_methods = ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
    payment_method = np.empty(n_samples, dtype=object)
    for idx, c in enumerate(contract):
        if c == "Month-to-month":
            probs = [0.46, 0.22, 0.16, 0.16]
        elif c == "One year":
            probs = [0.22, 0.22, 0.28, 0.28]
        else:
            probs = [0.12, 0.22, 0.33, 0.33]
        payment_method[idx] = rng.choice(payment_methods, p=probs)

    # MonthlyCharges driven by InternetService and TechSupport
    monthly_charges = np.empty(n_samples, dtype=float)
    for idx, (net, ts) in enumerate(zip(internet_service, tech_support)):
        if net == "No":
            base = rng.uniform(18.5, 27.5)
        elif net == "DSL":
            base = rng.uniform(44.0, 74.0) + (6.0 if ts == "Yes" else 0.0)
        else:  # Fiber optic
            base = rng.uniform(69.0, 112.0) + (6.5 if ts == "Yes" else 0.0)
        monthly_charges[idx] = round(float(np.clip(base, 18.25, 118.75)), 2)

    # TotalCharges roughly tenure * MonthlyCharges with realistic billing noise
    noise = rng.normal(loc=0.0, scale=0.04, size=n_samples)
    total_charges_num = np.maximum(
        monthly_charges,
        np.round(tenure * monthly_charges * (1.0 + noise), 2),
    )

    # Logistic churn model to yield realistic feature relationships and ~26-28% churn
    log_odds = np.full(n_samples, -1.85, dtype=float)
    log_odds += np.where(contract == "Month-to-month", 1.35, 0.0)
    log_odds += np.where(contract == "One year", -0.25, 0.0)
    log_odds += np.where(contract == "Two year", -1.25, 0.0)
    log_odds += np.where(internet_service == "Fiber optic", 0.75, 0.0)
    log_odds += np.where(internet_service == "No", -0.75, 0.0)
    log_odds += np.where(tech_support == "No", 0.45, 0.0)
    log_odds += np.where(payment_method == "Electronic check", 0.45, 0.0)
    log_odds += -0.028 * tenure
    log_odds += 0.008 * (monthly_charges - 65.0)
    log_odds += rng.normal(0.0, 0.25, size=n_samples)

    churn_prob = 1.0 / (1.0 + np.exp(-log_odds))
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    # Convert TotalCharges to object to inject a few missing/blank values (~1.6%)
    total_charges: np.ndarray = total_charges_num.astype(object)
    low_tenure_idx = np.where(tenure == 1)[0]
    chosen_low = rng.choice(
        low_tenure_idx,
        size=min(10, len(low_tenure_idx)),
        replace=False,
    )
    remaining_pool = np.setdiff1d(np.arange(n_samples), chosen_low)
    chosen_random = rng.choice(remaining_pool, size=14, replace=False)
    messy_indices = np.concatenate([chosen_low, chosen_random])

    for i, idx in enumerate(messy_indices):
        if i % 3 == 0:
            total_charges[idx] = " "
        elif i % 3 == 1:
            total_charges[idx] = ""
        else:
            total_charges[idx] = np.nan

    return pd.DataFrame(
        {
            "customerID": customer_ids,
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Contract": contract,
            "PaymentMethod": payment_method,
            "InternetService": internet_service,
            "TechSupport": tech_support,
            "Churn": churn,
        }
    )


def main() -> None:
    """Generate the dataset and save it to data/churn_data.csv."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_telco_churn_dataset()
    df.to_csv(OUTPUT_PATH, index=False)

    churn_rate = (df["Churn"] == "Yes").mean() * 100
    missing_total = pd.to_numeric(df["TotalCharges"], errors="coerce").isna().sum()
    print(f"Saved {len(df)} records to {OUTPUT_PATH}")
    print(f"Churn rate: {churn_rate:.2f}% ({(df['Churn'] == 'Yes').sum()} / {len(df)})")
    print(f"Messy/missing TotalCharges entries: {missing_total}")


if __name__ == "__main__":
    main()

