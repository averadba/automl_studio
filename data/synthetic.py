"""Synthetic demonstration datasets (industry-agnostic, reproducible by seed).

Each generator produces realistic structure: mixed types, missing values, rare
categories, an identifier column, a date column and a planted leakage column
so profiling and leakage checks have something meaningful to surface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
import pandas as pd

from config.settings import ProblemType


@dataclass(frozen=True)
class DemoDataset:
    key: str
    name: str
    domain: str
    problem_type: str
    target: str
    positive_class: object
    description: str
    generator: Callable[..., pd.DataFrame]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _inject_missing(df: pd.DataFrame, rng: np.random.Generator, cols: Dict[str, float]) -> pd.DataFrame:
    for col, rate in cols.items():
        df.loc[rng.random(len(df)) < rate, col] = np.nan
    return df


def hr_attrition(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dept = rng.choice(["Sales", "Engineering", "Support", "Finance", "HR", "Legal"], n, p=[.3, .3, .2, .1, .07, .03])
    tenure = rng.gamma(2.0, 2.5, n).round(1)
    salary = (rng.lognormal(10.9, 0.35, n) * np.where(dept == "Engineering", 1.25, 1.0)).round(-2)
    satisfaction = rng.integers(1, 6, n)
    overtime = rng.choice(["Yes", "No"], n, p=[.3, .7])
    promos = rng.poisson(0.6, n)
    commute = rng.exponential(15, n).round(1)
    hire = pd.Timestamp("2026-01-01") - pd.to_timedelta((tenure * 365).astype(int), unit="D")
    logit = (-1.2 - 0.25 * tenure - 0.45 * (satisfaction - 3) + 1.1 * (overtime == "Yes")
             - 0.3 * promos + 0.02 * commute - 0.000008 * (salary - 55000) + rng.normal(0, .6, n))
    left = rng.random(n) < _sigmoid(logit)
    df = pd.DataFrame({
        "employee_id": [f"E{100000 + i}" for i in range(n)], "department": dept, "tenure_years": tenure,
        "annual_salary": salary, "job_satisfaction": satisfaction, "overtime": overtime,
        "promotions_last_5y": promos, "commute_minutes": commute, "hire_date": hire,
        # planted leakage: recorded only after the employee leaves
        "exit_interview_score": np.where(left, rng.integers(1, 6, n), np.nan),
        "attrition": np.where(left, "Yes", "No"),
    })
    return _inject_missing(df, rng, {"commute_minutes": .08, "job_satisfaction": .04})


def customer_churn(n: int = 5000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    plan = rng.choice(["Basic", "Standard", "Premium", "Enterprise"], n, p=[.45, .35, .17, .03])
    months = rng.integers(1, 72, n)
    monthly = np.select([plan == "Basic", plan == "Standard", plan == "Premium"], [20, 45, 80], 150) + rng.normal(0, 5, n)
    tickets = rng.poisson(1.2, n)
    region = rng.choice(["North", "South", "East", "West", "Islands"], n, p=[.3, .25, .25, .19, .01])
    usage = rng.gamma(3, 10, n)
    logit = -0.5 - 0.04 * months + 0.35 * tickets - 0.02 * usage + 0.4 * (plan == "Basic") + rng.normal(0, .5, n)
    churn = (rng.random(n) < _sigmoid(logit)).astype(int)
    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1), "plan": plan, "tenure_months": months,
        "monthly_charges": monthly.round(2), "total_charges": (monthly * months).round(2),
        "support_tickets": tickets, "region": region, "avg_weekly_usage_hours": usage.round(2),
        "signup_date": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 2000, n), unit="D"),
        "churned": churn,
    })
    return _inject_missing(df, rng, {"avg_weekly_usage_hours": .1, "region": .03})


def credit_default(n: int = 8000, seed: int = 11) -> pd.DataFrame:
    """Imbalanced binary classification (~8% positive)."""
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.8, 0.5, n)
    debt_ratio = rng.beta(2, 5, n)
    utilization = rng.beta(2, 3, n)
    late = rng.poisson(0.3, n)
    age = rng.integers(21, 75, n)
    purpose = rng.choice(["home", "auto", "education", "personal", "business"], n)
    logit = -3.2 + 2.2 * debt_ratio + 1.8 * utilization + 0.6 * late - 0.012 * (age - 40) - 0.3 * np.log(income / 50000)
    default = (rng.random(n) < _sigmoid(logit)).astype(int)
    df = pd.DataFrame({
        "application_id": [f"A{i:07d}" for i in range(n)], "annual_income": income.round(0), "age": age,
        "debt_to_income": debt_ratio.round(3), "credit_utilization": utilization.round(3),
        "late_payments_12m": late, "loan_purpose": purpose, "loan_amount": (income * rng.uniform(.1, .6, n)).round(-2),
        "default_flag": default,
    })
    return _inject_missing(df, rng, {"annual_income": .05})


def retail_sales(n: int = 6000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    store_type = rng.choice(["Mall", "Street", "Outlet", "Online"], n)
    size = rng.normal(1200, 300, n).clip(200)
    promo = rng.choice([0, 1], n, p=[.7, .3])
    price_index = rng.normal(1.0, 0.1, n)
    footfall = rng.gamma(5, 200, n)
    month = rng.integers(1, 13, n)
    season = 1 + 0.25 * np.sin((month - 3) / 12 * 2 * np.pi) + 0.3 * (month == 12)
    sales = (footfall * 2.1 * season * (1 + 0.35 * promo) / price_index + 0.8 * size
             + np.where(store_type == "Online", 900, 0) + rng.normal(0, 400, n))
    df = pd.DataFrame({
        "store_id": rng.integers(1, 120, n), "store_type": store_type, "store_size_sqm": size.round(0),
        "promotion_active": promo, "price_index": price_index.round(3), "footfall": footfall.round(0),
        "month": month, "week_start": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D"),
        "weekly_sales": sales.round(2).clip(0),
    })
    return _inject_missing(df, rng, {"footfall": .06})


def patient_segments(n: int = 4000, seed: int = 21) -> pd.DataFrame:
    """Multiclass: care pathway assignment."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 90, n)
    bmi = rng.normal(27, 5, n)
    visits = rng.poisson(3, n)
    chronic = rng.poisson(1.0, n)
    smoker = rng.choice(["never", "former", "current"], n, p=[.6, .25, .15])
    score = 0.03 * age + 0.08 * (bmi - 25) + 0.5 * chronic + 0.6 * (smoker == "current") + rng.normal(0, .7, n)
    pathway = np.select([score < 1.6, score < 2.8], ["routine", "monitoring"], "intensive")
    df = pd.DataFrame({"patient_ref": np.arange(n), "age": age, "bmi": bmi.round(1), "visits_last_year": visits,
                       "chronic_conditions": chronic, "smoking_status": smoker, "care_pathway": pathway})
    return _inject_missing(df, rng, {"bmi": .07})


DEMO_DATASETS: Dict[str, DemoDataset] = {d.key: d for d in [
    DemoDataset("hr_attrition", "Employee attrition", "Human resources", ProblemType.BINARY, "attrition", "Yes",
                "Predict which employees will leave. Contains a planted post-outcome leakage column.", hr_attrition),
    DemoDataset("customer_churn", "Customer churn", "Marketing", ProblemType.BINARY, "churned", 1,
                "Subscription churn with plan, usage and support signals.", customer_churn),
    DemoDataset("credit_default", "Credit default", "Finance", ProblemType.BINARY, "default_flag", 1,
                "Imbalanced loan default prediction (~8% positives).", credit_default),
    DemoDataset("retail_sales", "Weekly store sales", "Retail", ProblemType.REGRESSION, "weekly_sales", None,
                "Regression of weekly store revenue with seasonality and promotions.", retail_sales),
    DemoDataset("patient_segments", "Care pathway", "Healthcare", ProblemType.MULTICLASS, "care_pathway", None,
                "Multiclass assignment of synthetic patients to care pathways.", patient_segments),
]}


def load_demo(key: str, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
    ds = DEMO_DATASETS[key]
    kwargs = {}
    if n:
        kwargs["n"] = n
    if seed is not None:
        kwargs["seed"] = seed
    return ds.generator(**kwargs)
