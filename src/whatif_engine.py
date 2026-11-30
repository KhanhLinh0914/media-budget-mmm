"""Shared engine for the Streamlit what-if demo.

Uses the fitted media + competitor model from reports/model_results.json
(ridge, same settings as src/mmm.py). Bootstrap models are built once and reused
for any budget split the user chooses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from mmm import (
    BLOCK,
    HORIZON,
    N_BOOT,
    SPEND,
    TEST_FRAC,
    adstock,
    base_features,
    saturate,
)

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "tv_S": "TV",
    "ooh_S": "Out-of-home",
    "print_S": "Print",
    "facebook_S": "Facebook",
    "search_S": "Search",
}


def _load_bundle():
    df = pd.read_csv(ROOT / "data/processed/mmm_clean.csv", parse_dates=["date"])
    res = json.loads((ROOT / "reports/model_results.json").read_text(encoding="utf-8"))
    params = {k: tuple(v) for k, v in res["media_with_competitor"]["params_decay_scale"].items()}
    alpha = res["media_with_competitor"]["alpha"]
    n = len(df)
    n_train = int(n * (1 - TEST_FRAC))
    y = df["revenue"].values
    last = np.arange(n - HORIZON, n)
    by_ch = df.loc[last, SPEND].sum()
    budget = float(by_ch.sum())
    current = (by_ch / budget).to_dict()

    scales = {}
    for ch in SPEND:
        a = adstock(df[ch].values, params[ch][0])
        pos = a[:n_train][a[:n_train] > 0]
        scales[ch] = params[ch][1] * pos.mean()

    hist_max = {ch: float(df[ch].max()) for ch in SPEND}

    def design(spend: pd.DataFrame) -> pd.DataFrame:
        cols = {
            ch: saturate(adstock(spend[ch].values, params[ch][0]), scales[ch]) for ch in SPEND
        }
        return pd.concat([base_features(df, True, ()), pd.DataFrame(cols)], axis=1)

    X_actual = design(df[SPEND])

    def fit_one(idx: np.ndarray):
        Xs = X_actual.iloc[idx]
        mu = Xs.mean()
        sd = Xs.std().replace(0, 1)
        model = Ridge(alpha=alpha).fit((Xs - mu) / sd, y[idx])
        return mu, sd, model

    rng = np.random.default_rng(42)

    def block_sample():
        idx = []
        while len(idx) < n:
            start = int(rng.integers(0, n - BLOCK + 1))
            idx.extend(range(start, start + BLOCK))
        return np.array(idx[:n])

    point_model = fit_one(np.arange(n))
    boot_models = [fit_one(block_sample()) for _ in range(N_BOOT)]

    return {
        "df": df,
        "y": y,
        "last": last,
        "by_ch": by_ch,
        "budget": budget,
        "current": current,
        "hist_max": hist_max,
        "design": design,
        "point_model": point_model,
        "boot_models": boot_models,
        "metrics": {
            "no_media_test_mape": res["seasonality_competitor_no_media"]["test_mape"],
            "media_test_mape": res["media_with_competitor"]["test_mape"],
            "baseline_last_week": res["baseline_last_week_mape"],
        },
    }


def scenario_spend(bundle, shares: dict) -> pd.DataFrame:
    df = bundle["df"]
    last = bundle["last"]
    by_ch = bundle["by_ch"]
    budget = bundle["budget"]
    s = df[SPEND].copy()
    for ch in SPEND:
        s.loc[last, ch] = df.loc[last, ch] * (shares[ch] * budget / by_ch[ch])
    return s


def evaluate(bundle, shares: dict) -> dict:
    """Estimate 52-week revenue for a share dict that sums to 1."""
    last = bundle["last"]
    spend = scenario_spend(bundle, shares)
    X = bundle["design"](spend)
    X_last = X.iloc[last]

    def predict(mu, sd, model):
        return float(model.predict((X_last - mu) / sd).sum())

    mu0, sd0, m0 = bundle["point_model"]
    point = predict(mu0, sd0, m0)

    # Current split as the comparison baseline (same bootstrap models)
    X_cur = bundle["design"](scenario_spend(bundle, bundle["current"])).iloc[last]
    cur_point = float(m0.predict((X_cur - mu0) / sd0).sum())
    diffs = []
    for mu, sd, model in bundle["boot_models"]:
        scen = float(model.predict((X_last - mu) / sd).sum())
        base = float(model.predict((X_cur - mu) / sd).sum())
        diffs.append(scen - base)
    diffs = np.asarray(diffs)

    peak_ratio = {
        ch: float(spend.loc[last, ch].max() / bundle["hist_max"][ch]) for ch in SPEND
    }
    return {
        "estimated_52wk_revenue": point,
        "current_52wk_revenue": cur_point,
        "change": point - cur_point,
        "change_pct": (point - cur_point) / cur_point * 100,
        "boot_p05": float(np.percentile(diffs, 5)),
        "boot_p95": float(np.percentile(diffs, 95)),
        "share_boot_positive": float((diffs > 0).mean()),
        "peak_ratio": peak_ratio,
        "extrapolating": any(v > 1.0 + 1e-9 for v in peak_ratio.values()),
    }


def moved(current: dict, frm: str, to: list[str], frac: float) -> dict:
    sh = dict(current)
    amount = sh[frm] * frac
    sh[frm] -= amount
    for t in to:
        sh[t] += amount / len(to)
    return sh


def normalize(shares: dict) -> dict:
    total = sum(shares.values())
    if total <= 0:
        raise ValueError("shares must sum to a positive number")
    return {k: v / total for k, v in shares.items()}
