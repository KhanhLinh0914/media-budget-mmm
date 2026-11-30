"""Marketing mix model, macro-variable test and budget what-if, in one file.

Data: simulated weekly data (Robyn demo dataset). Results describe association, not causation.
Run from the project root:  python src/mmm.py

Sections
  1. Settings and helper functions (adstock, saturation, features)
  2. Load data and fetch macro series from the FRED API
  3. Fit and compare models on a time-based train/test split
  4. Test whether macro variables help (rule fixed in advance, see section 4)
  5. Budget what-if with bootstrap uncertainty
"""
import os
import json
import itertools
import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from sklearn.linear_model import Ridge

# ----------------------------------------------------------------------------
# 1. Settings and helper functions
# ----------------------------------------------------------------------------
SPEND = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
DECAYS = [0.0, 0.2, 0.4, 0.6, 0.8]
SCALES = [0.5, 1.0, 2.0, 4.0]  # saturation scale as a multiple of mean positive adstock
ALPHAS = [0.1, 1.0, 10.0]
TEST_FRAC = 0.2
N_FOLDS = 3
PERIOD = 52.18
K_FOURIER = 3
MACRO_CANDIDATES = {"UMCSENT": "consumer sentiment (US)", "UNRATE": "unemployment rate (US)"}
N_BOOT = 500
BLOCK = 8
HORIZON = 52


def adstock(x, decay):
    """Geometric carryover: part of last week's effect carries into this week."""
    out = np.zeros(len(x))
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + decay * carry
        out[i] = carry
    return out


def saturate(x, scale):
    """Diminishing returns: 1 - exp(-x / scale), between 0 and 1."""
    return 1.0 - np.exp(-x / scale)


def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)) * 100)


def base_features(df, with_competitor, macro=()):
    t = np.arange(len(df))
    cols = {"trend": t / len(df)}
    for k in range(1, K_FOURIER + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * t / PERIOD)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * t / PERIOD)
    for c in ["event1", "event2", "newsletter", "newsletter_filled"]:
        cols[c] = df[c].values
    if with_competitor:
        cols["competitor_sales_B"] = df["competitor_sales_B"].values
    for m in macro:
        cols[m] = df[m].values
    return pd.DataFrame(cols)


def media_features(df, params, n_train):
    """Adstock then saturation. Saturation scale uses training rows only."""
    cols = {}
    for ch in SPEND:
        decay, c = params[ch]
        a = adstock(df[ch].values, decay)
        pos = a[:n_train][a[:n_train] > 0]
        cols[ch] = saturate(a, c * pos.mean())
    return pd.DataFrame(cols)


def build_X(df, params, n_train, with_competitor, use_media=True, macro=()):
    X = base_features(df, with_competitor, macro)
    if use_media:
        X = pd.concat([X, media_features(df, params, n_train)], axis=1)
    return X


def fit_predict(X, y, tr_idx, te_idx, alpha):
    mu = X.iloc[tr_idx].mean()
    sd = X.iloc[tr_idx].std().replace(0, 1)
    Z = (X - mu) / sd
    m = Ridge(alpha=alpha).fit(Z.iloc[tr_idx], y[tr_idx])
    return m, Z, m.predict(Z.iloc[te_idx])


def cv_score(df, y, params, alpha, n_train, with_competitor, use_media=True, macro=()):
    """Expanding-window CV inside the training period only."""
    X = build_X(df, params, n_train, with_competitor, use_media, macro)
    fold = n_train // (N_FOLDS + 1)
    errs = []
    for f in range(1, N_FOLDS + 1):
        tr = np.arange(0, fold * f)
        te = np.arange(fold * f, fold * (f + 1))
        _, _, p = fit_predict(X, y, tr, te, alpha)
        errs.append(mape(y[te], p))
    return float(np.mean(errs))


def tune(df, y, n_train, with_competitor):
    """Coordinate search over adstock decay, saturation scale and ridge alpha."""
    params = {ch: (0.0, 1.0) for ch in SPEND}
    alpha = 1.0
    best = cv_score(df, y, params, alpha, n_train, with_competitor)
    for _ in range(3):
        for ch in SPEND:
            for d, c in itertools.product(DECAYS, SCALES):
                trial = dict(params)
                trial[ch] = (d, c)
                s = cv_score(df, y, trial, alpha, n_train, with_competitor)
                if s < best:
                    best, params = s, trial
        for a in ALPHAS:
            s = cv_score(df, y, params, a, n_train, with_competitor)
            if s < best:
                best, alpha = s, a
    return params, alpha, best


# ----------------------------------------------------------------------------
# 2. Load data and fetch macro series from the FRED API
# ----------------------------------------------------------------------------
def load_macro(dates, refresh=False):
    """Monthly FRED series, cached in data/raw. Each week gets the value of the PREVIOUS
    calendar month, so no week uses a number that was not yet published."""
    cache = "data/raw/fred_macro.csv"
    if refresh or not os.path.exists(cache):
        load_dotenv()
        key = os.getenv("FRED_API_KEY")
        if not key:
            raise SystemExit("No data/raw/fred_macro.csv and no FRED_API_KEY in .env")
        frames = []
        for s in MACRO_CANDIDATES:
            r = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params=dict(series_id=s, api_key=key, file_type="json",
                            observation_start="2015-01-01", observation_end="2019-12-31"),
                timeout=30)
            r.raise_for_status()
            obs = pd.DataFrame(r.json()["observations"])
            obs["value"] = pd.to_numeric(obs["value"], errors="coerce")
            frames.append(obs.set_index("date")["value"].rename(s))
        pd.concat(frames, axis=1).rename_axis("date").to_csv(cache)
    macro = pd.read_csv(cache, parse_dates=["date"]).set_index("date")
    prev_month = (dates.dt.to_period("M") - 1).dt.to_timestamp()
    return macro.reindex(prev_month.values).reset_index(drop=True)


def main():
    df = pd.read_csv("data/processed/mmm_clean.csv", parse_dates=["date"])
    macro = load_macro(df["date"])
    for c in macro.columns:
        df[c] = macro[c].values
    print("macro rows missing after join:", int(macro.isna().sum().sum()))

    y = df["revenue"].values
    n = len(df)
    n_train = int(n * (1 - TEST_FRAC))
    tr_idx, te_idx = np.arange(n_train), np.arange(n_train, n)
    print(f"train weeks: {n_train} ({df.date[0].date()} to {df.date[n_train-1].date()})")
    print(f"test weeks : {n - n_train} ({df.date[n_train].date()} to {df.date[n-1].date()})")

    # ------------------------------------------------------------------------
    # 3. Fit and compare models
    # ------------------------------------------------------------------------
    results = {
        "baseline_last_week_mape": mape(y[te_idx], y[te_idx - 1]),
        "baseline_same_week_last_year_mape": mape(y[te_idx], y[te_idx - 52]),
    }
    preds = {}
    fitted = {}
    for name, comp, media in [
        ("seasonality_only", False, False),
        ("seasonality_competitor_no_media", True, False),
        ("media_no_competitor", False, True),
        ("media_with_competitor", True, True),
    ]:
        if media:
            params, alpha, cv = tune(df, y, n_train, comp)
        else:
            params = {ch: (0.0, 1.0) for ch in SPEND}
            alpha = min(ALPHAS, key=lambda a: cv_score(df, y, params, a, n_train, comp, False))
            cv = cv_score(df, y, params, alpha, n_train, comp, False)
        X = build_X(df, params, n_train, comp, media)
        m, Z, p_te = fit_predict(X, y, tr_idx, te_idx, alpha)
        p_tr = m.predict(Z.iloc[tr_idx])
        r2 = 1 - np.sum((y[tr_idx] - p_tr) ** 2) / np.sum((y[tr_idx] - y[tr_idx].mean()) ** 2)
        results[name] = {
            "cv_mape_train": cv, "train_mape": mape(y[tr_idx], p_tr), "train_r2": float(r2),
            "test_mape": mape(y[te_idx], p_te), "alpha": alpha,
            "params_decay_scale": {k: list(v) for k, v in params.items()},
            "coef_standardised": dict(zip(X.columns, [float(c) for c in m.coef_])),
        }
        preds[name] = p_te
        fitted[name] = (params, alpha)
        print(f"\n{name}: CV MAPE {cv:.2f} | train MAPE {mape(y[tr_idx], p_tr):.2f} "
              f"| train R2 {r2:.3f} | TEST MAPE {mape(y[te_idx], p_te):.2f}")
    print("\nbaseline last week MAPE      :", round(results["baseline_last_week_mape"], 2))
    print("baseline same week last year :", round(results["baseline_same_week_last_year_mape"], 2))

    # ------------------------------------------------------------------------
    # 4. Do macro variables help?
    # Rule set before looking at results: one macro variable is added to the
    # media + competitor model only if it lowers the cross-validation MAPE on the
    # TRAINING weeks. Test MAPE is then reported for every candidate, for transparency,
    # but is not used to choose.
    # ------------------------------------------------------------------------
    params, alpha = fitted["media_with_competitor"]
    base_cv = results["media_with_competitor"]["cv_mape_train"]
    macro_rows = []
    chosen = None
    best_cv = base_cv
    print("\nMacro test (media + competitor model as the reference):")
    print(f"  reference: CV MAPE {base_cv:.2f} | test MAPE {results['media_with_competitor']['test_mape']:.2f}")
    for s, label in MACRO_CANDIDATES.items():
        a_best = min(ALPHAS, key=lambda a: cv_score(df, y, params, a, n_train, True, True, (s,)))
        cv = cv_score(df, y, params, a_best, n_train, True, True, (s,))
        X = build_X(df, params, n_train, True, True, (s,))
        _, _, p = fit_predict(X, y, tr_idx, te_idx, a_best)
        row = {"series": s, "label": label, "cv_mape_train": cv, "test_mape": mape(y[te_idx], p), "alpha": a_best}
        macro_rows.append(row)
        print(f"  + {s} ({label}): CV MAPE {cv:.2f} | test MAPE {row['test_mape']:.2f}")
        if cv < best_cv:
            best_cv, chosen = cv, (s, a_best)
    results["macro_test"] = macro_rows
    results["macro_chosen"] = chosen[0] if chosen else None
    print("  chosen by CV:", chosen[0] if chosen else "none (macro variables not added)")
    final_macro = (chosen[0],) if chosen else ()
    final_alpha = chosen[1] if chosen else alpha

    with open("reports/model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Figure: test period actual vs predicted
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(df.date[te_idx], y[te_idx], "k", label="actual")
    ax.plot(df.date[te_idx], y[te_idx - 1], color="grey", ls=":", label="baseline: last week")
    ax.plot(df.date[te_idx], preds["seasonality_only"], color="tab:blue", ls="--", label="seasonality only")
    ax.plot(df.date[te_idx], preds["seasonality_competitor_no_media"], color="tab:purple", ls="--", label="seasonality + competitor (no media)")
    ax.plot(df.date[te_idx], preds["media_no_competitor"], color="tab:green", label="with media (no competitor)")
    ax.plot(df.date[te_idx], preds["media_with_competitor"], color="tab:red", label="with media + competitor")
    ax.set_title("Test period: actual vs predicted weekly revenue (simulated data)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("reports/figures/05_test_predictions.png", dpi=120)

    # ------------------------------------------------------------------------
    # 5. Budget what-if
    # Same total budget over the last 52 weeks, new split across channels, same weekly
    # timing for each channel. Model refit on all weeks. Range from a block bootstrap.
    # ------------------------------------------------------------------------
    rng = np.random.default_rng(42)
    scales = {}
    for ch in SPEND:
        a = adstock(df[ch].values, params[ch][0])
        pos = a[:n_train][a[:n_train] > 0]
        scales[ch] = params[ch][1] * pos.mean()

    def design(spend):
        cols = {ch: saturate(adstock(spend[ch].values, params[ch][0]), scales[ch]) for ch in SPEND}
        return pd.concat([base_features(df, True, final_macro), pd.DataFrame(cols)], axis=1)

    X_actual = design(df[SPEND])
    last = np.arange(n - HORIZON, n)
    by_ch = df.loc[last, SPEND].sum()
    budget = by_ch.sum()

    def scenario_spend(shares):
        s = df[SPEND].copy()
        for ch in SPEND:
            s.loc[last, ch] = df.loc[last, ch] * (shares[ch] * budget / by_ch[ch])
        return s

    cur = (by_ch / budget).to_dict()

    def moved(frm, to, frac):
        sh = dict(cur)
        amount = sh[frm] * frac
        sh[frm] -= amount
        for t in to:
            sh[t] += amount / len(to)
        return sh

    scenarios = {
        "Current split": cur,
        "Move 50% of out-of-home to TV": moved("ooh_S", ["tv_S"], 0.5),
        "Move 50% of out-of-home to search": moved("ooh_S", ["search_S"], 0.5),
        "Move 50% of out-of-home to TV and search": moved("ooh_S", ["tv_S", "search_S"], 0.5),
        "Move 100% of out-of-home to TV and search": moved("ooh_S", ["tv_S", "search_S"], 1.0),
    }
    designs = {k: design(scenario_spend(v)) for k, v in scenarios.items()}

    print("\nWhat-if: macro variable in final model:", final_macro or "none")
    print("budget share now:", {k: round(v, 3) for k, v in cur.items()}, "| total:", round(float(budget)))
    for name, s in scenarios.items():
        sp = scenario_spend(s).loc[last]
        print(f"  {name}: max weekly spend / max ever seen ->",
              {ch: round(float(sp[ch].max() / df[ch].max()), 2) for ch in SPEND})

    def fit_and_predict(idx):
        Xs = X_actual.iloc[idx]
        mu, sd = Xs.mean(), Xs.std().replace(0, 1)
        m = Ridge(alpha=final_alpha).fit((Xs - mu) / sd, y[idx])
        return {k: m.predict((d.iloc[last] - mu) / sd).sum() for k, d in designs.items()}

    def block_sample():
        idx = []
        while len(idx) < n:
            start = rng.integers(0, n - BLOCK + 1)
            idx.extend(range(start, start + BLOCK))
        return np.array(idx[:n])

    point = fit_and_predict(np.arange(n))
    boot = {k: [] for k in scenarios}
    for _ in range(N_BOOT):
        p = fit_and_predict(block_sample())
        for k in scenarios:
            boot[k].append(p[k] - p["Current split"])

    rows = []
    for k in scenarios:
        b = np.array(boot[k])
        base = point["Current split"]
        rows.append({
            "scenario": k,
            "estimated_52wk_revenue": round(float(point[k])),
            "change_vs_current": round(float(point[k] - base)),
            "change_pct": round(float((point[k] - base) / base * 100), 2),
            "boot_p05": round(float(np.percentile(b, 5))),
            "boot_p95": round(float(np.percentile(b, 95))),
            "share_boot_positive": round(float((b > 0).mean()), 2),
        })
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print()
    print(out.to_string(index=False))
    out.to_csv("reports/whatif_results.csv", index=False)

    plot = out.iloc[1:]
    fig, ax = plt.subplots(figsize=(9, 4))
    yy = np.arange(len(plot))
    ax.barh(yy, plot["change_vs_current"], color="tab:blue")
    ax.errorbar(plot["change_vs_current"], yy,
                xerr=[plot["change_vs_current"] - plot["boot_p05"], plot["boot_p95"] - plot["change_vs_current"]],
                fmt="none", ecolor="black", capsize=4)
    ax.axvline(0, color="grey")
    ax.set_yticks(yy)
    ax.set_yticklabels(plot["scenario"], fontsize=8)
    ax.set_xlabel("Estimated change in 52-week revenue vs current split (bars: 5-95% bootstrap range)")
    ax.set_title("Budget what-if, same total budget (simulated data)")
    fig.tight_layout()
    fig.savefig("reports/figures/06_whatif.png", dpi=120)


if __name__ == "__main__":
    main()
