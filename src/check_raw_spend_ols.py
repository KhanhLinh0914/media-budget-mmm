import warnings
import numpy as np, pandas as pd
import statsmodels.api as sma
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
df = pd.read_csv("data/processed/mmm_clean.csv", parse_dates=["date"])
SP = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
n = len(df); t = np.arange(n)
y = df.revenue.values


def adstock(x, d):
    out = np.zeros(len(x))
    for i in range(len(x)):
        out[i] = x[i] + (d * out[i - 1] if i > 0 else 0)
    return out


def mape(a, p):
    return float(np.mean(np.abs((a - p) / a)) * 100)


def basef(comp):
    c = {"trend": t / n}
    for k in (1, 2, 3):
        c[f"s{k}"] = np.sin(2 * np.pi * k * t / 52.18); c[f"c{k}"] = np.cos(2 * np.pi * k * t / 52.18)
    c["event1"] = df.event1.values; c["newsletter"] = df.newsletter.values; c["nf"] = df.newsletter_filled.values
    if comp:
        c["comp"] = df.competitor_sales_B.values
    return pd.DataFrame(c)


def media(kind, nTrain):
    cols = {}
    for ch in SP:
        x = df[ch].values
        if kind == "raw":
            cols[ch] = x
        else:
            a = adstock(x, 0.4)
            k = a[:nTrain][a[:nTrain] > 0].mean()
            cols[ch] = 1 - np.exp(-a / k)
    return pd.DataFrame(cols)


def design(kind, comp, nTrain):
    X = basef(comp)
    if kind != "none":
        X = pd.concat([X, media(kind, nTrain)], axis=1)
    return X


def fit_pred(X, tr, te, how):
    mu = X.iloc[tr].mean(); sd = X.iloc[tr].std().replace(0, 1)
    Z = (X - mu) / sd
    if how == "ols":
        Zc = sma.add_constant(Z, has_constant="add")
        beta = np.linalg.pinv(Zc.iloc[tr].values) @ y[tr]
        return Zc.iloc[te].values @ beta
    return Ridge(alpha=how).fit(Z.iloc[tr], y[tr]).predict(Z.iloc[te])


specs = [(k, c) for c in (False, True) for k in ("none", "raw", "trans")]
hows = ["ols", 1.0, 10.0]
print("model | single split 166/42 | rolling origin 13-wk windows (origins 104..195)")
for comp in (False, True):
    for kind in ("none", "raw", "trans"):
        for how in hows:
            nT = 166
            X = design(kind, comp, nT)
            single = mape(y[nT:], fit_pred(X, np.arange(nT), np.arange(nT, n), how))
            errs = []
            for o in range(104, n - 12, 13):
                Xo = design(kind, comp, o)
                te = np.arange(o, min(o + 13, n))
                errs.append(mape(y[te], fit_pred(Xo, np.arange(o), te, how)))
            print(f"comp={comp!s:5} media={kind:5} {str(how):5} | {single:6.2f} | {np.mean(errs):6.2f}  (median {np.median(errs):.2f}, n={len(errs)})")
