"""Prediction engine for the app. It never trains: it loads the models pretrained by train_app_models.py
(app/app_data/pretrained/) and applies them.

A forecast from start month o for horizon h targets month o + h. Its inputs come from months o, o-1, o-2 (and the
same month a year before the target for the seasonal count), exactly as in forecast_ml_njdoh.features(), so a
forecast never uses information after the start month. Each pretrained model was fitted once on the training
years only (target months 2020-2023).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_data")
PRE = os.path.join(DATA, "pretrained")


def load_meta():
    return json.load(open(os.path.join(DATA, "models.json")))


def load_frame(meta):
    """Monthly frame with one row per month from the first weather month to 6 months past the last row."""
    raw = pd.read_csv(os.path.join(DATA, "monthly_data.csv"))
    raw["month"] = pd.PeriodIndex(raw["month"], freq="M")
    full = pd.period_range(raw.month.min(), raw.month.max() + max(meta["horizons"]), freq="M")
    df = pd.DataFrame({"month": full}).merge(raw, on="month", how="left").reset_index(drop=True)
    df["y"] = df["cases"].astype(float)
    df["ds"] = df["month"].dt.to_timestamp(how="start")
    return df


def features(df, h, experiment, meta):
    X = {}
    if experiment in ("counts_only", "both"):
        for L in (h, h + 1, h + 2):
            X[f"cases_L{L}"] = df["y"].shift(L)
        X[f"cases_mean_L{h}to{h + 2}"] = pd.concat([df["y"].shift(L) for L in (h, h + 1, h + 2)], axis=1).mean(
            axis=1, skipna=False)
        X[f"cases_L{meta['seasonal_lag']}"] = df["y"].shift(meta["seasonal_lag"])
    if experiment in ("weather_only", "both"):
        for v in meta["wx_vars"]:
            for L in (h, h + 1, h + 2):
                X[f"{v}_L{L}"] = df[v].shift(L)
    return pd.DataFrame(X, index=df.index)


def model_columns(model, experiment, X):
    if model == "prophet":
        return [] if experiment == "counts_only" else [c for c in X.columns if not c.startswith("cases_")]
    return list(X.columns)


def load_models(meta):
    """All pretrained models, keyed (model, h). Prophet models are stored as Prophet JSON."""
    out = {}
    for m, d in meta["models"].items():
        if m == "persistence":
            continue
        for h in d["horizons"]:
            if m == "prophet":
                from prophet.serialize import model_from_json
                with open(os.path.join(PRE, f"{m}_h{h}.json")) as f:
                    out[(m, int(h))] = model_from_json(f.read())
            else:
                out[(m, int(h))] = joblib.load(os.path.join(PRE, f"{m}_h{h}.joblib"))
    return out


def predict(model, obj, Xte, dste):
    if model == "prophet":
        import logging
        logging.getLogger("prophet").setLevel(logging.ERROR)
        te = pd.DataFrame({"ds": dste.values})
        for c in Xte.columns:
            te[c] = Xte[c].values
        return obj.predict(te)["yhat"].to_numpy()
    return obj.predict(Xte)


def forecast(df, meta, models, model, origin, h, run=True):
    """Forecast month origin + h with the pretrained model. Returns dict(value, target, reason, in_training, ok).
    With run=False only checks whether the forecast is possible."""
    origin = pd.Period(origin, freq="M")
    target = origin + h
    train_end = pd.Period(f"{meta['train_years'][1]}-12", freq="M")
    out = {"h": h, "target": str(target), "value": None, "reason": None, "experiment": None, "ok": False,
           "in_training": target <= train_end}
    pos = df.index[df.month == target]
    if not len(pos):
        out["reason"] = "outside the data range"
        return out
    t = pos[0]
    if model == "persistence":
        out["in_training"] = False                      # persistence has no training data
        v = df.loc[df.month == origin, "y"]
        if v.isna().all():
            out["reason"] = f"no reported count for {origin.strftime('%b %Y')}"
            return out
        out["ok"] = True
        out["value"] = float(v.iloc[0])
        return out
    e = meta["models"][model]["horizons"][str(h)]["experiment"]
    out["experiment"] = e
    if model == "prophet" and e != "weather_only" and pd.isna(df.loc[df.month == origin, "y"]).all():
        out["reason"] = f"needs the reported count for {origin.strftime('%b %Y')}, which is not available"
        return out
    X = features(df, h, e, meta)
    cols = model_columns(model, e, X)
    if cols and X.loc[[t], cols].isna().any(axis=None):
        miss = X.loc[t, cols][X.loc[t, cols].isna()].index
        out["reason"] = (f"needs reported counts up to {origin.strftime('%b %Y')}"
                         if any(c.startswith("cases_") for c in miss) else "a weather month it needs is incomplete")
        return out
    out["ok"] = True
    if not run:
        return out
    Xte = X.loc[[t], cols] if cols else pd.DataFrame(index=[t])
    v = float(predict(model, models[(model, h)], Xte, df.loc[[t], "ds"])[0])
    out["value"] = max(v, 0.0) if np.isfinite(v) else None
    return out
