#!/usr/bin/env python3
"""
PawPulse shareability model — training script.

HONESTY NOTE: every row is SYNTHETIC. No Petfinder (or any platform) data was
scraped or used. The generative formula below encodes *assumptions* (evening
posts travel further, close-ups help rescue stories, ...), so the metrics
measure how well the model recovers those assumptions under noise — they are
NOT evidence about real-world pet-post performance. Real validation requires
consented shelter post data, which is the stated next step.

Usage:
    python train_model.py              # train on synthetic.csv, export model.json + metrics.json, sync index.html
    python train_model.py --generate   # regenerate synthetic.csv first (seed 42, 2000 rows)

Requires: scikit-learn, pandas, numpy  (see requirements.txt)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 42

FEATURES = [
    "log10_followers", "is_dog", "emotion_touching", "emotion_rescue",
    "evening_peak", "lunch_peak", "closeup", "caption_opt", "video_opt",
    "closeup_x_rescue", "funny_x_short",
]


def generate_synthetic(n=2000, seed=SEED):
    """Synthetic posts. Assumptions are documented in the Notebook/writeup."""
    rng = np.random.default_rng(seed)
    followers = np.round(rng.lognormal(mean=8.0, sigma=1.1, size=n)).clip(50, 200_000).astype(int)
    pet_type = rng.choice(["cat", "dog"], size=n, p=[0.55, 0.45])
    emotion = rng.choice(["funny", "touching", "rescue"], size=n, p=[0.4, 0.3, 0.3])
    posting_hour = rng.integers(6, 24, size=n)
    closeup = rng.integers(0, 2, size=n)
    caption_words = rng.integers(3, 41, size=n)
    video_seconds = rng.integers(5, 61, size=n)
    shelter_food_days = rng.integers(1, 15, size=n)  # routing only, NOT a shareability feature

    df = pd.DataFrame({
        "followers": followers, "pet_type": pet_type, "emotion": emotion,
        "posting_hour": posting_hour, "closeup": closeup,
        "caption_words": caption_words, "video_seconds": video_seconds,
        "shelter_food_days": shelter_food_days,
    })
    X = featurize(df)
    # Ground-truth (assumed) effects + Gaussian noise sigma=5, clipped to [3, 98]
    truth = (
        2.0
        + 6.5 * X["log10_followers"]
        + 3.0 * X["is_dog"]
        + 5.0 * X["emotion_touching"]
        + 9.0 * X["emotion_rescue"]
        + 10.0 * X["evening_peak"]
        + 4.0 * X["lunch_peak"]
        + 8.0 * X["closeup"]
        + 6.0 * X["caption_opt"]
        + 5.0 * X["video_opt"]
        + 5.0 * X["closeup_x_rescue"]
        + 6.0 * X["funny_x_short"]
    )
    df["shareability"] = (truth + rng.normal(0, 5, size=n)).clip(3, 98).round(1)
    return df


def featurize(df):
    """Single source of truth for feature engineering. index.html mirrors this exactly."""
    hour = df["posting_hour"].astype(float)
    video = df["video_seconds"].astype(float)
    rescue = (df["emotion"] == "rescue").astype(float)
    funny = (df["emotion"] == "funny").astype(float)
    return pd.DataFrame({
        "log10_followers": np.log10(df["followers"].astype(float) + 10),
        "is_dog": (df["pet_type"] == "dog").astype(float),
        "emotion_touching": (df["emotion"] == "touching").astype(float),
        "emotion_rescue": rescue,
        "evening_peak": np.exp(-0.5 * ((hour - 19.5) / 2.5) ** 2),
        "lunch_peak": np.exp(-0.5 * ((hour - 12.5) / 1.8) ** 2),
        "closeup": df["closeup"].astype(float),
        "caption_opt": np.exp(-0.5 * ((df["caption_words"].astype(float) - 14) / 8) ** 2),
        "video_opt": np.exp(-0.5 * ((video - 18) / 10) ** 2),
        "closeup_x_rescue": df["closeup"].astype(float) * rescue,
        "funny_x_short": funny * np.maximum(0, (20 - video) / 20),
    })[FEATURES]


def metrics(y_true, y_pred):
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="regenerate synthetic.csv")
    args = ap.parse_args()

    csv_path = HERE / "synthetic.csv"
    if args.generate or not csv_path.exists():
        df = generate_synthetic()
        df.to_csv(csv_path, index=False)
        print(f"generated {csv_path.name}: {len(df)} rows (SYNTHETIC, seed={SEED})")
    else:
        df = pd.read_csv(csv_path)
        print(f"loaded {csv_path.name}: {len(df)} rows (SYNTHETIC)")

    X, y = featurize(df), df["shareability"].astype(float)
    X_tr, X_te, y_tr, y_te, df_tr, df_te = train_test_split(
        X, y, df, test_size=0.2, random_state=SEED)

    models = {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=SEED),
    }
    cv = KFold(5, shuffle=True, random_state=SEED)
    results = {}
    fitted = {}
    for name, model in models.items():
        cv_mae = -cross_val_score(model, X_tr, y_tr, cv=cv,
                                  scoring="neg_mean_absolute_error")
        model.fit(X_tr, y_tr)
        fitted[name] = model
        results[name] = {
            "cv_mae_mean": round(float(cv_mae.mean()), 3),
            "cv_mae_std": round(float(cv_mae.std()), 3),
            "test": metrics(y_te, model.predict(X_te)),
        }
        print(name, results[name])

    # Final model = Ridge refit on ALL data. Chosen over GBM because its
    # coefficients export exactly to JSON for the static frontend; the GBM
    # gap (see metrics.json) is the price of a $0-inference static demo.
    final = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)
    scaler, ridge = final.named_steps["standardscaler"], final.named_steps["ridge"]
    # Fold the scaler into raw-space coefficients: y = intercept + sum(coef_i * x_i)
    raw_coef = ridge.coef_ / scaler.scale_
    raw_intercept = float(ridge.intercept_ - np.sum(ridge.coef_ * scaler.mean_ / scaler.scale_))

    # Error analysis on held-out test set (ridge trained on train split only)
    test_pred = fitted["ridge"].predict(X_te)
    err = pd.DataFrame({
        "pet_type": df_te["pet_type"].values, "emotion": df_te["emotion"].values,
        "followers": df_te["followers"].values,
        "abs_err": np.abs(y_te.values - test_pred),
        "residual": y_te.values - test_pred,
    })
    err["follower_bucket"] = pd.cut(err["followers"], [0, 1000, 10000, 50000, np.inf],
                                    labels=["<1k", "1k-10k", "10k-50k", ">50k"])
    error_analysis = {
        "by_emotion_mae": err.groupby("emotion")["abs_err"].mean().round(3).to_dict(),
        "by_pet_type_mae": err.groupby("pet_type")["abs_err"].mean().round(3).to_dict(),
        "by_follower_bucket_mae": err.groupby("follower_bucket", observed=True)["abs_err"].mean().round(3).to_dict(),
        "residual_mean": round(float(err["residual"].mean()), 3),
        "residual_std": round(float(err["residual"].std()), 3),
        "pct_within_5_points": round(float((err["abs_err"] <= 5).mean() * 100), 1),
        "pct_within_10_points": round(float((err["abs_err"] <= 10).mean() * 100), 1),
    }
    print("error_analysis", json.dumps(error_analysis, indent=2))

    model_json = {
        "model": "Ridge(alpha=1.0) on engineered features, scaler folded into raw coefficients",
        "trained_on": "synthetic.csv — 100% SYNTHETIC data, no Petfinder/platform data, no scraping",
        "target": "shareability score 0-100 (synthetic)",
        "features": FEATURES,
        "intercept": round(raw_intercept, 6),
        "coefficients": {f: round(float(c), 6) for f, c in zip(FEATURES, raw_coef)},
        "clip": [0, 100],
        "feature_spec": {
            "log10_followers": "log10(followers + 10)",
            "is_dog": "1 if pet_type == dog else 0",
            "emotion_touching": "1 if emotion == touching else 0 (funny = baseline)",
            "emotion_rescue": "1 if emotion == rescue else 0",
            "evening_peak": "exp(-0.5*((posting_hour-19.5)/2.5)^2)",
            "lunch_peak": "exp(-0.5*((posting_hour-12.5)/1.8)^2)",
            "closeup": "1 if face close-up else 0",
            "caption_opt": "exp(-0.5*((caption_words-14)/8)^2)",
            "video_opt": "exp(-0.5*((video_seconds-18)/10)^2)",
            "closeup_x_rescue": "closeup * emotion_rescue",
            "funny_x_short": "(emotion==funny) * max(0,(20-video_seconds)/20)",
        },
        "test_metrics_ridge": results["ridge"]["test"],
    }
    (HERE / "model.json").write_text(json.dumps(model_json, indent=2) + "\n")
    (HERE / "metrics.json").write_text(json.dumps({
        "data": "synthetic.csv (100% synthetic, seed 42) — metrics measure recovery of assumed effects, not real-world performance",
        "n_rows": int(len(df)), "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
        "models": results, "error_analysis_ridge_test": error_analysis,
    }, indent=2) + "\n")
    print("wrote model.json, metrics.json")

    # Sync coefficients into index.html between markers (keeps file:// demo working, no fetch/CORS)
    html_path = HERE / "index.html"
    if html_path.exists():
        html = html_path.read_text()
        block = ("/*MODEL_START*/const MODEL = " +
                 json.dumps({"intercept": model_json["intercept"],
                             "coefficients": model_json["coefficients"]}) +
                 ";/*MODEL_END*/")
        new_html, n = re.subn(r"/\*MODEL_START\*/.*?/\*MODEL_END\*/", block, html, flags=re.S)
        if n:
            html_path.write_text(new_html)
            print("synced coefficients into index.html")
        else:
            print("WARNING: MODEL markers not found in index.html, not synced")


if __name__ == "__main__":
    main()
