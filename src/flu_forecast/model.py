"""学習・検証・最新の予測"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config
from .features import build_rows

PARAMS = dict(config.LGB_PARAMS, monotone_constraints=[config.MONOTONE[c] for c in config.FEATURES],
              monotone_constraints_method="advanced")


def fit(train: pd.DataFrame) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**PARAMS).fit(train[config.FEATURES], train["label"].astype(int))


def within_week_auc(t: pd.DataFrame, col: str) -> float:
    """同じ週のなかで、超える県を超えない県より上に並べられているか"""
    out = [roc_auc_score(g["label"], g[col]) for _, g in t.groupby("week") if g["label"].nunique() == 2 and len(g) >= 8]
    return float(np.mean(out)) if out else float("nan")


def backtest(rows: pd.DataFrame) -> pd.DataFrame:
    """シーズン単位の検証。過去のシーズンだけで学習して、次のシーズンを予測する"""
    d = rows.dropna(subset=["label"])
    out = []
    for s in config.TEST_SEASONS:
        test = d[d["season"] == s]
        if test.empty or test["label"].nunique() < 2:
            continue
        cut = test["week"].min() - pd.Timedelta(weeks=max(config.AHEAD) + 1)   # 答えがまだ出ていない行は学習に使わない
        train = d[d["week"] <= cut]
        t = test[["pref", "week", "season", "label"]].copy()
        t["p"] = fit(train).predict_proba(test[config.FEATURES])[:, 1]
        out.append(t)
    return pd.concat(out) if out else pd.DataFrame()


def backtest_summary(t: pd.DataFrame, cuts=(0.3, 0.5, 0.7)) -> dict:
    if t.empty:
        return {}
    y = t["label"].astype(int)
    r = {"rows": int(len(t)), "positives": int(y.sum()), "auc": round(float(roc_auc_score(y, t["p"])), 3),
         "pr_auc": round(float(average_precision_score(y, t["p"])), 3), "within_week_auc": round(within_week_auc(t, "p"), 3),
         "alerts": []}
    for c in cuts:
        a = t["p"] >= c
        r["alerts"].append({"cut": c, "n": int(a.sum()),
                            "precision": round(float((a & (y == 1)).sum() / max(a.sum(), 1)), 3),
                            "recall": round(float((a & (y == 1)).sum() / max(y.sum(), 1)), 3)})
    return r


def latest(Y: pd.DataFrame, with_backtest: bool = True) -> dict:
    """いちばん新しい基準週について、都道府県ごとの確率を出す"""
    origin = Y.dropna(how="all").index.max() + pd.Timedelta(weeks=config.PUB_LAG)
    prefs = [c for c in Y.columns if c != "総数"]
    y1 = Y[prefs].shift(config.PUB_LAG).loc[origin]
    y2 = Y[prefs].shift(config.PUB_LAG + 1).loc[origin]
    ext = np.expm1(np.log1p(y1) + 4 * (np.log1p(y1) - np.log1p(y2)))
    table = {p: {"pref": p, "latest": round(float(y1[p]), 2), "prev": round(float(y2[p]), 2),
                 "extended": round(float(ext[p]), 1), "prob": {}} for p in prefs}
    validation = {}
    for thr, name in config.THRESHOLDS.items():
        rows = build_rows(Y, thr)
        train = rows.dropna(subset=["label"])
        cur = rows[rows["week"] == origin]
        if len(cur) and train["label"].nunique() == 2:
            p = fit(train).predict_proba(cur[config.FEATURES])[:, 1]
            for pref, v in zip(cur["pref"], p):
                table[pref]["prob"][name] = round(float(v), 3)
        for pref in prefs:                                  # すでに超えている県は null（＝超過中）
            table[pref]["prob"].setdefault(name, None)
        if with_backtest:
            validation[name] = backtest_summary(backtest(rows))
    t0 = origin + pd.Timedelta(weeks=config.AHEAD[0])
    t1 = origin + pd.Timedelta(weeks=config.AHEAD[-1], days=6)
    return {"latest_week": (origin - pd.Timedelta(weeks=config.PUB_LAG)).date().isoformat(),
            "target_from": t0.date().isoformat(), "target_to": t1.date().isoformat(),
            "national": round(float(Y["総数"].shift(config.PUB_LAG).loc[origin]), 2),
            "prefectures": list(table.values()), "validation": validation}
