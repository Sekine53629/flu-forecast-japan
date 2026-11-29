"""目的変数と特徴量。基準週 t の時点で分かっている情報だけを使う"""
from __future__ import annotations

import math

import jpholiday
import numpy as np
import pandas as pd

from . import config


def wide(flu: pd.DataFrame) -> pd.DataFrame:
    """週（月曜）× 地域 の定点当たり報告数。最後に、まだ実績のない基準週を1つ足す"""
    d = flu.copy()
    d["week"] = pd.to_datetime(d["週開始日"])
    w = d.pivot_table(index="week", columns="地域", values="定点当たり", aggfunc="last")
    full = pd.date_range(w.index.min(), w.index.max() + pd.Timedelta(weeks=config.PUB_LAG), freq="W-MON")
    return w.reindex(full)


def season_of(idx: pd.DatetimeIndex) -> np.ndarray:
    """シーズンは第36週はじまり。開始年で表す"""
    iso = idx.isocalendar()
    return np.where(iso["week"] >= 36, iso["year"], iso["year"] - 1).astype(int)


def holidays_in_week(week_start: pd.Timestamp) -> int:
    """月〜金のうち、祝日と年末年始（12/29〜1/3）の日数"""
    n = 0
    for i in range(5):
        d = (week_start + pd.Timedelta(days=i)).date()
        if jpholiday.is_holiday(d) or (d.month == 12 and d.day >= 29) or (d.month == 1 and d.day <= 3):
            n += 1
    return n


def season_history(Y: pd.DataFrame) -> tuple[pd.DataFrame, dict[float, pd.DataFrame]]:
    """県ごとの、前のシーズンまでの実績（前季のピーク、過去3季に基準を超えた割合）"""
    prefs = [c for c in Y.columns if c != "総数"]
    se = pd.Series(season_of(Y.index), index=Y.index)
    peak = Y[prefs].groupby(se).max()
    prev = np.log1p(peak.shift(1))
    hit3 = {thr: (peak >= thr).astype(float).shift(1).rolling(3, min_periods=1).mean() for thr in config.THRESHOLDS}
    expand = lambda t: t.reindex(se.values).set_axis(Y.index)
    return expand(prev), {thr: expand(h) for thr, h in hit3.items()}


def build_rows(Y: pd.DataFrame, thr: float) -> pd.DataFrame:
    """基準 thr について、（都道府県 × 基準週）の行を作る。まだ基準を超えていない行だけ残す"""
    lag, ahead = config.PUB_LAG, config.AHEAD
    L = np.log1p(Y.clip(lower=0))
    prefs = [c for c in Y.columns if c != "総数"]
    last = L.shift(lag)
    fut = pd.concat([Y.shift(-h) for h in ahead], axis=0).groupby(level=0).max(min_count=len(ahead))
    share = (Y[prefs].shift(lag) >= thr).mean(axis=1)
    hol = pd.Series([holidays_in_week(w) for w in Y.index], index=Y.index)
    woy = Y.index.isocalendar().week.to_numpy().astype(float)
    peak_prev, hit3 = season_history(Y)
    log_thr = math.log1p(thr)
    rows = []
    for p in prefs:
        f = pd.DataFrame(index=Y.index)
        f["pref"] = p
        f["伸び1"] = last[p] - L[p].shift(lag + 1)
        f["伸び2"] = L[p].shift(lag + 1) - L[p].shift(lag + 2)
        f["伸び4"] = last[p] - L[p].shift(lag + 4)
        f["基準までの距離"] = log_thr - last[p]
        f["伸び_2週"] = last[p] - L[p].shift(lag + 2)
        f["加速"] = f["伸び1"] - f["伸び2"]
        f["延長後の余裕"] = last[p] + 4 * f["伸び1"] - log_thr            # 直近1週の伸びが4週続いたときの、基準との差
        f["延長後の余裕_2週"] = last[p] + 2 * f["伸び_2週"] - log_thr     # 直近2週の伸びで同じ計算
        f["全国との差"] = last[p] - last["総数"]
        f["前季のピーク"] = peak_prev[p].to_numpy() - log_thr
        f["過去3季に超えた割合"] = hit3[thr][p].to_numpy()
        f["全国_前週"] = last["総数"]
        f["全国_伸び1"] = last["総数"] - L["総数"].shift(lag + 1)
        f["超えた県の割合"] = share
        f["超えた県の割合_増加"] = share - share.shift(1)
        f["季節_sin"] = np.sin(2 * math.pi * woy / 52.18)
        f["季節_cos"] = np.cos(2 * math.pi * woy / 52.18)
        f["定点変更後"] = (Y.index >= config.ARI_CHANGE).astype(int)
        f["祝日_前週"] = hol.shift(lag)
        f["最新の実績"] = Y[p].shift(lag)
        f["前週の実績"] = Y[p].shift(lag + 1)
        f["先の最大"] = fut[p]
        f["label"] = np.where(fut[p].notna(), (fut[p] >= thr).astype(float), np.nan)
        rows.append(f)
    d = pd.concat(rows).rename_axis("week").reset_index()
    d = d[d["最新の実績"].notna() & (d["最新の実績"] < thr)]
    d["season"] = season_of(pd.DatetimeIndex(d["week"]))
    d["woy"] = d["week"].dt.isocalendar().week.astype(int).to_numpy()
    return d.reset_index(drop=True)
