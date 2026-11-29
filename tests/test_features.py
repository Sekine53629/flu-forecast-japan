import math

import numpy as np
import pandas as pd

from flu_forecast import config
from flu_forecast.features import build_rows, season_of, wide


def toy(n=120):
    """3県 × n週。A県は途中から伸びる、B県はずっと低い、C県はずっと高い"""
    weeks = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    rows = []
    for i, w in enumerate(weeks):
        vals = {"A県": 0.2 * 1.3 ** max(0, i - 80), "B県": 0.3, "C県": 50.0}
        vals["総数"] = float(np.mean(list(vals.values())))
        for p, v in vals.items():
            rows.append({"週開始日": w.date().isoformat(), "年": w.isocalendar().year, "週": w.isocalendar().week,
                         "地域": p, "報告数": v * 10, "定点当たり": v})
    return pd.DataFrame(rows)


def test_wide_adds_one_future_origin():
    Y = wide(toy())
    assert len(Y) == 121 and Y.iloc[-1].isna().all()


def test_only_rows_below_threshold_remain():
    d = build_rows(wide(toy()), 10.0)
    assert "C県" not in set(d["pref"])                    # ずっと基準以上の県は対象外
    assert (d["最新の実績"] < 10.0).all()


def test_no_future_information_in_features():
    """基準週より先の実績を変えても、その基準週の特徴量は変わらない"""
    flu = toy()
    Y1 = wide(flu)
    cut = Y1.index[100]
    flu2 = flu.copy()
    flu2.loc[pd.to_datetime(flu2["週開始日"]) >= cut, "定点当たり"] *= 7.0
    a = build_rows(Y1, 10.0)
    b = build_rows(wide(flu2), 10.0)
    ka = a[(a["week"] == cut) & (a["pref"] == "B県")][config.FEATURES].to_numpy()
    kb = b[(b["week"] == cut) & (b["pref"] == "B県")][config.FEATURES].to_numpy()
    assert ka.shape[0] == 1 and np.allclose(ka, kb, equal_nan=True)


def test_label_uses_weeks_2_to_4_ahead():
    Y = wide(toy())
    d = build_rows(Y, 1.0)
    r = d[(d["pref"] == "A県") & d["label"].notna()]
    for _, x in r.sample(15, random_state=0).iterrows():
        fut = max(Y["A県"].get(x["week"] + pd.Timedelta(weeks=h), np.nan) for h in config.AHEAD)
        assert x["label"] == float(fut >= 1.0)


def test_distance_and_extension():
    d = build_rows(wide(toy()), 10.0)
    x = d[d["pref"] == "A県"].dropna(subset=["伸び1"]).iloc[-1]
    assert math.isclose(x["基準までの距離"], math.log1p(10.0) - math.log1p(x["最新の実績"]), rel_tol=1e-9)
    assert math.isclose(x["延長後の余裕"], -x["基準までの距離"] + 4 * x["伸び1"], rel_tol=1e-9)


def test_season_starts_at_week_36():
    idx = pd.DatetimeIndex(["2025-08-25", "2025-09-01", "2026-01-05"])   # 第35週、第36週、翌年第2週
    assert list(season_of(idx)) == [2024, 2025, 2025]
