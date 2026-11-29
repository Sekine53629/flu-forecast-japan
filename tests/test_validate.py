import pandas as pd
import pytest

from flu_forecast import config, validate


def make(weeks=("2026-11-02", "2026-11-09"), value=5.0):
    rows = []
    for i, w in enumerate(weeks):
        for p in config.PREFECTURES:
            rows.append({"週開始日": w, "年": 2026, "週": 45 + i, "地域": p, "報告数": 100.0, "定点当たり": value})
        rows.append({"週開始日": w, "年": 2026, "週": 45 + i, "地域": "総数", "報告数": 4700.0, "定点当たり": value})
    return pd.DataFrame(rows)


def test_ok():
    assert validate.check_flu(make()) == []


def test_missing_prefecture():
    d = make()
    d = d[~((d["地域"] == "沖縄県") & (d["週開始日"] == "2026-11-09"))]
    with pytest.raises(validate.DataError, match="地域が足りません"):
        validate.check_flu(d)


def test_out_of_range():
    d = make()
    d.loc[d["地域"] == "北海道", "定点当たり"] = 999
    with pytest.raises(validate.DataError, match="範囲外"):
        validate.check_flu(d)


def test_total_mismatch():
    d = make()
    d.loc[d["地域"] == "総数", "報告数"] = 9999
    with pytest.raises(validate.DataError, match="合いません"):
        validate.check_flu(d)


def test_week_gap():
    with pytest.raises(validate.DataError, match="週が飛んで"):
        validate.check_flu(make(weeks=("2026-10-26", "2026-11-09")))


def test_duplicate_rows():
    d = make()
    with pytest.raises(validate.DataError, match="重複"):
        validate.check_flu(pd.concat([d, d.iloc[:1]]))


def test_revision_is_reported_not_fatal():
    old, new = make(), make()
    new.loc[(new["地域"] == "北海道") & (new["週開始日"] == "2026-11-02"), "定点当たり"] = 5.5
    assert validate.check_flu(new, previous=old) == ["速報値の修正: 1件"]
