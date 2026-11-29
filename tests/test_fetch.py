import datetime as dt
from pathlib import Path

import pytest

from flu_forecast import fetch_idwr as f

FIX = Path(__file__).parent / "fixtures" / "2026-46-teiten.csv"


def test_urls_order_changes_in_2023():
    assert "provisional" in f.urls(2023, 5)[0]
    assert "sokuho" in f.urls(2022, 5)[0]
    assert f.urls(2026, 3)[0].endswith("/2026/03/2026-03-teiten.csv")


def test_decode_both_encodings():
    text = FIX.read_text(encoding="utf-8")
    assert f.decode(text.encode("utf-8")) == text
    assert f.decode(text.encode("cp932")) == text
    assert f.decode(b"<html>not found</html>") is None


def test_parse_takes_influenza_columns():
    df = f.parse_teiten(FIX.read_text(encoding="utf-8"), 2026, 46)
    assert list(df["地域"]) == ["総数", "北海道", "青森県", "東京都"]
    hk = df[df["地域"] == "北海道"].iloc[0]
    assert hk["報告数"] == 5200 and hk["定点当たり"] == 30.63
    assert hk["週開始日"] == "2026-11-09"
    assert df[df["地域"] == "総数"].iloc[0]["報告数"] == 46000        # 桁区切りのカンマを読める


def test_parse_fails_loudly_when_format_changes():
    with pytest.raises(ValueError):
        f.parse_teiten("a,b,c\n1,2,3\n", 2026, 46)


def test_to_number():
    assert f.to_number("-") == 0.0 and f.to_number("") == 0.0
    assert f.to_number("1,234") == 1234.0
    assert f.to_number("abc") is None


def test_next_week_handles_53_week_years():
    assert f.next_week(2020, 52) == (2020, 53)      # 2020年は53週まである
    assert f.next_week(2020, 53) == (2021, 1)
    assert f.next_week(2021, 52) == (2022, 1)
    assert f.iso_monday(2026, 46) == dt.date(2026, 11, 9)
