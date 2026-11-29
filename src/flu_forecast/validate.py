"""取得したデータの検査。おかしければ例外を出して、予測を更新させない"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


class DataError(Exception):
    pass


def check_flu(flu: pd.DataFrame, previous: pd.DataFrame | None = None) -> list[str]:
    """問題なければ注意書きのリスト（空でもよい）を返す。致命的なら DataError"""
    need = ["週開始日", "年", "週", "地域", "報告数", "定点当たり"]
    missing = [c for c in need if c not in flu.columns]
    if missing:
        raise DataError(f"列がありません: {missing}")
    if flu.duplicated(["週開始日", "地域"]).any():
        raise DataError("同じ週・同じ地域の行が重複しています")
    expected = set(config.PREFECTURES) | {"総数"}
    notes = []
    weeks = sorted(flu["週開始日"].unique())
    for wk in weeks[-config.REFETCH_WEEKS:]:
        g = flu[flu["週開始日"] == wk]
        lack = expected - set(g["地域"])
        if lack:
            raise DataError(f"{wk}: 地域が足りません {sorted(lack)}")
        v = g["定点当たり"]
        if v.isna().any():
            raise DataError(f"{wk}: 定点当たりに読めない値があります")
        if (v < 0).any() or (v > 300).any():
            raise DataError(f"{wk}: 定点当たりが範囲外です（0〜300の外）")
        pref = g[g["地域"] != "総数"]
        total = g.loc[g["地域"] == "総数", "報告数"].iloc[0]
        s = pref["報告数"].sum()
        if total > 0 and abs(s - total) / total > 0.02:
            raise DataError(f"{wk}: 都道府県の報告数の合計（{s:.0f}）が総数（{total:.0f}）と合いません")
    d = pd.to_datetime(pd.Series(weeks))
    gaps = d.diff().dt.days.dropna()
    if (gaps != 7).any():
        raise DataError(f"週が飛んでいます: {d[gaps[gaps != 7].index].dt.date.tolist()}")
    if previous is not None and len(previous):
        old = previous.set_index(["週開始日", "地域"])["定点当たり"]
        new = flu.set_index(["週開始日", "地域"])["定点当たり"]
        both = old.index.intersection(new.index)
        changed = int((~np.isclose(old[both].astype(float), new[both].astype(float), equal_nan=True)).sum())
        if changed:
            notes.append(f"速報値の修正: {changed}件")
    return notes
