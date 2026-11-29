"""感染症発生動向調査（IDWR速報）の週報CSVを取得して、インフルエンザの定点当たり報告数を取り出す。

取得元（JIHS）
  2023年以降: https://id-info.jihs.go.jp/surveillance/idwr/provisional/YYYY/WW/YYYY-WW-teiten.csv
  2022年以前: https://id-info.jihs.go.jp/niid/images/idwr/sokuho/idwr-YYYY/YYYYWW/YYYY-WW-teiten.csv
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import re
import time

import pandas as pd
import requests

from . import config

UA = {"User-Agent": "flu-forecast (weekly research fetch; contact via GitHub repository)"}


def urls(year: int, week: int) -> list[str]:
    ww = f"{week:02d}"
    new = f"https://id-info.jihs.go.jp/surveillance/idwr/provisional/{year}/{ww}/{year}-{ww}-teiten.csv"
    old = f"https://id-info.jihs.go.jp/niid/images/idwr/sokuho/idwr-{year}/{year}{ww}/{year}-{ww}-teiten.csv"
    return [old, new] if year <= 2022 else [new, old]


def decode(raw: bytes) -> str | None:
    """文字コードは年によって違う。「報告」が読めたほうを採用する"""
    for enc in ("utf-8-sig", "cp932"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if "報告" in text:
            return text
    return None


def fetch_week(year: int, week: int, session: requests.Session | None = None) -> tuple[str, bytes] | None:
    """その週のCSV（文字列, 元のバイト列）。まだ公開されていなければ None"""
    s = session or requests.Session()
    for url in urls(year, week):
        r = s.get(url, headers=UA, timeout=30)
        if r.status_code != 200:
            continue
        text = decode(r.content)
        if text:
            return text, r.content
    return None


def norm(s: str) -> str:
    return re.sub(r"[\s　]", "", s or "")


def to_number(s: str) -> float | None:
    v = (s or "").replace(",", "").strip()
    if v in ("", "-"):
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def iso_monday(year: int, week: int) -> dt.date:
    return dt.date.fromisocalendar(year, week, 1)


def parse_teiten(text: str, year: int, week: int) -> pd.DataFrame:
    """週報CSV → 都道府県ごとのインフルエンザの行（週開始日, 年, 週, 地域, 報告数, 定点当たり）"""
    rows = list(csv.reader(io.StringIO(text)))
    head_i = next((i for i, r in enumerate(rows) if any(norm(c) == "インフルエンザ" for c in r)), None)
    if head_i is None:
        raise ValueError(f"{year}-{week:02d}: 「インフルエンザ」の列が見つかりません（CSVの形式が変わった可能性）")
    col = [norm(c) for c in rows[head_i]].index("インフルエンザ")
    out = []
    for r in rows[head_i + 1:]:
        region = norm(r[0]) if r else ""
        if not re.fullmatch(r"総数|.+[都道府県]", region):
            continue
        if len(r) <= col + 1:
            raise ValueError(f"{year}-{week:02d}: {region} の行が短すぎます")
        out.append({"週開始日": iso_monday(year, week).isoformat(), "年": year, "週": week, "地域": region,
                    "報告数": to_number(r[col]), "定点当たり": to_number(r[col + 1])})
    return pd.DataFrame(out)


def next_week(year: int, week: int) -> tuple[int, int]:
    last = dt.date(year, 12, 28).isocalendar().week       # その年の最後のISO週（52か53）
    return (year, week + 1) if week < last else (year + 1, 1)


def update(flu: pd.DataFrame, today: dt.date | None = None, sleep: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    """直近 REFETCH_WEEKS 週を取り直し、その先を公開されているところまで取得する"""
    today = today or dt.date.today()
    flu = flu.copy()
    last = pd.to_datetime(flu["週開始日"]).max().date()
    start = last - dt.timedelta(weeks=config.REFETCH_WEEKS - 1)
    y, w, _ = start.isocalendar()
    fetched, frames = [], []
    session = requests.Session()
    while iso_monday(y, w) <= today:
        got = fetch_week(y, w, session)
        if got is None:
            break                                          # まだ公開されていない
        text, raw = got
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        (config.RAW_DIR / f"{y}-{w:02d}-teiten.csv").write_bytes(raw)   # 元のファイルを残す（あとで再計算できるように）
        frames.append(parse_teiten(text, y, w))
        fetched.append(f"{y}-{w:02d}")
        y, w = next_week(y, w)
        time.sleep(sleep)
    if frames:
        new = pd.concat(frames, ignore_index=True)
        flu = flu[~flu["週開始日"].isin(new["週開始日"].unique())]
        flu = pd.concat([flu, new], ignore_index=True).sort_values(["週開始日", "地域"]).reset_index(drop=True)
    return flu, fetched
