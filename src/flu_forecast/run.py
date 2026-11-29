"""毎週の処理：取得 → 検査 → 保存 → 予測 → ボード用のJSONを書き出す

    python -m flu_forecast.run            # 取得して予測
    python -m flu_forecast.run --offline  # 取得せず、手元のデータで予測だけ
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import pandas as pd

from . import config, fetch_idwr, model, validate
from .features import wide

JST = dt.timezone(dt.timedelta(hours=9))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="取得せず、手元のデータで予測だけ行う")
    ap.add_argument("--no-backtest", action="store_true", help="検証を省く（速い）")
    args = ap.parse_args()

    old = pd.read_csv(config.FLU_CSV)
    flu, fetched, notes = old, [], []
    if not args.offline:
        flu, fetched = fetch_idwr.update(old, today=dt.datetime.now(JST).date())
    notes = validate.check_flu(flu, previous=old)           # おかしければここで止まる（保存も予測もしない）
    flu.to_csv(config.FLU_CSV, index=False)

    out = model.latest(wide(flu), with_backtest=not args.no_backtest)
    out["generated_at"] = dt.datetime.now(JST).strftime("%Y-%m-%d %H:%M")
    out["fetched_weeks"] = fetched
    out["notes"] = notes

    config.DOCS_DATA.mkdir(parents=True, exist_ok=True)
    (config.DOCS_DATA / "latest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    config.FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    hist = pd.json_normalize(out["prefectures"])
    hist.insert(0, "latest_week", out["latest_week"])
    hist.to_csv(config.FORECAST_DIR / f"{out['latest_week']}.csv", index=False)   # あとで答え合わせできるように毎週残す

    print(f"最新の実績: {out['latest_week']} の週／予測の対象: {out['target_from']}〜{out['target_to']}")
    print(f"取得した週: {fetched or 'なし'}／注意: {notes or 'なし'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
