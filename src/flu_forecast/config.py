"""設定。数字を変えるときはここだけ触る"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                    # 取得した週報CSV（元のまま）
FLU_CSV = DATA / "idwr_flu.csv"           # 都道府県 × 週 の定点当たり報告数
FORECAST_DIR = DATA / "forecast"          # 予測の履歴
DOCS_DATA = ROOT / "docs" / "data"        # ボードが読むJSON

THRESHOLDS = {1.0: "流行入り(1.0)", 10.0: "注意報(10)", 30.0: "警報(30)"}
AHEAD = [2, 3, 4]                         # 2〜4週先の最大値が基準以上なら 1
PUB_LAG = 1                               # 基準週 t の時点で、報告数は t-1 週まで分かっている
TEST_SEASONS = [2023, 2024, 2025, 2026]   # 検証するシーズン（開始年）
ARI_CHANGE = pd.Timestamp("2025-04-07")   # 定点数が変わった週（2025年第15週）
REFETCH_WEEKS = 4                         # 速報値は後から修正されるので、直近のこの週数は毎回取り直す
SEED = 42

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, n_estimators=300, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  verbose=-1, random_state=SEED, n_jobs=2)

# +1 ＝ 大きいほど確率が上がる方向にしか使わない／-1 ＝ 下がる方向にしか使わない／0 ＝ 制約なし
MONOTONE = {"基準までの距離": -1, "伸び1": 1, "伸び_2週": 1, "伸び4": 1, "加速": 0, "延長後の余裕": 1, "延長後の余裕_2週": 1,
            "全国との差": 0, "前季のピーク": 1, "過去3季に超えた割合": 1, "全国_前週": 1, "全国_伸び1": 1,
            "超えた県の割合": 1, "超えた県の割合_増加": 0, "季節_sin": 0, "季節_cos": 0, "定点変更後": 0, "祝日_前週": 0}
FEATURES = list(MONOTONE)

PREFECTURES = ["北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県", "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県",
               "東京都", "神奈川県", "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県", "静岡県", "愛知県", "三重県",
               "滋賀県", "京都府", "大阪府", "兵庫県", "奈良県", "和歌山県", "鳥取県", "島根県", "岡山県", "広島県", "山口県", "徳島県",
               "香川県", "愛媛県", "高知県", "福岡県", "佐賀県", "長崎県", "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県"]
