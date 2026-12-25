"""
グランビルの買いの「転換」（第1法則）：75日線が下向き・横ばいから上向きに変わり、株価が出来高を伴って上抜けた日。
毎日のスクリーニングとバックテストで同じ判定を使う。

  - 75日線：10日前の時点で、その前の20日間は下向きか横ばい（+1%以内）、今は5日前より上
  - 終値が75日線を下から上に抜けた（前日は線以下）
  - 出来高が前日までの50日平均の VOLX 倍以上、終値が当日の値幅の上半分
  - 20日平均の売買代金が1億円以上
  - まだ長期の上昇トレンドではない（150日線・200日線の上で200日線が上向き、を前日は満たさない）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brev import MIN_TURNOVER

MA = 75
VOLX = 1.5
FLAT = 1.01


def frame(df: pd.DataFrame) -> pd.DataFrame:
    h, l, c, v = (df[k].astype(float) for k in ("High", "Low", "Close", "Volume"))
    m, m150, m200 = (c.rolling(n).mean() for n in (MA, 150, 200))
    turned = (m.shift(10) <= m.shift(30) * FLAT) & (m > m.shift(5))
    cross = (c > m) & (c.shift(1) <= m.shift(1))
    vol50 = v.rolling(50).mean().shift(1)
    pos = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    stage2 = (c > m150) & (c > m200) & (m150 > m200) & (m200 > m200.shift(20))
    sig = (turned & cross & (v >= VOLX * vol50) & (pos >= 0.5)
           & ((c * v).rolling(20).mean() >= MIN_TURNOVER) & ~stage2.shift(1, fill_value=False))
    return pd.DataFrame({"sig": sig.fillna(False), "ma": m, "volX": v / vol50, "lo": l.rolling(15).min().shift(1)})


def today(df: pd.DataFrame) -> dict | None:
    """最新日にサインが出ていれば表示用の値を返す。"""
    if len(df) < 260:
        return None
    f = frame(df).iloc[-1]
    if not f["sig"]:
        return None
    c = float(df["Close"].iloc[-1])
    stop = c * 0.92 if pd.isna(f["lo"]) else max(c * 0.92, float(f["lo"]) * 0.99)   # バックテストの損切りと同じ
    return {"ma": round(float(f["ma"]), 1), "over": round((c / float(f["ma"]) - 1) * 100, 1),
            "volX": round(float(f["volX"]), 2), "stop": round(min(stop, c * 0.995), 1)}
