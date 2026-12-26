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


def laws(df: pd.DataFrame, n: int) -> dict:
    """
    グランビルの買い3法則（n日線、バックテスト用。出来高や長期トレンドの条件は付けない）。
      T 転換 ：下向き・横ばいだった線が下げ止まり、しばらく線の下にいた株価が終値で上抜け
      D 回復 ：上向きの線を一時的に割った株価が、終値で線の上に戻る
      R 反発 ：上向きの線の上から3%以内まで下げ、線を割らずに、前日の高値を超えて陽線で引ける
    """
    o, h, l, c, v = (df[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    m = c.rolling(n).mean()
    k = 10 if n <= 100 else 20                           # 線の向きを見る間隔
    rising = (m > m.shift(k)) & (m.shift(k) > m.shift(2 * k))
    was_flat = m.shift(k) <= m.shift(3 * k) * FLAT
    held_up = m >= m.shift(5) * 0.999
    cross = (c > m) & (c.shift(1) <= m.shift(1))
    below = (c < m).astype(float).shift(1).rolling(20).sum()
    liquid = (c * v).rolling(20).mean() >= MIN_TURNOVER
    dist = c / m - 1
    bounce = (rising & (dist.rolling(10).min() > 0) & ((l / m - 1).rolling(5).min() <= 0.03) & (dist <= 0.08)
              & (dist.shift(1).rolling(40).max() >= 0.08) & (c > o) & (c > h.shift(1)))
    sigs = {"T": was_flat & ~rising & held_up & cross & (below >= 15), "D": rising & cross & (below <= 10), "R": bounce}
    return {x: (s & liquid).fillna(False).to_numpy(bool) for x, s in sigs.items()}
