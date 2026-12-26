"""
バイイングクライマックス（バイクラ）の判定。急騰した日（警戒）では売らず、崩れ始めた日（確定）を売りの合図とする。
数値は検証の結果を見る前に決めたもの。すべて当日の引けまでに分かる値だけで判定する。

警戒（監視の開始。売りの合図ではない）
  - 上昇の終盤：直近120日の最安値から30営業日以上たっている
  - 過熱：高値が50日線より「普段の値幅（前日までの50日平均のATR）」の7倍以上高い
  - 次の4つのうち2つ以上：上昇開始後で最大の出来高／上昇開始後で最大の値幅／ATR1つ分以上の窓を開けて上に寄り付き／直近10日で8日以上の上昇
確定（売りの合図）：警戒の当日から5営業日以内に、次のどちらか
  - 終値が前日の安値を割る
  - 出来高が前日までの50日平均の2倍以上で、終値が当日の値幅の下半分
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOOK, AGE, EXT, NEED, WAIT = 120, 30, 7.0, 2, 5


def frame(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (df[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    pc = c.shift(1)
    tr = np.maximum(h, pc) - np.minimum(l, pc)
    atr = tr.rolling(50).mean().shift(1)
    hot = ((h - c.rolling(50).mean()) >= EXT * atr) & (atr > 0)
    gap = ((o > h.shift(1)) & (o - pc >= atr)).to_numpy(bool)
    ups = ((c > pc).astype(float).rolling(10).sum() >= 8).to_numpy(bool)
    lo, vo, t = l.to_numpy(), v.to_numpy(), tr.to_numpy()
    warn = np.zeros(len(df), bool)
    for i in np.flatnonzero(hot.to_numpy(bool)):
        s = max(0, i - LOOK + 1)
        s += int(np.nanargmin(lo[s:i + 1]))               # 上昇の始まり
        if i - s < AGE:
            continue
        n = int(vo[i] >= np.nanmax(vo[s:i + 1])) + int(t[i] >= np.nanmax(t[s:i + 1])) + int(gap[i]) + int(ups[i])
        warn[i] = n >= NEED
    w = pd.Series(warn, index=df.index)
    watch = w.astype(float).rolling(WAIT + 1, min_periods=1).max() > 0
    fade = (v >= 2 * v.rolling(50).mean().shift(1)) & (c < (h + l) / 2)
    return pd.DataFrame({"warn": w, "sell": (watch & ((c < l.shift(1)) | fade)).fillna(False)})


def signals(df: pd.DataFrame) -> pd.Series:
    return frame(df)["sell"]
