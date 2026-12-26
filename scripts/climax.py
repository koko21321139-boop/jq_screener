"""
バイイングクライマックス（急騰の最後に、大商いで買いが出尽くした日）の判定。売りの合図として使う。
条件は検証の結果を見る前に決めたもの。すべて当日の引けまでに分かる値だけで判定する。

  - 急騰：当日の高値が15営業日前の終値より25%以上高い
  - 過熱：当日の高値が50日線より25%以上高い
  - 大商い：出来高が前日までの50日平均の2倍以上で、直近20日で最大
  - 大きな値幅：当日の値幅が、前日までの20日平均の1.5倍以上
  - 失速：終値が当日の値幅の下半分、または陰線で前日より安い
"""

from __future__ import annotations

import pandas as pd


def signals(df: pd.DataFrame) -> pd.Series:
    o, h, l, c, v = (df[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    span = pd.concat([h, c.shift(1)], axis=1).max(axis=1) - pd.concat([l, c.shift(1)], axis=1).min(axis=1)
    fade = (c < (h + l) / 2) | ((c < o) & (c < c.shift(1)))
    return ((h >= c.shift(15) * 1.25) & (h >= c.rolling(50).mean() * 1.25)
            & (v >= 2 * v.rolling(50).mean().shift(1)) & (v >= v.rolling(20).max())
            & (span >= 1.5 * span.rolling(20).mean().shift(1)) & fade).fillna(False)
