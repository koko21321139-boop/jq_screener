"""
B：底打ち反転・小ブレイク（ミネルヴィニのトレンドテンプレートに入る前の初動）。

A（今の買い候補）は「長期の上昇トレンド中」のブレイクだけを拾う。B は、下落のあと底を固めた銘柄が、
小さなもみ合い（15日）を出来高を伴って上抜けたところを拾う。毎日のスクリーニングとバックテストで同じ判定を使う。

もみ合い（その日までの15日間）の条件
  - 52週高値から20%以上下げたことがある（直近60日の安値が、52週高値の80%以下）＝底打ち
  - まだ長期の上昇トレンドではない（150日線・200日線の上で200日線が上向き、を満たさない）＝ A と重ならない
  - 安値の切り上げ：15日間の安値 > その前の15日間の安値
  - 値幅の縮小：15日間の値幅が18%以内で、その前の15日間より小さい
  - 出来高の減少：15日間の平均出来高 < その前の15日間
  - 10日線が上向き（5日前より上）、株価が25日線以上
  - 20日平均の売買代金が1億円以上
待機：もみ合いの条件を満たし、終値がピボット（15日間の高値）の3%以内
ブレイク：前日までのもみ合いの条件を満たし、当日の終値がピボット超え〜+5%以内、
          出来高が50日平均の VOLX 倍以上、終値が当日の値幅の上半分
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N = 15
RANGE_MAX = 0.18
NEAR = 0.97
UP_MAX = 1.05
VOLX = 1.4
MIN_TURNOVER = 1e8


def frame(df: pd.DataFrame, volx: float = VOLX) -> pd.DataFrame:
    """日足（Open, High, Low, Close, Volume）から、日ごとの判定を返す。"""
    o, h, l, c, v = (df[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    ma = {n: c.rolling(n).mean() for n in (10, 25, 50, 150, 200)}
    hi = h.rolling(N).max()
    lo = l.rolling(N).min()
    lo_p = l.shift(N).rolling(N).min()
    hi_p = h.shift(N).rolling(N).max()
    rng, rng_p = hi / lo - 1, hi_p / lo_p - 1
    vol, vol_p = v.rolling(N).mean(), v.shift(N).rolling(N).mean()
    vol50 = v.rolling(50).mean()
    hi250 = h.rolling(250, min_periods=200).max()
    stage2 = (c > ma[150]) & (c > ma[200]) & (ma[150] > ma[200]) & (ma[200] > ma[200].shift(20))
    base = ((l.rolling(60).min() <= hi250 * 0.8) & ~stage2
            & (lo > lo_p) & (rng <= RANGE_MAX) & (rng < rng_p) & (vol < vol_p)
            & (ma[10] > ma[10].shift(5)) & (c >= ma[25])
            & ((c * v).rolling(20).mean() >= MIN_TURNOVER))
    base = base.fillna(False)
    piv = hi.shift(1)
    span = (h - l).replace(0, np.nan)
    pos = ((c - l) / span).fillna(0.5)
    brk = (base.shift(1, fill_value=False) & (c > piv) & (c <= piv * UP_MAX)
           & (v >= volx * vol50.shift(1)) & (pos >= 0.5))
    setup = base & (c >= hi * NEAR) & ~brk
    return pd.DataFrame({"setup": setup, "brk": brk.fillna(False), "pivot": hi, "pivotPrev": piv,
                         "rng": rng * 100, "rngPrev": rng_p * 100, "lo": lo, "vol50": vol50,
                         "volX": v / vol50.shift(1), "ma25": ma[25], "ma200": ma[200], "hi250": hi250})


def today(df: pd.DataFrame) -> dict | None:
    """最新日の状態（アプリ用）。B に当たらなければ None。"""
    if len(df) < 260:
        return None
    f = frame(df).iloc[-1]
    if not (f["setup"] or f["brk"]):
        return None
    c = float(df["Close"].iloc[-1])
    piv = float(f["pivotPrev"] if f["brk"] else f["pivot"])
    r = lambda x, d=1: None if x is None or pd.isna(x) else round(float(x), d)
    return {"stage": "break" if f["brk"] else "setup", "pivot": r(piv), "toPivot": r((piv / c - 1) * 100),
            "over": r((c / piv - 1) * 100), "rng": r(f["rng"]), "rngPrev": r(f["rngPrev"]),
            "volX": r(f["volX"], 2), "lo": r(f["lo"]),
            "to200": r((f["ma200"] / c - 1) * 100), "toHi": r((f["hi250"] / c - 1) * 100),
            "stop": r(max(piv * 0.92, float(f["lo"]) * 0.99))}
