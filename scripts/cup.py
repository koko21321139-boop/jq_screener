"""
カップウィズハンドル（オニールの代表的な買い場）。毎日のスクリーニング・通知・場中の見張り・バックテストで同じ判定を使う。

  - 前の上昇：カップの左の高値まで、直前120日の安値から30%以上上げている
  - カップ  ：左の高値から右の高値まで35〜250日（7〜50週）、深さ12〜33%、右の高値は左の高値の90〜105%まで戻っている
              底が丸い（カップの下3分の1に、期間の20%以上いる＝一瞬だけ突き刺したV字を除く）
  - ハンドル：右の高値のあと5〜25日、下げは2〜12%、安値はカップの上半分、出来高は50日平均より少ない
  - 終値が200日線の上、20日平均の売買代金が1億円以上
買い場（ピボット）＝ハンドルの高値（右の高値）
上抜け：前日までの形がそろい、終値がピボット超え〜+5%、出来高が50日平均の1.4倍以上、当日の値幅の上半分で引け
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CUP_MIN, CUP_MAX = 35, 250
DEPTH = (0.12, 0.33)
RIM = (0.90, 1.05)
HANDLE = (5, 25)
HANDLE_DROP = (0.02, 0.12)
UP_MAX = 1.05
VOLX = 1.4
MIN_TURNOVER = 1e8


class Bars:
    """1銘柄ぶんの配列（何度も使う平均は先に計算しておく）。"""

    def __init__(self, df: pd.DataFrame):
        self.o, self.h, self.l, self.c, self.v = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        c, v = df["Close"].astype(float), df["Volume"].astype(float)
        self.ma200 = c.rolling(200).mean().to_numpy()
        self.v50 = v.rolling(50).mean().to_numpy()
        self.turn = (c * v).rolling(20).mean().to_numpy()


def _cup(b: Bars, r: int, depth_ok: tuple = DEPTH, low_share: float = 0.20) -> dict | None:
    """右の高値が r 日目のときの、カップ本体の判定。"""
    lo_i = max(0, r - CUP_MAX)
    if r - lo_i < CUP_MIN + 1:
        return None
    left = lo_i + int(np.argmax(b.h[lo_i:r - 9]))          # 左の高値（右の高値の直前10日は除く）
    n = r - left
    if n < CUP_MIN or left < 60:
        return None
    top = b.h[left]
    low_i = left + int(np.argmin(b.l[left:r + 1]))
    low = b.l[low_i]
    depth = 1 - low / top
    if not depth_ok[0] <= depth <= depth_ok[1]:
        return None
    if top < 1.3 * b.l[max(0, left - 120):left].min():
        return None
    if (b.c[left:r + 1] <= low + (top - low) / 3).mean() < low_share:
        return None
    return {"left": left, "top": top, "low": low, "depth": depth, "days": n}


def handle(b: Bars, e: int, depth_ok: tuple = DEPTH, low_share: float = 0.20) -> dict | None:
    """e 日目の時点で、カップ＋ハンドルの形がそろっているか。"""
    if e < 200 or not b.turn[e] >= MIN_TURNOVER or not b.c[e] > b.ma200[e]:
        return None
    s = e - HANDLE[1]
    r = s + int(np.argmax(b.h[s:e + 1]))
    k = e - r
    if k < HANDLE[0]:
        return None
    piv = b.h[r]
    hl = b.l[r + 1:e + 1].min()
    if not HANDLE_DROP[0] <= 1 - hl / piv <= HANDLE_DROP[1] or not b.v[r + 1:e + 1].mean() < b.v50[e]:
        return None
    cup = _cup(b, r, depth_ok, low_share)
    if not cup or not RIM[0] <= piv / cup["top"] <= RIM[1] or hl < (cup["top"] + cup["low"]) / 2:
        return None
    return {**cup, "pivot": piv, "hLow": hl, "hDays": k, "hDrop": 1 - hl / piv}


def _strong(b: Bars, i: int, level: float) -> bool:
    """i 日目が、level を出来高を伴って上抜けた日か。"""
    span = b.h[i] - b.l[i]
    pos = (b.c[i] - b.l[i]) / span if span > 0 else 0.5
    return bool(level < b.c[i] <= level * UP_MAX and b.v[i] >= VOLX * b.v50[i - 1] and pos >= 0.5)


def signals(df: pd.DataFrame) -> tuple[dict, dict]:
    """バックテスト用。（ハンドルの上抜け {日: ハンドルの安値}、ハンドルを待たない上抜け {日: カップの安値}）"""
    b = Bars(df)
    h, c, v = (df[k].astype(float) for k in ("High", "Close", "Volume"))
    volok = v >= VOLX * v.rolling(50).mean().shift(1)
    # 計算を軽くするための粗いふるい（最後の判定は下の関数で行う）
    pre = volok & (c > h.shift(1).rolling(HANDLE[1] + 1).max())
    with_h, no_h = {}, {}
    for i in np.flatnonzero(pre.to_numpy(bool)):
        if i < 201:
            continue
        x = handle(b, i - 1)
        if x:
            if _strong(b, i, x["pivot"]):
                with_h[int(i)] = x["hLow"]
            continue
        if not b.turn[i] >= MIN_TURNOVER or not b.c[i] > b.ma200[i]:
            continue
        cup = _cup(b, i)                                    # ハンドルなし：左の高値をその日に初めて上抜けた
        if cup and b.c[i - 1] <= cup["top"] and _strong(b, i, cup["top"]):
            no_h[int(i)] = cup["low"]
    return with_h, no_h


def today(df: pd.DataFrame) -> dict | None:
    """最新日の状態（アプリ・通知用）。stage：break（今日上抜け）／handle（ハンドル形成中）"""
    if len(df) < 260:
        return None
    b, e = Bars(df), len(df) - 1
    x, stage = handle(b, e - 1), "break"
    if not (x and _strong(b, e, x["pivot"])):
        x, stage = handle(b, e), "handle"
    if not x:
        return None
    r = lambda v, d=1: round(float(v), d)
    return {"stage": stage, "pivot": r(x["pivot"]), "toPivot": r((x["pivot"] / b.c[e] - 1) * 100),
            "stop": r(max(x["pivot"] * 0.92, x["hLow"] * 0.99)), "weeks": int(round(x["days"] / 5)),
            "depth": r(x["depth"] * 100), "hDays": int(x["hDays"]), "hDrop": r(x["hDrop"] * 100),
            "volX": r(b.v[e] / b.v50[e - 1], 2)}
