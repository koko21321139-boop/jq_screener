"""
オニール流のベース（もみ合い）の形。カップウィズハンドル（cup.py）以外の8つ。
毎日のスクリーニングとバックテストで同じ判定を使う。数字は、検証の結果を見る前に図の基準から決めたもの。

  DB ダブルボトム  ：20%以上の上昇後、深さ20〜50%のW。35〜150日。2番底は1番底の-8〜+3%、間の戻りは10%以上。買い場＝間の山
  SA ソーサー      ：カップより浅い皿（深さ8〜20%、底の下3分の1に30%以上の日数）＋ハンドル。7〜50週。買い場＝ハンドルの高値
  FB フラットベース：30%以上の上昇後、5〜20週、高値からの下げが5〜15%。買い場＝ベースの高値
  SQ スクエアボックス：高値から5日以内に箱の底へ落ち、4〜7週、深さ10〜15%の箱の下側で過ごす。買い場＝箱の上端
  AB 上昇ベース    ：20%以上の上昇後、9〜16週に10〜20%の押しを3回、高値も安値も毎回切り上げ。買い場＝3つ目の高値
  HF ハイタイトフラッグ：8週以内に2倍以上、そのあと3〜5週、下げ25%以内。買い場＝旗の高値
  T3 3週タイト     ：上昇中に、3週続けて週の終値が1.5%以内、出来高は減少。買い場＝3週の高値
  SS ショートストローク：1週で10%以上上げた翌週、終値が1%以内・出来高減・値幅が半分以下。買い場＝2週の高値
共通：20日平均の売買代金1億円以上、終値が200日線の上（ダブルボトムだけは問わない）
上抜け：前日までに形がそろい、終値が買い場超え〜+5%、出来高が50日平均の1.4倍以上、当日の値幅の上半分で引け
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import cup
from cup import MIN_TURNOVER, VOLX, Bars, _strong

NAMES = {"DB": "ダブルボトム", "SA": "ソーサー", "FB": "フラットベース", "SQ": "スクエアボックス", "AB": "上昇ベース",
         "HF": "ハイタイトフラッグ", "T3": "3週タイト", "SS": "ショートストローク"}
NEAR = 1.05            # アプリの「形成中」に出すのは、買い場まで5%以内


def _ret(piv, low, days, depth):
    return {"pivot": float(piv), "low": float(low), "days": int(days), "depth": float(depth)}


def _peak(b, e, look, lo, hi):
    """直近 look 日の高値が lo〜hi 日前にあるとき、その位置。"""
    r = max(0, e - look) + int(np.argmax(b.h[max(0, e - look):e + 1]))
    return r if lo <= e - r <= hi else None


def _rise(b, r, look):
    s = max(0, r - look)
    return b.h[r] / b.l[s:r + 1].min() - 1


def flat(b, e, cur):
    r = _peak(b, e, 110, 25, 100)
    if r is None or _rise(b, r, 120) < 0.30:
        return None
    low = b.l[r + 1:e + 1].min()
    d = 1 - low / b.h[r]
    return _ret(b.h[r], low, e - r, d) if 0.05 <= d <= 0.15 else None


def square(b, e, cur):
    r = _peak(b, e, 110, 20, 35)
    if r is None or _rise(b, r, 120) < 0.20:
        return None
    top, low = b.h[r], b.l[r + 1:e + 1].min()
    d = 1 - low / top
    if not 0.10 <= d <= 0.15:
        return None
    if b.l[r + 1:r + 6].min() > low + (top - low) / 3 or (b.c[r + 5:e + 1] > (top + low) / 2).mean() > 0.40:
        return None
    return _ret(top, low, e - r, d)


def saucer(b, e, cur):
    x = cup.handle(b, e, (0.08, 0.20), 0.30)
    return _ret(x["pivot"], x["hLow"], x["days"] + x["hDays"], x["depth"]) if x else None


def flag(b, e, cur):
    r = _peak(b, e, 60, 15, 25)
    if r is None or _rise(b, r, 40) < 1.00:
        return None
    low = b.l[r + 1:e + 1].min()
    d = 1 - low / b.h[r]
    return _ret(b.h[r], low, e - r, d) if 0.05 <= d <= 0.25 else None


def double(b, e, cur):
    l2 = max(0, e - 60) + int(np.argmin(b.l[max(0, e - 60):e + 1]))
    if e - l2 < 3 or l2 < 90:
        return None
    t = max(0, e - 150)
    if l2 - t < 26:
        return None
    t += int(np.argmax(b.h[t:l2 - 24]))                     # 左の高値
    top, low2 = b.h[t], b.l[l2]
    if e - t < 35 or _rise(b, t, 120) < 0.20:
        return None
    run = np.minimum.accumulate(b.l[t:l2])                 # 左の高値からの最安値
    k = np.arange(10, l2 - t - 4)                           # 間の山の候補（2番底の5日以上前）
    if not len(k):
        return None
    up = b.h[t + k] / run[k] - 1
    p = t + int(k[np.argmax(up)])
    l1 = t + int(np.argmin(b.l[t:p + 1]))
    piv, low1 = b.h[p], b.l[l1]
    d = 1 - min(low1, low2) / top
    if (up.max() < 0.10 or p - l1 < 5 or piv > top * 0.98 or not 0.20 <= d <= 0.50
            or not 0.92 <= low2 / low1 <= 1.03 or b.h[p + 1:e + 1].max() > piv):
        return None
    return _ret(piv, low2, e - t, d)


def ascending(b, e, cur):
    s = max(0, e - 100)
    h, l = b.h[s:e + 1], b.l[s:e + 1]
    piv = []                                                # 10%以上の振れだけを拾ったジグザグ（高値, 安値, …）
    hi = lo = 0
    down = False
    for i in range(1, len(h)):
        if not down:
            if h[i] >= h[hi]:
                hi = i
            elif l[i] <= h[hi] * 0.90:
                piv.append((hi, h[hi]))
                down, lo = True, i
        elif l[i] <= l[lo]:
            lo = i
        elif h[i] >= l[lo] * 1.10:
            piv.append((lo, l[lo]))
            down, hi = False, i
    if down:
        piv.append((lo, l[lo]))
    elif not piv or h[hi] >= piv[-2][1]:                    # 3つ目の高値をもう超えている
        return None
    if len(piv) < 6:
        return None
    (i1, h1), (_, l1), (_, h2), (_, l2), (i3, h3), (_, l3) = piv[-6:]
    n = len(h) - 1 - i1
    drops = (1 - l1 / h1, 1 - l2 / h2, 1 - l3 / h3)
    if not (h1 < h2 < h3 and l1 < l2 < l3 and 45 <= n <= 85 and max(drops) <= 0.20) or len(h) - 1 - i3 < 3:
        return None
    if h[i3 + 1:].max() > h3 or _rise(b, s + i1, 120) < 0.20:
        return None
    return _ret(h3, l3, n, max(drops))


def _weeks(b, e, cur, n):
    """cur の週より前の、直近 n 週の（始まり, 終わり）。間に空いた週があれば None。"""
    out, j = [], e
    while j >= 0 and b.wk[j] >= cur:
        j -= 1
    for k in range(1, n + 1):
        if j < 0 or b.wk[j] != cur - k:
            return None, 0
        z = j
        while j >= 0 and b.wk[j] == cur - k:
            j -= 1
        out.append((j + 1, z))
    return out[::-1], out[0][1]


def tight3(b, e, cur):
    w, z = _weeks(b, e, cur, 3)
    if not w or not b.ma200[e] < b.ma50[e] < b.c[e]:
        return None
    cl = b.c[[x[1] for x in w]]
    s = w[0][0]
    top, low = b.h[s:z + 1].max(), b.l[s:z + 1].min()
    if (cl.max() / cl.min() - 1 > 0.015 or top / low - 1 < 0.02 or not b.v[s:z + 1].mean() < b.v50[z]
            or b.h[z:e + 1].max() > top or top < 1.2 * b.l[max(0, s - 60):s + 1].min()):
        return None
    return _ret(top, low, e - s + 1, 1 - low / top)


def stroke(b, e, cur):
    w, z = _weeks(b, e, cur, 3)
    if not w or not b.c[e] > b.ma50[e]:
        return None
    (_, z0), (s1, z1), (s2, z2) = w
    r1, r2 = b.h[s1:z1 + 1].max() - b.l[s1:z1 + 1].min(), b.h[s2:z2 + 1].max() - b.l[s2:z2 + 1].min()
    top, low = b.h[s1:z2 + 1].max(), b.l[s2:z2 + 1].min()
    if (b.c[z1] / b.c[z0] - 1 < 0.10 or abs(b.c[z2] / b.c[z1] - 1) > 0.01 or r2 > r1 / 2 or r2 < 0.01 * b.c[z2]
            or b.v[s2:z2 + 1].mean() >= b.v[s1:z1 + 1].mean() or b.h[z2:e + 1].max() > top):
        return None
    return _ret(top, low, e - s1 + 1, 1 - low / top)


SHAPES = {"DB": double, "SA": saucer, "FB": flat, "SQ": square, "AB": ascending, "HF": flag, "T3": tight3, "SS": stroke}


def bars(df: pd.DataFrame) -> Bars:
    b = Bars(df)
    b.ma50 = df["Close"].astype(float).rolling(50).mean().to_numpy()
    b.wk = np.array([(d.toordinal() - 1) // 7 for d in pd.DatetimeIndex(df.index)])      # 月曜始まりの週番号
    return b


def find(b: Bars, e: int, cur: int, keys=SHAPES) -> dict:
    """e 日目までの値で、そろっている形。cur は判定する日の週番号。"""
    if e < 200 or not b.turn[e] >= MIN_TURNOVER:
        return {}
    out = {}
    for k in keys:
        if k != "DB" and not b.c[e] > b.ma200[e]:
            continue
        x = SHAPES[k](b, e, cur)
        if x:
            out[k] = x
    return out


def signals(df: pd.DataFrame) -> dict:
    """バックテスト用。{形: {上抜けた日: 損切りの基準になる安値}}"""
    b = bars(df)
    out = {k: {} for k in SHAPES}
    v50 = np.r_[np.nan, b.v50[:-1]]
    up = np.r_[False, b.c[1:] > b.h[:-1]]
    for i in np.flatnonzero((b.v >= VOLX * v50) & up):      # 粗いふるい（最後の判定は _strong）
        if i < 259:
            continue
        for k, x in find(b, i - 1, b.wk[i]).items():
            if _strong(b, i, x["pivot"]):
                out[k][int(i)] = x["low"]
    return out


def today(df: pd.DataFrame) -> list[dict]:
    """最新日の状態（アプリ用）。stage：break（今日上抜け）／form（形成中。買い場まで5%以内）"""
    if len(df) < 260:
        return []
    b, e = bars(df), len(df) - 1
    out = []
    brk = {k: x for k, x in find(b, e - 1, b.wk[e]).items() if _strong(b, e, x["pivot"])}
    nxt = b.wk[e] + (1 if pd.Timestamp(df.index[-1]).weekday() == 4 else 0)
    form = {k: x for k, x in find(b, e, nxt).items() if k not in brk and b.c[e] <= x["pivot"] <= b.c[e] * NEAR}
    for stage, xs in (("break", brk), ("form", form)):
        for k, x in xs.items():
            out.append({"k": k, "stage": stage, "pivot": round(x["pivot"], 1), "toPivot": round((x["pivot"] / b.c[e] - 1) * 100, 1),
                        "stop": round(max(x["pivot"] * 0.92, x["low"] * 0.99), 1), "days": x["days"],
                        "depth": round(x["depth"] * 100, 1), "volX": round(float(b.v[e] / b.v50[e - 1]), 2)})
    return out
