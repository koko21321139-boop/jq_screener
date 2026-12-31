"""
実戦の記録：カップウィズハンドルとダブルボトムの「上抜け」サインと、その後の損益を自動で記録する（J-Quants 版・自分専用）。

過去のデータは条件を選ぶときに何度も見ているので、本当の試験になるのは START 以降に新しく出るサインだけ。
  - 記録：サインが出た日のスクリーニングで、その日の RS・業績・地合い・値動きの静かさ・高値への近さを一緒に残す（あとから書き換えない）
  - 売買：バックテストと同じ。サインの日の終値で買い、損切り（買値-8% と 形の安値-1% の高い方）か25日線の終値割れで売る
          同じ銘柄・同じ形のサインは20営業日あける。手数料は含まない
  - 損益は毎回、最新の（分割調整後の）株価から計算し直す。上場廃止などで株価が取れなくなったら最後の値のまま残す
結果は暗号化して data/signals.enc.json に保存（jq_screen.py から呼ばれる）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import bases
import cup

START = "2027-01-04"
GAP = 20             # 営業日
LATE = 10            # 実行が抜けた日のサインも、10営業日以内なら拾う
MIN_N, DEADLINE = 30, "2027-06-30"      # 見直しの条件：決済30件か、この日
NAMES = {"CH": "カップウィズハンドル", "DB": "ダブルボトム"}


def outcome(df: pd.DataFrame, date: str, stop_ratio: float, bench: pd.Series) -> dict | None:
    """date の終値で買ったあとの結果。まだ持っている場合は最新の終値で評価。"""
    d = pd.Timestamp(date)
    if d not in df.index:
        return None
    i = df.index.get_loc(d)
    o, l, c = (df[k].to_numpy(float) for k in ("Open", "Low", "Close"))
    ma = df["Close"].astype(float).rolling(25).mean().to_numpy()
    e, stop = c[i], c[i] * stop_ratio
    j, px, why = len(c) - 1, c[-1], "open"
    for k in range(i + 1, len(c)):
        if o[k] <= stop:
            j, px, why = k, o[k], "stop"
        elif l[k] <= stop:
            j, px, why = k, stop, "stop"
        elif c[k] < ma[k]:
            j, px, why = k, c[k], "ma"
        else:
            continue
        break
    a, b = bench.get(d), bench.get(df.index[j])
    r = (px / e - 1) * 100
    return {"entry": round(e, 1), "px": round(px, 1), "ret": round(r, 2), "held": int(j - i), "why": why, "end": f"{df.index[j]:%Y-%m-%d}",
            "ex": round(r - (b / a - 1) * 100, 2) if a and b else None}


def update(log: dict | None, prices: dict, bench_key: str, info: dict, fund, market: str) -> dict:
    """info：{コード: スクリーニング結果の1銘柄}。fund(コード, 日付)：その前日までに開示された決算での業績。"""
    log = log or {"start": START, "items": []}
    items = log["items"]
    bdf = prices[bench_key]
    bench = bdf["Close"].astype(float)
    bma = bench.rolling(200).mean()
    first = max(pd.Timestamp(START), bench.index[-min(LATE, len(bench))])
    if bench.index[-1] >= pd.Timestamp(START):
        for t, df in prices.items():
            code = t.split(".")[0]
            it = info.get(code)
            if t == bench_key or not it or len(df) < 260 or df.index[-1] < first:
                continue
            sig = {"CH": cup.signals(df)[0], "DB": bases.signals(df)["DB"]}
            for kind, xs in sig.items():
                for i in sorted(xs):
                    d = df.index[i]
                    if d < first:
                        continue
                    near = [x for x in items if x["code"] == code and x["kind"] == kind
                            and abs(int(((df.index > min(d, pd.Timestamp(x["date"]))) & (df.index <= max(d, pd.Timestamp(x["date"])))).sum())) < GAP]
                    if near:
                        continue
                    c = float(df["Close"].iloc[i])
                    f = fund(code, d.date())
                    ret = df["Close"].astype(float).pct_change()
                    items.append({
                        "kind": kind, "code": code, "name": it.get("name", ""), "date": f"{d:%Y-%m-%d}",
                        "stopRatio": round(min(max(0.92, xs[i] * 0.99 / c), 0.995), 4), "rs": it.get("rs"),
                        "good": bool((f.get("qEpsYoY") or 0) > 0 or f.get("npNote") == "黒字転換") if f else None,
                        "vol": round(float(ret.iloc[max(0, i - 59):i + 1].std() * 100), 2),
                        "high": round((c / float(df["High"].astype(float).iloc[max(0, i - 249):i + 1].max()) - 1) * 100, 1),
                        "up200": bool(bench.get(d, np.nan) > bma.get(d, np.nan)), "market": market})
    for x in items:
        df = prices.get(f"{x['code']}.T")
        r = outcome(df, x["date"], x["stopRatio"], bench) if df is not None else None
        if r:
            x.update(r)
    items.sort(key=lambda x: (x["date"], x["code"]), reverse=True)
    log.update(asof=f"{bench.index[-1]:%Y-%m-%d}", minN=MIN_N, deadline=DEADLINE)
    return log
