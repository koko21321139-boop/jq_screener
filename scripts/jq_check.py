"""
偏りの検査（J-Quants・自分専用）：平均の良さが「少数の大勝ち」や「特定の時期」だけで作られていないかを調べる。

対象（どれも RS70以上＋増益・黒字転換）：グランビル① 転換（200日線）、カップウィズハンドル、ダブルボトム
売買はバックテストと同じ。往復 0.3% の費用（手数料・約定のずれ）を引いてから判定する。
合格の基準（結果を見る前に決めたもの。すべて満たせば合格）
  1. 利益の大きい上位5件を除いても、平均がプラスで TOPIX を上回る
  2. 一番成績に貢献した四半期を除いても、平均がプラスで TOPIX を上回る
  3. 5件以上ある年のうち、60%以上で TOPIX を上回る
  4. 月ごとにまとめて引き直した平均（対TOPIX）の、下から5%の値がプラス（同じ時期に固まったサインを、1件ずつ独立とは数えない）
結果は合言葉（JQ_PASS）で暗号化して data/check.enc.json に保存。公開ログには成績も銘柄も出さない
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bases
import cup
import granville
import jq_api
import jq_backtest_b as bt
import jq_crypto
from jq_api import log

COST = 0.3
KINDS = {"G200T": "グランビル① 転換（200日線）", "CH": "カップウィズハンドル", "DB": "ダブルボトム"}
RULES = ["大勝ち5件を除いてもプラス", "最良の四半期を除いてもプラス", "60%以上の年でTOPIX超え", "月ごとの引き直しで下位5%もプラス"]
rd = lambda x, d=2: None if x is None or pd.isna(x) else round(float(x), d)


def trades(p: pd.DataFrame, stocks: set, bench: pd.Series, up: pd.Series, rs: dict, fins: dict) -> pd.DataFrame:
    out, errs, n, t0 = [], {}, 0, pd.Timestamp(bt.FROM)
    for code, g in p.groupby("Code", sort=False):
        if code not in stocks or len(g) < 260 or code not in rs:
            continue
        n += 1
        try:
            g = g.set_index("Date")
            o, h, l, c = (g[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
            s = g["Close"].astype(float)
            m25, m200 = s.rolling(25).mean().to_numpy(), s.rolling(200).mean().to_numpy()
            ch, db, r = cup.signals(g)[0], bases.signals(g)["DB"], rs[code]
            spin = pd.Timestamp(bt.SPINOFF[code]) if code in bt.SPINOFF else None
            for kind, sig, ma, low in (("G200T", np.flatnonzero(granville.laws(g, 200)["T"]), m200, None), ("CH", sorted(ch), m25, ch), ("DB", sorted(db), m25, db)):
                last, free = -10 ** 9, -1
                for i in sig:
                    if i - last < bt.GAP or i <= free or i >= len(c) - 1:
                        continue
                    last = i
                    d = g.index[i]
                    if d < t0:
                        continue
                    stop = c[i] * 0.92 if low is None else min(max(c[i] * 0.92, low[i] * 0.99), c[i] * 0.995)
                    ret, held, why = bt.trade(o, h, l, c, ma, i, stop)
                    if low is None:
                        free = i + held
                    if spin is not None and d < spin <= g.index[i + held] or not float(r.get(d, 0)) >= 70:
                        continue
                    f = bt.fund_at(fins.get(code), d)
                    if not ((f.get("qEpsYoY") or 0) > 0 or f.get("npNote") == "黒字転換"):
                        continue
                    a, b = bench.get(d), bench.get(g.index[i + held])
                    out.append({"kind": kind, "code": code, "date": d, "ret": ret - COST, "ex": ret - COST - (b / a - 1) * 100 if a and b else np.nan,
                                "held": held, "why": why, "up": bool(up.get(d, False))})
        except Exception as x:
            errs[type(x).__name__] = errs.get(type(x).__name__, 0) + 1
        if n % 1000 == 0:
            log(f"  計算 {n} 銘柄")
    if errs:
        log(f"計算できず飛ばした銘柄：{errs}")
        if sum(errs.values()) > n * 0.02:
            sys.exit("飛ばした銘柄が多すぎるため、結果を保存せずに止めます")
    return pd.DataFrame(out, columns=["kind", "code", "date", "ret", "ex", "held", "why", "up"])


def boot(t: pd.DataFrame, times: int = 5000) -> float | None:
    """月をひとまとまりとして引き直した、平均（対TOPIX）の下から5%の値。"""
    g = t.dropna(subset=["ex"]).groupby(t["date"].dt.to_period("M"))["ex"].agg(["sum", "count"]).to_numpy(float)
    if len(g) < 10:
        return None
    x = g[np.random.default_rng(0).integers(0, len(g), (times, len(g)))].sum(axis=1)
    return float(np.percentile(x[:, 0] / x[:, 1], 5))


def check(t: pd.DataFrame) -> dict:
    m = lambda x: {"n": int(len(x)), "mean": rd(x["ret"].mean()), "ex": rd(x["ex"].mean()), "win": rd((x["ret"] > 0).mean() * 100, 0) if len(x) else None}
    res = {**m(t), "ok": False}
    if len(t) < 30:
        return res
    q = t["date"].dt.to_period("Q").astype(str)
    contrib = t.groupby(q)["ret"].sum()
    best = contrib.idxmax()
    top5 = t["ret"].nlargest(5)
    a, b = t.drop(top5.index), t[q != best]
    years = [{"y": int(y), **m(x)} for y, x in t.groupby(t["date"].dt.year)]
    big = [y for y in years if y["n"] >= 5 and y["ex"] is not None]
    lo = boot(t)
    lose, run, worst = (t.sort_values("date")["ret"] <= 0).to_list(), 0, 0
    for x in lose:
        run = run + 1 if x else 0
        worst = max(worst, run)
    good = lambda x: bool(x["ret"].mean() > 0 and x["ex"].mean() > 0)
    checks = [good(a), good(b), bool(big and sum(y["ex"] > 0 for y in big) / len(big) >= 0.6), bool(lo is not None and lo > 0)]
    res.update(noTop5=m(a), noBestQ={**m(b), "q": best, "qn": int((q == best).sum())}, top5=[rd(x, 0) for x in top5],
               yearsUp=f"{sum(y['ex'] > 0 for y in big)}/{len(big)}", boot5=rd(lo), months=int(t["date"].dt.to_period("M").nunique()),
               streak=worst, open=int((t["why"] == "end").sum()), up=m(t[t["up"]]), down=m(t[~t["up"]]), years=years,
               quarters=[{"q": k, "n": int(v), "sum": rd(contrib[k], 0)} for k, v in q.value_counts().head(5).items()], checks=checks, ok=all(checks))
    return res


def main():
    if not jq_api.KEY or not bt.PASS:
        sys.exit("JQUANTS_API_KEY と JQ_PASS の両方を Secret に登録してください")
    today = datetime.now(bt.JST).date()
    c = bt.load_cache()
    try:
        bt.update(c, today)
    finally:
        bt.save_cache(c)
    fins = bt.update_fins(today)
    p, stocks = bt.panel(c), c["stocks"]
    bench = p[p["Code"] == bt.BENCH].set_index("Date")["Close"].astype(float)
    if bench.empty:
        sys.exit("TOPIX連動ETF（1306）の株価がありません")
    del c
    t = trades(p, stocks, bench, bench > bench.rolling(200).mean(), bt.rs_table(p, stocks), fins)
    res = {"from": bt.FROM, "to": f"{p['Date'].max():%Y-%m-%d}", "cost": COST, "rules": RULES,
           "updated": datetime.now(bt.JST).isoformat(timespec="minutes"), "kinds": [{"key": k, "name": v, **check(t[t["kind"] == k])} for k, v in KINDS.items()]}
    bt.DATA.mkdir(exist_ok=True)
    (bt.DATA / "check.enc.json").write_text(json.dumps(jq_crypto.encrypt(res, bt.PASS)), encoding="utf-8")
    log("暗号化して保存しました（結果はアプリの「地合い」タブの一番下の「検証結果」で見られます）")


if __name__ == "__main__":
    main()
