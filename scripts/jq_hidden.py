"""
「隠れ上方修正」の検証（J-Quants・自分専用）：会社が予想を据え置いたのに、進み方から見て上振れしそうな銘柄を、決算の直後に買う。

条件（結果を見る前に固定。あとから動かさない）
  1 進み方：第1〜3四半期の決算で、営業利益の累計 ÷ その会社の過去の同じ四半期の割合（過去3年の中央値、2年以上必要）
     で出した「着地の見込み」が、会社の通期予想の 1.2 倍以上
  2 癖　　：直近3年度のうち2年度以上で、実績が期初の会社予想を上回った
  3 未反応：通期予想は据え置き（差1%未満）。決算への反応日の対TOPIXが 0% 超 8% 未満
売買：反応日の翌営業日の始値で買い、60営業日目の終値で売る。途中で-8%に触れたら損切り（寄りで下回れば始値）。往復費用 0.3%
合格の基準（4つすべて）
  A 100件以上あり、対TOPIXの平均がプラス　B 同じ月に決算を出した他の銘柄（同じ売買）を上回る
  C 前半・後半とも対TOPIXがプラス　　　　　D 利益の大きい上位5件を除いても対TOPIXがプラス
「条件1だけ」などの内訳は参考表示で、良いものを後から選ぶためではない。
結果は暗号化して data/hidden.enc.json に保存。公開ログに銘柄・成績は出さない
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jq_api
import jq_backtest_b as bt
import jq_crypto
from jq_api import log, num
from jq_check import boot

COST, HOLD, STOP = 0.3, 60, 0.08
UPSIDE, KEEP, REACT = 1.2, 0.01, (0.0, 8.0)
MIN_TURN = 3e7                                  # 20日平均売買代金（ほかの検証と同じ 3千万円）
QN = {"1Q": 1, "2Q": 2, "3Q": 3, "FY": 4}
RULES = ["100件以上あり、TOPIXに勝つ", "同じ月に決算を出した他の銘柄に勝つ", "前半・後半ともTOPIXに勝つ", "上位5件の勝ちを除いてもTOPIXに勝つ"]
rd = lambda x, d=2: None if x is None or pd.isna(x) else round(float(x), d)
D = date.fromisoformat


def forecasts(recs: list[dict]) -> dict:
    """対象年度の末日 → [(開示日, 営業利益の会社予想)]（開示の順）"""
    out = {}
    for r in recs:
        t = r.get("DocType") or ""
        if t.startswith("FY") and "FinancialStatements" in t:
            k, v = r.get("NxtFYEn"), num(r.get("NxFOP"))
        elif "FinancialStatements" in t or t == "EarnForecastRevision":
            k, v = r.get("CurFYEn"), num(r.get("FOP"))
        else:
            continue
        if k and v is not None:
            out.setdefault(k, []).append((r["DiscDate"], v))
    return out


def events(recs: list[dict]) -> list[dict]:
    """四半期決算ごとに、その時点までの開示だけで条件1・2と「据え置き」を判定する。recs は開示順。"""
    fc, act, ends, out = forecasts(recs), {}, {}, []
    for r in recs:
        n = QN.get(r.get("CurPerType"))
        if not n or "FinancialStatements" not in (r.get("DocType") or "") or not r.get("CurFYSt"):
            continue
        fy, op, day = r["CurFYSt"], num(r.get("OP")), r["DiscDate"]
        if (fy, n) in act:                      # 訂正などの再開示は使わない（最初の開示だけ）
            continue
        act[(fy, n)], ends[fy] = op, r.get("CurFYEn")
        fop = num(r.get("FOP"))
        if n == 4 or op is None or fop is None or fop <= 0:
            continue
        past = sorted((f for f in ends if f < fy and (D(fy) - D(f)).days >= 300 and act.get((f, 4)) is not None), reverse=True)[:3]
        sh = [act[(f, n)] / act[(f, 4)] for f in past if act[(f, 4)] > 0 and act.get((f, n)) is not None]
        sh = [x for x in sh if 0.05 <= x <= 1.5]
        first = [(act[(f, 4)], next((v for d, v in fc.get(ends[f], []) if d < f"{D(f) + timedelta(days=100)}"), None)) for f in past]
        beats = [a > v for a, v in first if v is not None]
        if len(sh) < 2 or len(beats) < 2:       # 過去の材料が足りない会社は、比べる側にも入れない
            continue
        mine = fc.get(r.get("CurFYEn"), [])
        prev = [v for d, v in mine if d < day]
        if not prev:
            continue
        today = [v for d, v in mine if d == day]
        implied = op / float(np.median(sh))
        lim = f"{D(day) + timedelta(days=100)}"
        out.append({"day": day, "time": r.get("DiscTime") or "", "n": n, "fye": r.get("CurFYEn"), "up": implied / fop,
                    "c1": implied >= UPSIDE * fop, "c2": sum(beats) >= 2,
                    "keep": all(abs(v - prev[-1]) < KEEP * abs(prev[-1]) for v in today) if prev[-1] else False,
                    # 答え合わせ用（売買の判定には使わない）：100日以内に会社が予想を1%以上引き上げたか
                    "raised": any(v >= fop * (1 + KEEP) for d, v in mine if day < d <= lim)})
    return out


def react_index(days: pd.DatetimeIndex, day: str, time: str) -> int:
    """決算への反応日。取引時間中（15:30、2024/11/4までは15:00より前）の開示は当日、それ以外は翌営業日。"""
    d = pd.Timestamp(day)
    close = "15:30" if day >= "2024-11-05" else "15:00"
    i = int(days.searchsorted(d))
    if i < len(days) and days[i] == d and not (time and time[:5] < close):
        i += 1
    return i


def trade(o, h, l, c, e: int):
    """e 日目の始値で買う。戻り値：(損益%, 保有日数, 理由)"""
    stop = o[e] * (1 - STOP)
    end = min(e + HOLD - 1, len(c) - 1)
    for i in range(e, end + 1):
        if l[i] <= stop:
            return (min(o[i], stop) / o[e] - 1) * 100, i - e, "stop"
    return (c[end] / o[e] - 1) * 100, end - e, "time" if end == e + HOLD - 1 else "delist"


def trades(p: pd.DataFrame, stocks: set, bench: pd.DataFrame, fins: dict) -> pd.DataFrame:
    days = bench.index
    bo, bc = bench["Open"].to_numpy(float), bench["Close"].to_numpy(float)
    out, errs, n = [], {}, 0
    for code, g in p.groupby("Code", sort=False):
        if code not in stocks or code not in fins or len(g) < 60:
            continue
        n += 1
        try:
            ev = [x for x in events(fins[code]) if x["day"] >= bt.FROM]
            if not ev:
                continue
            g = g.set_index("Date")
            o, h, l, c = (g[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
            turn = pd.Series(c * g["Volume"].to_numpy(float)).rolling(20).mean().to_numpy()
            spin = pd.Timestamp(bt.SPINOFF[code]) if code in bt.SPINOFF else None
            free = {True: -1, False: -1}
            for x in ev:
                k = react_index(days, x["day"], x["time"])
                if k < 1 or k + 1 + HOLD > len(days):     # 60日後まで見られない新しいものは入れない
                    continue
                i = g.index.get_indexer([days[k]])[0]
                if i < 20 or i + 1 >= len(c) or g.index[i + 1] != days[k + 1] or g.index[i - 1] != days[k - 1]:
                    continue
                if not turn[i - 1] >= MIN_TURN or not o[i + 1] > 0 or (h[i + 1] == l[i + 1] and o[i + 1] > c[i]):
                    continue                              # 売買代金が少ない／ストップ高で買えない
                re = (c[i] / c[i - 1] - bc[k] / bc[k - 1]) * 100
                sig = bool(x["c1"] and x["c2"] and x["keep"] and REACT[0] < re < REACT[1])
                if i <= free[sig]:                        # 同じ銘柄を持っている間は買い足さない
                    continue
                ret, held, why = trade(o, h, l, c, i + 1)
                j = days.get_loc(g.index[i + 1 + held])
                if spin is not None and g.index[i + 1] < spin <= days[j]:
                    continue
                free[sig] = i + 1 + held
                out.append({"code": code, "date": days[k + 1], "sig": sig, "c1": x["c1"], "c2": x["c2"], "c3": bool(x["keep"] and REACT[0] < re < REACT[1]),
                            "n": x["n"], "raised": x["raised"], "ret": ret - COST, "ex": ret - COST - (bc[j] / bo[k + 1] - 1) * 100, "held": held, "why": why})
        except Exception as ex:
            errs[type(ex).__name__] = errs.get(type(ex).__name__, 0) + 1
        if n % 1000 == 0:
            log(f"  計算 {n} 銘柄")
    if errs:
        log(f"計算できず飛ばした銘柄：{errs}")
        if sum(errs.values()) > n * 0.02:
            sys.exit("飛ばした銘柄が多すぎるため、結果を保存せずに止めます")
    t = pd.DataFrame(out, columns=["code", "date", "sig", "c1", "c2", "c3", "n", "raised", "ret", "ex", "held", "why"])
    base = t[~t["sig"].astype(bool)].groupby(t["date"].dt.to_period("M"))["ret"].mean()       # 同じ月の、条件を満たさなかった決算銘柄
    t["peer"] = t["ret"] - t["date"].dt.to_period("M").map(base).astype(float)
    return t


def stat(x: pd.DataFrame) -> dict:
    if not len(x):
        return {"n": 0}
    w, ls = x["ret"][x["ret"] > 0].sum(), -x["ret"][x["ret"] <= 0].sum()
    mid = pd.Timestamp(bt.MID)
    return {"n": int(len(x)), "win": rd((x["ret"] > 0).mean() * 100, 0), "mean": rd(x["ret"].mean()), "med": rd(x["ret"].median()), "pf": rd(w / ls) if ls > 0 else None,
            "ex": rd(x["ex"].mean()), "peer": rd(x["peer"].mean()), "h1": rd(x["ex"][x["date"] < mid].mean()), "h2": rd(x["ex"][x["date"] >= mid].mean()),
            "raised": rd(x["raised"].mean() * 100, 0), "stop": rd((x["why"] == "stop").mean() * 100, 0), "held": rd(x["held"].mean(), 0)}


def study(t: pd.DataFrame) -> dict:
    s = t[t["sig"].astype(bool)]
    z = stat(s)
    rest = s.drop(s["ret"].nlargest(5).index)
    pos = lambda v: bool(v is not None and not pd.isna(v) and v > 0)
    mid = pd.Timestamp(bt.MID)
    checks = [len(s) >= 100 and pos(s["ex"].mean()), pos(s["peer"].mean()), pos(s["ex"][s["date"] < mid].mean()) and pos(s["ex"][s["date"] >= mid].mean()),
              len(rest) > 0 and pos(rest["ex"].mean())]
    c1, c2, c3 = (t[k].astype(bool) for k in ("c1", "c2", "c3"))
    parts = [("決算を出した全銘柄", t), ("条件1だけ（進み方）", t[c1]), ("条件1＋2（癖）", t[c1 & c2]), ("条件1＋3（未反応）", t[c1 & c3]), ("3つすべて", s)]
    return {"checks": checks, "ok": all(checks), "all": z, "noTop5": stat(rest), "boot5": rd(boot(s)) if len(s) else None, "months": int(s["date"].dt.to_period("M").nunique()),
            "parts": [{"name": k, **stat(x)} for k, x in parts], "quarters": [{"name": f"第{q}四半期", **stat(s[s["n"] == q])} for q in (1, 2, 3)],
            "years": [{"name": str(y), **stat(x)} for y, x in s.groupby(s["date"].dt.year)]}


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
    del c
    bench = p[p["Code"] == bt.BENCH].set_index("Date")[["Open", "Close"]].astype(float).sort_index()
    if bench.empty:
        sys.exit("TOPIX連動ETF（1306）の株価がありません")
    t = trades(p, stocks, bench, fins)
    if t.empty or not t["sig"].any():
        sys.exit("当てはまる決算が1件もありません（営業利益の予想が取れていない可能性）")
    res = {"from": f"{t['date'].min():%Y-%m-%d}", "to": f"{p['Date'].max():%Y-%m-%d}", "mid": bt.MID, "cost": COST, "rules": RULES, **study(t),
           "updated": datetime.now(bt.JST).isoformat(timespec="minutes")}
    bt.DATA.mkdir(exist_ok=True)
    (bt.DATA / "hidden.enc.json").write_text(json.dumps(jq_crypto.encrypt(res, bt.PASS)), encoding="utf-8")
    log("暗号化して保存しました（結果はアプリの「地合い」タブの一番下の「検証結果」で見られます）")


if __name__ == "__main__":
    main()
