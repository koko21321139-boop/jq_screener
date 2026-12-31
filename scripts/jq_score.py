"""
新しいスコアの検証（J-Quants・自分専用）。前半の期間で「効く指標」を選んで組み立て、使っていない後半の期間で試す。

母集団：20日平均の売買代金1億円以上で、終値が200日線の上、50日線が200日線の上（上昇トレンド）の銘柄
測り方：20営業日ごとに、その日の引けまでに分かる値で指標を計算 → 翌日の始値で買い、20営業日後の終値で評価（対TOPIX）
        期間が重ならないので、同じ値動きを二重に数えない
指標  ：下の FEATURES の17個。株価・出来高・決算（前日までに開示済みの決算短信）だけ
選び方：前半（〜MID）で、指標の順位とその後の成績の順位相関（IC）の t 値が2以上（絶対値）のもの。似た指標（相関0.7超）は強い方だけ。最大8個
組み立て：選んだ指標の順位を、向きをそろえて同じ重みで足す（重みの調整はしない＝合わせ込みを避ける）
合格の基準（結果を見る前に決めたもの。後半の期間だけで判定）
  1. スコアの IC の t 値が2以上
  2. 上位20%の対TOPIXがプラスで、母集団の平均より20日あたり0.5%以上高い
  3. 上位20%が下位20%に勝った回が55%以上
結果は合言葉（JQ_PASS）で暗号化して data/score.enc.json に保存。公開ログには指標の成績も銘柄も出さない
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
import brev
import cup
import jq_api
import jq_backtest_b as bt
import jq_crypto
from jq_api import log

STEP = 20
FEATURES = {
    "mom12": "12か月の上昇率（直近1か月を除く）", "mom6": "6か月の上昇率", "mom3": "3か月の上昇率", "mom1": "1か月の上昇率",
    "high": "52週高値への近さ", "ext50": "50日線からの離れ", "vol": "値動きの荒さ（60日）", "calm": "値幅の縮み（20日÷60日）",
    "dry": "出来高の細り（10日÷50日）", "updown": "上げた日と下げた日の出来高の比（50日）", "rsline": "RSラインの高値への近さ",
    "size": "売買代金の大きさ", "eps": "四半期の純利益の伸び", "rev": "四半期の売上の伸び", "accel": "利益の伸びの加速",
    "fc": "会社予想の純利益の伸び", "upg": "30日以内の会社予想の修正率",
}
PRICE = list(FEATURES)[:12]


def price_features(g: pd.DataFrame, bench: pd.Series) -> pd.DataFrame:
    o, h, l, c, v = (g[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    ret = c.pct_change()
    m50, m200 = c.rolling(50).mean(), c.rolling(200).mean()
    turn = (c * v).rolling(20).mean()
    sd60 = ret.rolling(60).std()
    up = v.where(ret > 0, 0.0).rolling(50).sum()
    dn = v.where(ret < 0, 0.0).rolling(50).sum()
    rsl = c / bench.reindex(c.index).ffill()
    f = pd.DataFrame({
        "mom12": c.shift(21) / c.shift(252) - 1, "mom6": c / c.shift(126) - 1, "mom3": c / c.shift(63) - 1, "mom1": c / c.shift(21) - 1,
        "high": c / h.rolling(250, min_periods=200).max(), "ext50": c / m50 - 1, "vol": sd60, "calm": ret.rolling(20).std() / sd60,
        "dry": v.rolling(10).mean() / v.rolling(50).mean(), "updown": up / dn.replace(0, np.nan),
        "rsline": rsl / rsl.rolling(250, min_periods=200).max(), "size": turn})
    f["in"] = (turn >= brev.MIN_TURNOVER) & (c > m200) & (m50 > m200)
    return f.replace([np.inf, -np.inf], np.nan)


def fund_features(recs, d) -> dict:
    x = bt.fund_at(recs, d)
    e, up = x.get("epsYoYs") or [], x.get("rev")
    return {"eps": x.get("qEpsYoY"), "rev": x.get("qRevYoY"), "accel": e[-1] - e[-2] if len(e) >= 2 else None,
            "fc": x.get("fcNpYoY"), "upg": (up["chg"] if up else 0.0) if x else None}


def collect(p: pd.DataFrame, stocks: set, bench: pd.DataFrame, fins: dict):
    """（20営業日ごとの全銘柄の表、CH・DB・A の取引の表）"""
    cal = bench.index
    first = cal.searchsorted(pd.Timestamp(bt.FROM))
    reb = cal[np.arange(first, len(cal) - STEP - 1, STEP)]
    ends = dict(zip(reb, cal[np.arange(first, len(cal) - STEP - 1, STEP) + STEP]))
    nxt = dict(zip(cal[:-1], cal[1:]))
    rows, ev, errs, n = [], [], {}, 0
    bc = bench["Close"]
    for code, g in p.groupby("Code", sort=False):
        if code not in stocks or len(g) < 260:
            continue
        n += 1
        try:
            g = g.set_index("Date")
            f = price_features(g, bc)
            o, h, l, c = (g[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
            ix, ins, rec = g.index, f["in"].to_numpy(bool), fins.get(code)
            pos = ix.get_indexer(reb)
            for d, i in zip(reb, pos):
                if i < 252 or not ins[i]:
                    continue
                j = ix.searchsorted(nxt[d])                  # 翌営業日に寄らない（売買停止・上場廃止）なら買えない
                if j >= len(ix) or ix[j] != nxt[d] or not o[j] > 0:
                    continue
                k = ix.searchsorted(ends[d], side="right") - 1     # 途中で上場廃止なら最後の値
                rows.append({"date": d, "code": code, "ret": c[k] / o[j] - 1, **f.iloc[i][PRICE].to_dict(), **fund_features(rec, d)})
            # 実際の買いのサインに使えるか：CH・DB・A の取引（売買はバックテストと同じ：25日線割れ・損切り）
            ma25 = pd.Series(c).rolling(25).mean().to_numpy()
            lo15 = pd.Series(l).rolling(15).min().shift(1).to_numpy()
            ch, _ = cup.signals(g)
            db = bases.signals(g)["DB"]
            for kind, sig in (("CH", sorted(ch)), ("DB", sorted(db)), ("A", np.flatnonzero(bt.a_signals(g).to_numpy(bool)))):
                last = -10 ** 9
                for i in sig:
                    if i - last < bt.GAP or i >= len(c) - 1:
                        continue
                    last = i
                    if ix[i] < reb[0] or i < 252:
                        continue
                    lo = ch[i] if kind == "CH" else db[i] if kind == "DB" else lo15[i]
                    stop = min(max(c[i] * 0.92, lo * 0.99) if lo == lo else c[i] * 0.92, c[i] * 0.995)
                    r, held, _ = bt.trade(o, h, l, c, ma25, i, stop)
                    a, b = cal.get_indexer([ix[i], ix[i + held]])
                    ev.append({"kind": kind, "date": ix[i], "ret": r, "ex": r - (bc.iloc[b] / bc.iloc[a] - 1) * 100 if min(a, b) >= 0 else np.nan,
                               **f.iloc[i][PRICE].to_dict(), **fund_features(rec, ix[i])})
        except Exception as x:
            errs[type(x).__name__] = errs.get(type(x).__name__, 0) + 1
        if n % 1000 == 0:
            log(f"  計算 {n} 銘柄")
    if errs:
        log(f"計算できず飛ばした銘柄：{errs}")
        if sum(errs.values()) > n * 0.02:
            sys.exit("飛ばした銘柄が多すぎるため、結果を保存せずに止めます")
    t, e = pd.DataFrame(rows), pd.DataFrame(ev)
    mk = {d: bench["Close"].loc[ends[d]] / bench["Open"].loc[nxt[d]] - 1 for d in reb}
    t["ex"] = (t["ret"] - t["date"].map(mk)) * 100
    for x in (t, e):
        for k in FEATURES:
            x[k] = pd.to_numeric(x[k], errors="coerce")
    return t, e, reb


def ics(t: pd.DataFrame, col: str) -> pd.Series:
    """日ごとの順位相関（指標の順位 × その後の対TOPIX の順位）。"""
    x = t[["date", col, "ex"]].dropna()
    x = x[x.groupby("date")[col].transform("size") >= 30]
    if x.empty:
        return pd.Series(dtype=float)
    a = x.groupby("date")[col].rank()
    b = x.groupby("date")["ex"].rank()
    return pd.DataFrame({"d": x["date"], "a": a, "b": b}).groupby("d").apply(lambda q: q["a"].corr(q["b"]), include_groups=False).dropna()


def tstat(s: pd.Series) -> float:
    return float(s.mean() / s.std() * len(s) ** 0.5) if len(s) >= 5 and s.std() > 0 else 0.0


rd = lambda x, d=2: None if x is None or pd.isna(x) else round(float(x), d)


def study(t: pd.DataFrame, e: pd.DataFrame, reb, bench_up: pd.Series) -> dict:
    mid = pd.Timestamp(bt.MID)
    end_of = dict(zip(reb[:-1], reb[1:]))
    tr = t[t["date"].map(lambda d: end_of.get(d, pd.Timestamp.max) <= mid)]       # 評価期間が後半にかかる回は、前半に入れない
    te = t[t["date"] >= mid]
    feats = []
    for k, name in FEATURES.items():
        a, b = ics(tr, k), ics(te, k)
        feats.append({"key": k, "name": name, "ic1": rd(a.mean(), 3), "t1": rd(tstat(a), 1), "ic2": rd(b.mean(), 3), "t2": rd(tstat(b), 1)})
    rk = {k: t.groupby("date")[k].rank(pct=True) - 0.5 for k in FEATURES}
    chosen = []
    for f in sorted(feats, key=lambda f: -abs(f["t1"])):
        if abs(f["t1"]) < 2 or len(chosen) >= 8:
            break
        m = tr.index
        if all(abs(rk[f["key"]].loc[m].corr(rk[k].loc[m])) <= 0.7 for k, _ in chosen):
            chosen.append((f["key"], 1 if f["t1"] > 0 else -1))
    res = {"from": bt.FROM, "mid": bt.MID, "to": f"{reb[-1]:%Y-%m-%d}", "updated": datetime.now(bt.JST).isoformat(timespec="minutes"),
           "step": STEP, "n": len(t), "rounds": [int(tr["date"].nunique()), int(te["date"].nunique())], "features": feats,
           "chosen": [{"key": k, "name": FEATURES[k], "sign": s} for k, s in chosen], "ok": False}
    if not chosen:
        return res
    t = t.assign(score=sum(s * rk[k].fillna(0) for k, s in chosen))
    t["q"] = (t.groupby("date")["score"].rank(pct=True) * 5).apply(np.ceil).clip(1, 5)

    def block(x):
        w = x.groupby(["date", "q"])["ex"].mean().unstack()
        if w.empty or 5 not in w or 1 not in w:
            return None
        ic = ics(x, "score")
        return {"rounds": int(len(w)), "ic": rd(ic.mean(), 3), "t": rd(tstat(ic), 1), "q": [rd(w[k].mean()) if k in w else None for k in range(1, 6)],
                "all": rd(x.groupby("date")["ex"].mean().mean()), "beat": rd((w[5] > w[1]).mean() * 100, 0)}
    a, b = t[t.index.isin(tr.index)], t[t["date"] >= mid]
    up = b["date"].map(lambda d: bool(bench_up.get(d, False)))
    res["train"], res["test"] = block(a), block(b)
    res["testUp"], res["testDown"] = block(b[up]), block(b[~up])
    res["years"] = [{"y": int(y), **(block(x) or {})} for y, x in t.groupby(t["date"].dt.year)]
    z = res["test"]
    if z:
        res["checks"] = [bool(z["t"] >= 2), bool(z["q"][4] is not None and z["q"][4] > 0 and z["q"][4] - z["all"] >= 0.5), bool(z["beat"] >= 55)]
        res["ok"] = all(res["checks"])
    # 買いのサインの選別に使えるか：直前の測定日の分布の中での順位で点数を付け、後半の期間で上位・下位を比べる
    if len(e):
        dist = {d: x for d, x in t.groupby("date")}
        ds = np.array(sorted(dist))

        def sc(r):
            i = ds.searchsorted(r["date"].to_datetime64() if hasattr(r["date"], "to_datetime64") else r["date"], side="right") - 1
            if i < 0:
                return np.nan
            x, s = dist[pd.Timestamp(ds[i])], 0.0
            for k, sg in chosen:
                if r[k] == r[k]:
                    col = x[k].dropna()
                    if len(col):
                        s += sg * ((col <= r[k]).mean() - 0.5)
            return float((x["score"] <= s).mean() * 100)
        e = e[e["date"] >= mid].copy()
        e["pt"] = e.apply(sc, axis=1) if len(e) else []
        res["events"] = []
        for kind, name in (("CH", "カップウィズハンドル"), ("DB", "ダブルボトム"), ("A", "上昇トレンド中のブレイク")):
            x = e[(e["kind"] == kind) & e["pt"].notna()] if len(e) else e
            for lab, y in (("80点以上", x[x["pt"] >= 80]), ("50〜79点", x[(x["pt"] >= 50) & (x["pt"] < 80)]), ("50点未満", x[x["pt"] < 50])) if len(x) else ():
                lose = -y.loc[y["ret"] <= 0, "ret"].sum()
                res["events"].append({"sign": name, "band": lab, "n": int(len(y)), "win": rd((y["ret"] > 0).mean() * 100, 0), "mean": rd(y["ret"].mean()),
                                      "pf": rd(y.loc[y["ret"] > 0, "ret"].sum() / lose) if lose > 0 else None, "ex": rd(y["ex"].mean())})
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
    p = bt.panel(c)
    stocks = c["stocks"]
    bench = p[p["Code"] == bt.BENCH].set_index("Date")[["Open", "Close"]].astype(float)
    if bench.empty:
        sys.exit("TOPIX連動ETF（1306）の株価がありません")
    del c
    t, e, reb = collect(p, stocks, bench, fins)
    log(f"測定 {t['date'].nunique()} 回・のべ {len(t)} 銘柄、サイン {len(e)} 件")
    res = study(t, e, reb, bench["Close"] > bench["Close"].rolling(200).mean())
    bt.DATA.mkdir(exist_ok=True)
    (bt.DATA / "score.enc.json").write_text(json.dumps(jq_crypto.encrypt(res, bt.PASS)), encoding="utf-8")
    log("暗号化して保存しました（結果はアプリの「地合い」タブの一番下の「検証結果」で見られます）")


if __name__ == "__main__":
    main()
