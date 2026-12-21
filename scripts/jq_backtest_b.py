"""
B（底打ち反転・小ブレイク）の10年バックテスト（J-Quants・自分専用）。

  - 株価：J-Quants の日足を日付ごとに約10年分（その日に上場していた全銘柄＝上場廃止した銘柄も含む）
    初回は時間がかかる（1日1回の取得×約2,450日）。取れた分は Actions のキャッシュに置き、次回は差分だけ
  - 判定：brev.py（毎日のスクリーニングと同じ）。比較のため A（上昇トレンド中のブレイク。RSの条件は除く）も出す
  - 売買：シグナルの日の終値で買う。損切りは「買値-8%」と「もみ合いの安値-1%」の高い方。
          25日線を終値で割ったら翌日…ではなくその日の終値で売る。最長60営業日。手数料は含まない
  - 結果は合言葉（JQ_PASS）で暗号化して data/backtest_b.enc.json に保存（アプリの「底打ち」タブに表示）
    公開される実行ログには、銘柄・成績の数字を出さない
必要な Secret：JQUANTS_API_KEY、JQ_PASS
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brev
import jq_api
import jq_crypto
from jq_api import code4, log

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = ROOT / ".jqbt"
JST = timezone(timedelta(hours=9))
PASS = os.environ.get("JQ_PASS", "").strip()
YEARS = float(os.environ.get("BT_YEARS") or 10)
FIELDS = {"AdjO": "Open", "AdjH": "High", "AdjL": "Low", "AdjC": "Close", "AdjVo": "Volume"}
BENCH = "1306"
HOLD = 60
GAP = 20           # 同じ銘柄のシグナルは20営業日あける（続けて出たものは最初の1回だけ）


# ---------------- データ ----------------
def load_cache() -> dict:
    try:
        with gzip.open(CACHE / "bars.pkl.gz", "rb") as f:
            return pickle.load(f)
    except Exception:
        return {"days": {}, "stocks": set()}


def save_cache(c: dict):
    CACHE.mkdir(exist_ok=True)
    tmp = CACHE / "bars.tmp"
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump(c, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(CACHE / "bars.pkl.gz")


def day_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{"Code": code4(r.get("Code")), **{v: r.get(k) for k, v in FIELDS.items()}} for r in rows])
    for k in FIELDS.values():
        df[k] = pd.to_numeric(df[k], errors="coerce").astype("float32")
    return df.dropna(subset=["Close"])


def update(c: dict, today: date):
    start = today - timedelta(days=int(YEARS * 365.25) + 10)
    want = [start + timedelta(days=k) for k in range((today - start).days + 1)]
    want = [d.isoformat() for d in want if d.weekday() < 5 and d.isoformat() not in c["days"]]
    log(f"株価：未取得 {len(want)} 日")
    for k, d in enumerate(want):
        rows = jq_api.get("/equities/bars/daily", {"date": d})
        if rows:
            c["days"][d] = day_frame(rows)
        elif d < (today - timedelta(days=7)).isoformat():
            c["days"][d] = None      # 休日は None（次回また取りにいかない）。直近7日はまだ出ていないだけかもしれないので記録しない
        if k % 200 == 199:
            save_cache(c)
            log(f"  {k + 1}/{len(want)}日")
    # 株式（ETF などを除く）の判定：半年ごとの銘柄一覧の業種コードで
    for y in range(int(YEARS) + 1):
        for m in (1, 7):
            d = date(today.year - y, m, 5).isoformat()
            if d < start.isoformat() or d in c.get("masters", set()):
                continue
            for x in jq_api.get("/equities/master", {"date": d}):
                if x.get("S33") not in (None, "", "9999"):
                    c["stocks"].add(code4(x["Code"]))
            c.setdefault("masters", set()).add(d)
    for x in jq_api.get("/equities/master"):
        if x.get("S33") not in (None, "", "9999"):
            c["stocks"].add(code4(x["Code"]))
    save_cache(c)


def panel(c: dict) -> pd.DataFrame:
    parts = []
    for d, df in c["days"].items():
        if df is not None and len(df):
            parts.append(df.assign(Date=pd.Timestamp(d)))
    p = pd.concat(parts, ignore_index=True)
    return p.sort_values(["Code", "Date"]).reset_index(drop=True)


# ---------------- シグナルと売買 ----------------
def a_signals(df: pd.DataFrame) -> pd.Series:
    """比較用の A：上昇トレンド（トレンドテンプレートの RS 以外）中の20日高値ブレイク（出来高1.5倍・上半分引け）。"""
    o, h, l, c, v = (df[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    m50, m150, m200 = (c.rolling(n).mean() for n in (50, 150, 200))
    hi52, lo52 = h.rolling(250, min_periods=200).max(), l.rolling(250, min_periods=200).min()
    tt = ((c > m150) & (c > m200) & (m150 > m200) & (m200 > m200.shift(20)) & (m50 > m150) & (c > m50)
          & (c >= lo52 * 1.3) & (c >= hi52 * 0.75))
    piv = h.shift(1).rolling(20).max()
    pos = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    turn = (c * v).rolling(20).mean() >= brev.MIN_TURNOVER
    return (tt & (c > piv) & (c <= piv * 1.05) & (v >= 1.5 * v.rolling(50).mean().shift(1)) & (pos >= 0.5) & turn).fillna(False)


def first_moves(df: pd.DataFrame, bench: pd.Series) -> dict:
    """「初動」のサイン（B 以外）。どれも売買代金1億円以上・まだ本格的な上昇トレンド（A）ではない銘柄。"""
    o, h, l, c, v = (df[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    m10, m50, m150, m200 = (c.rolling(n).mean() for n in (10, 50, 150, 200))
    v50 = v.rolling(50).mean().shift(1)
    pos = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    turn = (c * v).rolling(20).mean() >= brev.MIN_TURNOVER
    stage2 = (c > m150) & (c > m200) & (m150 > m200) & (m200 > m200.shift(20))
    early = turn & ~stage2.shift(1, fill_value=False)
    strong = (v >= 1.5 * v50) & (pos >= 0.5)
    # ステージ1→2：100日のうち60日以上150日線の下にいた銘柄が、横ばい〜上向きに変わった150日線を出来高を伴って上抜け
    below150 = (c < m150).astype(float).shift(1).rolling(100).sum() >= 60
    s12 = early & below150 & (c > m150) & (c.shift(1) <= m150.shift(1)) & (m150 >= m150.shift(10)) & strong
    # 200日線の回復：80日のうち60日以上200日線の下にいた銘柄が、出来高を伴って初めて200日線の上で引ける
    below200 = (c < m200).astype(float).shift(1).rolling(80).sum() >= 60
    r200 = early & below200 & (c > m200) & (c.shift(1) <= m200.shift(1)) & strong
    # RSラインの先行：指数に対する相対株価が52週高値なのに、株価は52週高値から10%以上下（株価より先に強くなった）
    b = bench.reindex(c.index).ffill()
    rsl = c / b
    rs_new = (rsl >= rsl.rolling(250, min_periods=200).max()) & (rsl.shift(1) < rsl.shift(1).rolling(250, min_periods=200).max())
    rslead = early & rs_new & (c <= h.rolling(250, min_periods=200).max() * 0.9) & (c > m50)
    # ポケットピボット：上げた日の出来高が、直近10日の下げた日の最大出来高を上回る（10日線・50日線の上）
    dn = v.where(c.diff() < 0).shift(1).rolling(10, min_periods=1).max()
    pocket = early & (c > c.shift(1)) & (v > dn) & (c >= m10) & (c >= m50) & (l.rolling(60).min() <= h.rolling(250, min_periods=200).max() * 0.8)
    return {k: x.fillna(False).to_numpy(bool) for k, x in (("S12", s12), ("R200", r200), ("RSL", rslead), ("PP", pocket))}


def trade(o, h, l, c, ma25, i: int, stop: float) -> tuple[float, int, str]:
    """i 日目の終値で買い、損切り・25日線割れ・最長60日で売る。（損益%、保有日数、理由）"""
    e = c[i]
    end = min(len(c) - 1, i + HOLD)
    for j in range(i + 1, end + 1):
        if o[j] <= stop:
            return (o[j] / e - 1) * 100, j - i, "stop"
        if l[j] <= stop:
            return (stop / e - 1) * 100, j - i, "stop"
        if c[j] < ma25[j]:
            return (c[j] / e - 1) * 100, j - i, "ma25"
    return (c[end] / e - 1) * 100, end - i, "time"


def run_trades(p: pd.DataFrame, stocks: set, bench_up: pd.Series, bench_c: pd.Series) -> list[dict]:
    """シグナルごとに売買をまねる。kind：B・A（参考）・S12・R200・RSL・PP（初動のサイン）"""
    out = []
    for code, g in p.groupby("Code", sort=False):
        if code not in stocks or len(g) < 260:
            continue
        g = g.set_index("Date")
        try:
            f = brev.frame(g, volx=1.2)
            fa = a_signals(g)
            fm = first_moves(g, bench_c)
        except Exception:
            continue
        o, h, l, c = (g[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        ma25 = f["ma25"].to_numpy(float)
        dates = g.index
        lo_prev = f["lo"].shift(1).to_numpy(float)
        lo15 = g["Low"].astype(float).rolling(15).min().shift(1).to_numpy(float)
        for kind, sig in (("B", f["brk"].to_numpy(bool)), ("A", fa.to_numpy(bool)), *fm.items()):
            last = -10 ** 9
            for i in np.flatnonzero(sig):
                if i - last < GAP or i >= len(c) - 1:
                    continue
                last = i
                base_lo = lo_prev[i] if kind == "B" else lo15[i]
                stop = max(c[i] * 0.92, base_lo * 0.99) if base_lo == base_lo else c[i] * 0.92
                stop = min(stop, c[i] * 0.995)
                r, held, why = trade(o, h, l, c, ma25, i, stop)
                d = dates[i]
                r20 = (c[min(i + 20, len(c) - 1)] / c[i] - 1) * 100
                bc = bench_c.reindex([d]).iloc[0] if d in bench_c.index else np.nan
                bi = bench_c.index.get_indexer([d])[0]
                b20 = (bench_c.iloc[min(bi + 20, len(bench_c) - 1)] / bc - 1) * 100 if bi >= 0 and bc == bc else np.nan
                out.append({"kind": kind, "date": d, "ret": r, "held": held, "why": why, "r20": r20, "b20": b20,
                            "volX": float(f["volX"].iloc[i]) if kind == "B" else np.nan,
                            "above200": bool(c[i] > f["ma200"].iloc[i]) if f["ma200"].iloc[i] == f["ma200"].iloc[i] else False,
                            "mkt": bool(bench_up.get(d, False))})
    return out


def stats(t: pd.DataFrame) -> dict | None:
    if len(t) < 5:
        return {"n": int(len(t))} if len(t) else None
    r = t["ret"]
    win, lose = r[r > 0], r[r <= 0]
    pf = win.sum() / -lose.sum() if lose.sum() < 0 else None
    rd = lambda x, d=1: None if x is None or pd.isna(x) else round(float(x), d)
    return {"n": int(len(t)), "win": rd((r > 0).mean() * 100, 0), "mean": rd(r.mean(), 2), "median": rd(r.median(), 2),
            "avgWin": rd(win.mean()), "avgLoss": rd(lose.mean()), "worst": rd(r.min()), "best": rd(r.max()),
            "pf": rd(pf, 2), "held": rd(t["held"].mean(), 0), "stopRate": rd((t["why"] == "stop").mean() * 100, 0),
            "r20": rd(t["r20"].mean(), 2), "b20": rd(t["b20"].mean(), 2)}


def summarize(tr: list[dict], p_from: str, p_to: str) -> dict:
    t = pd.DataFrame(tr)
    if t.empty:
        return {"from": p_from, "to": p_to, "variants": []}
    t["year"] = pd.to_datetime(t["date"]).dt.year
    B = t[t["kind"] == "B"]
    B14 = B[B["volX"] >= 1.4]
    variants = [
        ("b14", "B 本命（出来高1.4倍以上）", B14),
        ("b12", "B 出来高1.2倍以上（GPTの案）", B),
        ("b14up", "B 本命＋地合いが上昇（TOPIXが200日線の上）", B14[B14["mkt"]]),
        ("b14dn", "B 本命＋地合いが弱い（TOPIXが200日線の下）", B14[~B14["mkt"]]),
        ("b14a200", "B 本命のうち、株価が200日線の上", B14[B14["above200"]]),
        ("b14b200", "B 本命のうち、株価が200日線の下", B14[~B14["above200"]]),
        ("s12", "初動：ステージ1→2（150日線の上抜け）", t[t["kind"] == "S12"]),
        ("r200", "初動：200日線の回復", t[t["kind"] == "R200"]),
        ("rsl", "初動：RSラインの先行", t[t["kind"] == "RSL"]),
        ("pp", "初動：ポケットピボット（底から）", t[t["kind"] == "PP"]),
        ("s12up", "初動：ステージ1→2＋地合いが上昇", t[(t["kind"] == "S12") & t["mkt"]]),
        ("rslup", "初動：RSラインの先行＋地合いが上昇", t[(t["kind"] == "RSL") & t["mkt"]]),
        ("a", "A 参考：上昇トレンド中のブレイク（RS条件なし）", t[t["kind"] == "A"]),
    ]
    out = []
    for k, label, sub in variants:
        s = stats(sub)
        if s:
            s.update(key=k, label=label,
                     years=[{"y": int(y), "n": int(len(g)), "mean": round(float(g["ret"].mean()), 2),
                             "win": round(float((g["ret"] > 0).mean() * 100))} for y, g in sub.groupby("year")])
            out.append(s)
    return {"from": p_from, "to": p_to, "updated": datetime.now(JST).isoformat(timespec="minutes"), "variants": out}


def main():
    if not jq_api.KEY or not PASS:
        sys.exit("JQUANTS_API_KEY と JQ_PASS の両方を Secret に登録してください")
    today = datetime.now(JST).date()
    c = load_cache()
    try:
        update(c, today)
    finally:
        save_cache(c)
    p = panel(c)
    log(f"株価：{p['Date'].min():%Y-%m-%d}〜{p['Date'].max():%Y-%m-%d}、{p['Code'].nunique()} 銘柄")
    b = p[p["Code"] == BENCH].set_index("Date")["Close"].astype(float)
    if b.empty:
        sys.exit("TOPIX連動ETF（1306）の株価がありません")
    bench_up = (b > b.rolling(200).mean())
    tr = run_trades(p, c["stocks"], bench_up, b)
    log(f"シグナル：のべ {len(tr)} 件")
    res = summarize(tr, f"{p['Date'].min():%Y-%m-%d}", f"{p['Date'].max():%Y-%m-%d}")
    DATA.mkdir(exist_ok=True)
    (DATA / "backtest_b.enc.json").write_text(json.dumps(jq_crypto.encrypt(res, PASS)), encoding="utf-8")
    log("暗号化して保存しました（結果はアプリの「底打ち」タブで見られます）")


if __name__ == "__main__":
    main()
