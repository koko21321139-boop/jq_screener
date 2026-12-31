"""
「初動」のサインの10年バックテスト（J-Quants・自分専用）：RS と業績で絞ると成績が良くなるかを測る。

  - サイン：B（底打ち反転・brev.py）、グランビル転換（granville.py）、ステージ1→2、200日線の回復、RSラインの先行、ポケットピボット、
            カップウィズハンドル（cup.py）と、ハンドルを待たずに前の高値を上抜けた場合（比較用）、
            A（上昇トレンド中のブレイク。毎日のアプリの「通過」＋ブレイクと同じ条件）
  - 絞り込み：なし／RS70以上／増益・黒字転換／両方／両方＋地合い上昇。A は「アプリの点数45点以上」も出す
      RS   ：その日の売買代金1億円以上の全銘柄（上場廃止も含む）の中での順位（アプリと同じ計算式）
      業績 ：シグナルの前日までに開示された決算短信だけで判定（当日の引け後の発表を先取りしない）
  - 期間：業績の前年比がそろう 2018-07 以降。すべての行を同じ期間でそろえる
  - 売買：シグナルの日の終値で買う。損切りは「買値-8%」と「もみ合い（カップではハンドル）の安値-1%」の高い方。
          25日線を終値で割ったらその日の終値で売る。保有日数の上限はない（比較用に60営業日で売った場合も出す）。手数料は含まない
          グランビルの3法則（G75*・G200*）は、損切りは買値-8%だけ、売りは「買いに使った線」の終値割れ。保有中は買い増さない
  - 比較用に、バイイングクライマックス（climax.py）が出たらその日の終値で売った場合も出す
  - グランビル以外のサインは、50日線割れまで持った場合（アプリの手仕舞い目安と同じ線）と、それにバイクラ売りを足した場合も出す
  - スピンオフの権利落ち（株価だけ下がり、分配された子会社株が計算に入らない）をまたぐ取引は除く
  - 株価・決算は .jqbt/（Actions のキャッシュ）に置き、次回は差分だけ取る
  - 結果は合言葉（JQ_PASS）で暗号化して data/backtest_b.enc.json に保存。公開ログに銘柄・成績は出さない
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
import climax
import cup
import bases
import granville
import jq_api
import jq_crypto
import jq_fins
from jq_api import code4, is_common, log

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = ROOT / ".jqbt"
JST = timezone(timedelta(hours=9))
PASS = os.environ.get("JQ_PASS", "").strip()
YEARS = float(os.environ.get("BT_YEARS") or 10)
FIELDS = {"AdjO": "Open", "AdjH": "High", "AdjL": "Low", "AdjC": "Close", "AdjVo": "Volume"}
BENCH = "1306"
FROM = os.environ.get("BT_FROM") or "2018-07-01"
MID = os.environ.get("BT_MID") or "2022-10-01"      # 前半・後半の境目
CAP = 60           # 比較用：この営業日数で売った場合
# スピンオフの権利落ち日（会社・証券会社・取引所の発表で確認できたもの）
SPINOFF = {"3134": "2025-10-30", "6676": "2024-09-27"}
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
    df = pd.DataFrame([{"Code": code4(r.get("Code")), **{v: r.get(k) for k, v in FIELDS.items()}}
                       for r in rows if is_common(r.get("Code"))])
    for k in FIELDS.values():
        df[k] = pd.to_numeric(df[k], errors="coerce").astype("float32")
    return df.dropna(subset=["Close"])


def update(c: dict, today: date):
    start = today - timedelta(days=int(YEARS * 365.25) + 10)
    want = [start + timedelta(days=k) for k in range((today - start).days + 1)]
    want = [d.isoformat() for d in want if d.weekday() < 5 and d.isoformat() not in c["days"]]
    log(f"株価：未取得 {len(want)} 日")
    old = [d for d, x in c["days"].items() if x is not None]      # 前回までに取った分（その時点の分割調整になっている）
    newest, split = max(old, default=""), {}
    for k, d in enumerate(want):
        rows = jq_api.get("/equities/bars/daily", {"date": d})
        if rows:
            c["days"][d] = day_frame(rows)
            if newest and d > newest:                 # 前回の取得より後の株式分割 → 古い株価をあとで調整し直す
                for r in rows:
                    f = jq_api.num(r.get("AdjFactor"))
                    if f and f != 1 and is_common(r.get("Code")):
                        split[code4(r.get("Code"))] = split.get(code4(r.get("Code")), 1.0) * f
        elif d < (today - timedelta(days=7)).isoformat():
            c["days"][d] = None      # 休日は None（次回また取りにいかない）。直近7日はまだ出ていないだけかもしれないので記録しない
        if k % 200 == 199 and not old:                # 分割の調整前に途中保存しない（2回目以降は最後にまとめて保存）
            save_cache(c)
            log(f"  {k + 1}/{len(want)}日")
    for d in old if split else []:
        x = c["days"][d]
        m = x["Code"].map(split)
        if m.notna().any():
            m = m.fillna(1.0).astype("float32")
            for col in ("Open", "High", "Low", "Close"):
                x[col] = x[col] * m
            x["Volume"] = x["Volume"] / m
    # 株式（ETF などを除く）の判定：半年ごとの銘柄一覧の業種コードで
    for y in range(int(YEARS) + 1):
        for m in (1, 7):
            d = date(today.year - y, m, 5).isoformat()
            if d < start.isoformat() or d in c.get("masters", set()):
                continue
            for x in jq_api.get("/equities/master", {"date": d}):
                if x.get("S33") not in (None, "", "9999") and is_common(x.get("Code")):
                    c["stocks"].add(code4(x["Code"]))
            c.setdefault("masters", set()).add(d)
    for x in jq_api.get("/equities/master"):
        if x.get("S33") not in (None, "", "9999") and is_common(x.get("Code")):
            c["stocks"].add(code4(x["Code"]))
    save_cache(c)


def update_fins(today: date) -> dict:
    """決算短信を日付ごとに約10年分。初回は約50分（1分60回の上限のため）。途中で止まっても続きから。"""
    path = CACHE / "fins.json.gz"
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            st = json.load(f)
    except Exception:
        st = {"last": None, "recs": {}}

    def save():
        CACHE.mkdir(exist_ok=True)
        with gzip.open(CACHE / "fins.tmp", "wt", encoding="utf-8", compresslevel=3) as f:
            json.dump(st, f, ensure_ascii=False, separators=(",", ":"))
        (CACHE / "fins.tmp").replace(path)

    start = date.fromisoformat(st["last"]) - timedelta(days=3) if st["last"] else today - timedelta(days=int(YEARS * 365.25) + 10)
    days = [start + timedelta(days=k) for k in range((today - start).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    log(f"決算：未取得 {len(days)} 日")
    seen = {k: {r["DiscNo"] for r in v} for k, v in st["recs"].items()}
    for k, d in enumerate(days):
        for r in jq_api.get("/fins/summary", {"date": d.isoformat()}):
            code, no = code4(r.get("Code")), r.get("DiscNo")
            if code and no not in seen.setdefault(code, set()):
                seen[code].add(no)
                st["recs"].setdefault(code, []).append({f: r.get(f, "") for f in jq_fins.KEEP})
        st["last"] = d.isoformat()
        if k % 200 == 199:
            save()
            log(f"  {k + 1}/{len(days)}日")
    save()
    return {k: sorted(v, key=lambda r: (r["DiscDate"], r.get("DiscTime") or "")) for k, v in st["recs"].items()}


def rs_table(p: pd.DataFrame, stocks: set) -> dict:
    """日ごとの RS 順位（1〜99）。アプリと同じ式（直近3か月を2倍に重み付けした1年の騰落率）。"""
    q = p[p["Code"].isin(stocks)]
    g = q.groupby("Code", sort=False)["Close"]
    c = q["Close"].astype(float)
    ch = lambda n: c / g.shift(n).astype(float) - 1
    raw = 2 * ch(63) + ch(126) + ch(189) + ch(252)
    turn = (c * q["Volume"].astype(float)).groupby(q["Code"], sort=False).rolling(20).mean().reset_index(level=0, drop=True)
    raw = raw.where(turn >= brev.MIN_TURNOVER)
    rs = (raw.groupby(q["Date"]).rank(pct=True) * 98 + 1).round()
    t = pd.DataFrame({"Code": q["Code"], "Date": q["Date"], "rs": rs}).dropna()
    return {code: x.set_index("Date")["rs"] for code, x in t.groupby("Code", sort=False)}


def fund_at(recs: list[dict] | None, d: pd.Timestamp) -> dict:
    """その日の前日までに開示された決算だけで計算した業績。"""
    day = d.date().isoformat()
    past = [r for r in recs or [] if r["DiscDate"] < day]
    try:
        return (jq_fins.compute(past, d.date()) if past else None) or {}
    except Exception:
        return {}


def app_score(g: pd.DataFrame, i: int, bench: pd.Series, rs: float, f: dict):
    """その日のアプリの点数（決算発表日までの日数の除外だけは、当時の予定日が分からないので入らない）。"""
    import notify
    import screen
    e = screen.evaluate(g.iloc[max(0, i - 419):i + 1], bench)
    if not e:
        return None
    return notify.long_score({**e, "rs": rs, "cs": {"C": f.get("C"), "A": f.get("A")}})


def panel(c: dict) -> pd.DataFrame:
    parts = []
    for d, df in c["days"].items():
        if df is not None and len(df):
            parts.append(df.assign(Date=pd.Timestamp(d)))
    p = pd.concat(parts, ignore_index=True)
    # 以前の版の取得データには、優先株などが普通株と同じ4桁コードで混ざっている。見分けられないので、その会社ごと除く
    mixed = set(p.loc[p.duplicated(["Code", "Date"]), "Code"])
    if mixed:
        log(f"優先株などと混ざっていて除いた銘柄：{len(mixed)}")
        p = p[~p["Code"].isin(mixed)]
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


def trade(o, h, l, c, ma, i: int, stop: float, cap: int | None = None, clx=None) -> tuple[float, int, str]:
    """i 日目の終値で買い、損切りか ma の終値割れで売る。cap は保有日数の上限（なければデータの最後の日の値で評価）。"""
    e = c[i]
    end = len(c) - 1 if cap is None else min(len(c) - 1, i + cap)
    for j in range(i + 1, end + 1):
        if o[j] <= stop:
            return (o[j] / e - 1) * 100, j - i, "stop"
        if l[j] <= stop:
            return (stop / e - 1) * 100, j - i, "stop"
        if clx is not None and clx[j]:
            return (c[j] / e - 1) * 100, j - i, "climax"
        if c[j] < ma[j]:
            return (c[j] / e - 1) * 100, j - i, "ma"
    return (c[end] / e - 1) * 100, end - i, "end"


def one_stock(code: str, g: pd.DataFrame, stocks: set, bench_up: pd.Series, bench_c: pd.Series, rs: dict, fins: dict) -> list[dict]:
    """1銘柄ぶんのシグナルと売買。kind：B・A・G1・S12・R200・RSL・PP"""
    out, t_from = [], pd.Timestamp(FROM)
    if code not in stocks or len(g) < 260:
        return []
    g = g.set_index("Date")
    f = brev.frame(g)
    fa = a_signals(g)
    fm = first_moves(g, bench_c)
    rsc = rs.get(code, pd.Series(dtype=float))
    o, h, l, c = (g[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    ma25 = f["ma25"].to_numpy(float)
    dates = g.index
    lo_prev = f["lo"].shift(1).to_numpy(float)
    lo15 = g["Low"].astype(float).rolling(15).min().shift(1).to_numpy(float)
    ch, cn = cup.signals(g)                      # カップウィズハンドル／ハンドルを待たない上抜け（値は損切りの基準になる安値）
    bs = bases.signals(g)                        # オニール流のベース8つ（bases.py。値は損切りの基準になる安値）
    line = {n: g["Close"].astype(float).rolling(n).mean().to_numpy(float) for n in (50, 75, 200)}
    gv = {f"G{n}{x}": s for n in (75, 200) for x, s in granville.laws(g, n).items()}
    vx = (g["Volume"].astype(float) / g["Volume"].astype(float).rolling(50).mean().shift(1)).to_numpy(float)
    clx = climax.signals(g).to_numpy(bool)
    spin = pd.Timestamp(SPINOFF[code]) if code in SPINOFF else None
    mask = lambda d: np.isin(np.arange(len(g)), list(d))
    for kind, sig in (("B", f["brk"].to_numpy(bool)), ("A", fa.to_numpy(bool)), ("G1", granville.frame(g)["sig"].to_numpy(bool)), ("CH", mask(ch)), ("CN", mask(cn)), *((k, mask(x)) for k, x in bs.items()), *fm.items(), *gv.items()):
        last, out_at = -10 ** 9, -1
        ma = line[int(kind[1:-1])] if kind in gv else ma25
        for i in np.flatnonzero(sig):
            if i - last < GAP or i <= out_at or i >= len(c) - 1:
                continue
            last = i
            if dates[i] < t_from:
                continue
            base_lo = (lo_prev[i] if kind == "B" else ch[i] if kind == "CH" else cn[i] if kind == "CN" else bs[kind][i] if kind in bs else lo15[i])
            stop = max(c[i] * 0.92, base_lo * 0.99) if base_lo == base_lo else c[i] * 0.92
            stop = c[i] * 0.92 if kind in gv else min(stop, c[i] * 0.995)
            r, held, why = trade(o, h, l, c, ma, i, stop)
            r60, held60, why60 = trade(o, h, l, c, ma, i, stop, CAP)
            rC, heldC, whyC = trade(o, h, l, c, ma, i, stop, clx=clx)
            alt = {}
            if kind in gv:
                out_at = i + held
            else:
                alt = {"L": trade(o, h, l, c, line[50], i, stop), "LC": trade(o, h, l, c, line[50], i, stop, clx=clx)}
            d = dates[i]
            if spin is not None and d < spin <= dates[i + max([held, *(x[1] for x in alt.values())])]:
                continue
            r20 = (c[min(i + 20, len(c) - 1)] / c[i] - 1) * 100
            bc = bench_c.reindex([d]).iloc[0] if d in bench_c.index else np.nan
            bi = bench_c.index.get_indexer([d])[0]
            b20 = (bench_c.iloc[min(bi + 20, len(bench_c) - 1)] / bc - 1) * 100 if bi >= 0 and bc == bc else np.nan
            def bh(n):                           # 同じ日に買って同じ日に売った TOPIX 連動ETF
                xi = bench_c.index.get_indexer([dates[i + n]])[0]
                return (bench_c.iloc[xi] / bc - 1) * 100 if bi >= 0 and xi >= 0 else np.nan
            fu = fund_at(fins.get(code), d)
            rk = float(rsc.get(d, np.nan))
            row = {"kind": kind, "code": code, "date": d, "ret": r, "held": held, "why": why, "r20": r20, "b20": b20,
                   "ex": r - bh(held), "ret60": r60, "held60": held60, "why60": why60, "ex60": r60 - bh(held60),
                   "retC": rC, "heldC": heldC, "whyC": whyC, "exC": rC - bh(heldC), "volX": vx[i], "rs": rk, "mkt": bool(bench_up.get(d, False)),
                   "good": bool((fu.get("qEpsYoY") or 0) > 0 or fu.get("npNote") == "黒字転換"), "hasFund": bool(fu)}
            for k, (ra, ha, wa) in alt.items():
                row.update({f"ret{k}": ra, f"held{k}": ha, f"why{k}": wa, f"ex{k}": ra - bh(ha)})
            row["score"] = app_score(g, i, bench_c, rk, fu) if kind == "A" and rk >= 70 else None
            out.append(row)
    return out


def run_trades(p: pd.DataFrame, stocks: set, bench_up: pd.Series, bench_c: pd.Series, rs: dict, fins: dict) -> list[dict]:
    out, errs, n = [], {}, 0
    for code, g in p.groupby("Code", sort=False):
        n += 1
        try:
            out += one_stock(code, g, stocks, bench_up, bench_c, rs, fins)
        except Exception as ex:                       # 1銘柄の想定外で全体を止めない（多ければ下で止める）
            k = type(ex).__name__
            errs[k] = errs.get(k, 0) + 1
        if n % 1000 == 0:
            log(f"  計算 {n} 銘柄")
    if errs:
        log(f"計算できず飛ばした銘柄：{errs}")
        if sum(errs.values()) > n * 0.02:
            sys.exit("飛ばした銘柄が多すぎるため、結果を保存せずに止めます")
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


SIGNS = [("CH", "カップウィズハンドル（ハンドルの上抜け）"), ("CN", "カップ（ハンドルを待たずに上抜け）"), *((k, f"ベース：{v}") for k, v in bases.NAMES.items()),
         ("B", "B 底打ち反転（出来高1.4倍）"), ("G75T", "グランビル① 転換（75日線）"), ("G75D", "グランビル② 一時割れから回復（75日線）"), ("G75R", "グランビル③ 線の手前で反発（75日線）"),
         ("G200T", "グランビル① 転換（200日線）"), ("G200D", "グランビル② 一時割れから回復（200日線）"), ("G200R", "グランビル③ 線の手前で反発（200日線）"),
         ("G1", "グランビル転換・旧版（75日線・出来高1.5倍・25日線割れで売り）"), ("S12", "ステージ1→2（150日線の上抜け）"), ("R200", "200日線の回復"),
         ("RSL", "RSラインの先行"), ("PP", "ポケットピボット（底から）"), ("A", "A 上昇トレンド中のブレイク")]


def summarize(tr: list[dict], p_to: str) -> dict:
    res = {"v": 3, "from": FROM, "to": p_to, "mid": MID, "updated": datetime.now(JST).isoformat(timespec="minutes"), "signs": []}
    t = pd.DataFrame(tr)
    if t.empty:
        return res
    t["year"] = t["date"].dt.year
    rd = lambda x, d=2: None if pd.isna(x) else round(float(x), d)
    for kind, label in SIGNS:
        x = t[t["kind"] == kind]
        if x.empty:
            continue
        rs, good = x["rs"] >= 70, x["good"]
        rows = [("絞り込みなし", x), ("RS70以上", x[rs]), ("増益・黒字転換", x[good]), ("両方", x[rs & good]),
                ("両方＋地合い上昇", x[rs & good & x["mkt"]])]
        if kind.startswith(("G75", "G200")):
            rows.append(("出来高1.5倍以上", x[x["volX"] >= 1.5]))
        rows.append(("比較：60日で売る", x.assign(ret=x["ret60"], held=x["held60"], why=x["why60"], ex=x["ex60"])))
        xc = x.assign(ret=x["retC"], held=x["heldC"], why=x["whyC"], ex=x["exC"])
        hit = x["whyC"] == "climax"
        if not kind.startswith(("G75", "G200")):
            for k, name in (("L", "比較：50日線割れで売る"), ("LC", "比較：50日線割れかバイクラで売る")):
                rows.append((name, x.assign(ret=x[f"ret{k}"], held=x[f"held{k}"], why=x[f"why{k}"], ex=x[f"ex{k}"])))
        rows += [("比較：バイクラでも売る", xc), ("バイクラ発生分：線割れまで保有", x[hit]), ("バイクラ発生分：その日に売る", xc[hit])]
        if kind == "A":
            sc = pd.to_numeric(x["score"])
            rows += [("アプリ45点以上", x[sc >= 45]), ("アプリ60点以上", x[sc >= 60])]
        out = []
        for name, sub in rows:
            s = stats(sub) or {"n": 0}
            if s["n"] >= 5:
                h1, h2 = sub[sub["date"] < MID], sub[sub["date"] >= MID]
                s.update(ex=rd(sub["ex"].mean()), h1=rd(h1["ret"].mean()), h2=rd(h2["ret"].mean()),
                         years=[{"y": int(y), "n": int(len(g)), "mean": rd(g["ret"].mean()), "ex": rd(g["ex"].mean()),
                                 "win": round(float((g["ret"] > 0).mean() * 100))} for y, g in sub.groupby("year")])
            out.append({**s, "name": name})
        res["signs"].append({"key": kind, "label": label, "rows": out,
                             "fund": round(float(x["hasFund"].mean() * 100))})
    w = t.sort_values("ret").drop_duplicates(["code", "date"]).head(8)
    res["worst"] = [{"code": r.code, "date": f"{r.date:%Y-%m-%d}", "ret": rd(r.ret, 1), "held": int(r.held), "kind": r.kind}
                    for r in w.itertuples()]
    return res


def main():
    if not jq_api.KEY or not PASS:
        sys.exit("JQUANTS_API_KEY と JQ_PASS の両方を Secret に登録してください")
    today = datetime.now(JST).date()
    c = load_cache()
    try:
        update(c, today)
    finally:
        save_cache(c)
    fins = update_fins(today)
    p = panel(c)
    log(f"株価：{p['Date'].min():%Y-%m-%d}〜{p['Date'].max():%Y-%m-%d}、{p['Code'].nunique()} 銘柄")
    b = p[p["Code"] == BENCH].set_index("Date")["Close"].astype(float)
    if b.empty:
        sys.exit("TOPIX連動ETF（1306）の株価がありません")
    bench_up = (b > b.rolling(200).mean())
    import notify
    notify.DATA = CACHE                       # 今日の開示リスト（増資など）で過去の点数を変えないため、空の場所を見せる
    notify.disc.cache_clear()
    rs = rs_table(p, c["stocks"])
    tr = run_trades(p, c["stocks"], bench_up, b, rs, fins)
    log(f"シグナル：のべ {len(tr)} 件")
    res = summarize(tr, f"{p['Date'].max():%Y-%m-%d}")
    DATA.mkdir(exist_ok=True)
    (DATA / "backtest_b.enc.json").write_text(json.dumps(jq_crypto.encrypt(res, PASS)), encoding="utf-8")
    log("暗号化して保存しました（結果はアプリの「地合い」タブの一番下の「検証結果」で見られます）")


if __name__ == "__main__":
    main()
