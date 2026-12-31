"""
J-Quants 版スクリーニング（自分専用）。

  1. 銘柄一覧・株価（調整後の四本値）・TOPIX連動ETF（1306）を J-Quants から取る（キャッシュして毎日の差分だけ）
  2. 決算短信と決算発表予定日から業績の指標を計算（jq_fins.py）
  3. 判定は screen.py（Yahoo 版と同じ。バックテストで確かめたトレンドテンプレート・VCP・RS など）をそのまま使う
  4. 結果を合言葉（JQ_PASS）で暗号化して data/screen.enc.json・data/history.enc.json に保存する

J-Quants の規約上、データ（と、それから作った分析結果）を他人が見られる形で置けないので、
公開リポジトリには暗号化したものだけを置く。作業用のファイルは .jqwork/（コミットしない）に置き、
公開される実行ログにも銘柄ごとの数字は出さない。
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

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jq_api
import jq_crypto
import jq_fins
from jq_api import code4, is_common, log

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = ROOT / ".jqwork"          # screen.py の作業場所（暗号化前のファイル。コミットしない）
CACHE = ROOT / ".jqcache"        # J-Quants の生データ（Actions のキャッシュ。公開されない）
JST = timezone(timedelta(hours=9))
PASS = os.environ.get("JQ_PASS", "").strip()
PRICE_DAYS = int(os.environ.get("JQ_PRICE_DAYS") or 760)   # 株価の初回取得：約2年（200日線・52週・RSに足りる量）
BENCH = "1306"                   # TOPIX連動ETF（地合い・RSライン用。Yahoo 版と同じ）
FIELDS = {"AdjO": "Open", "AdjH": "High", "AdjL": "Low", "AdjC": "Close", "AdjVo": "Volume"}
MARKETS = {"プライム", "スタンダード", "グロース"}


# ---------------- 暗号化した前回分の読み書き ----------------
ENC = {"screen.json": "screen.enc.json", "history.json": "history.enc.json", "signals.json": "signals.enc.json"}


def restore_work():
    """前回の結果（暗号化）を作業場所に戻す。新規通過・連続日数の判定に使う。"""
    WORK.mkdir(exist_ok=True)
    for plain, enc in ENC.items():
        p = DATA / enc
        if p.exists():
            try:
                (WORK / plain).write_text(json.dumps(jq_crypto.decrypt(json.loads(p.read_text()), PASS),
                                                     ensure_ascii=False), encoding="utf-8")
            except Exception as e:
                log(f"前回の {enc} を開けませんでした（合言葉を変えた？）。最初から作ります", type(e).__name__)


def seal_work():
    DATA.mkdir(exist_ok=True)
    for plain, enc in ENC.items():
        p = WORK / plain
        if p.exists():
            box = jq_crypto.encrypt(json.loads(p.read_text(encoding="utf-8")), PASS)
            (DATA / enc).write_text(json.dumps(box), encoding="utf-8")


# ---------------- 銘柄一覧 ----------------
PREF: set = set()      # 優先株なども上場している会社の4桁コード


def universe_from_master(today: date) -> dict:
    rows = jq_api.get("/equities/master", {"date": today.isoformat()}) or jq_api.get("/equities/master")
    stocks = {}
    for x in rows:
        if not is_common(x.get("Code")):              # 優先株など：普通株と4桁コードが重なるので除く
            PREF.add(code4(x["Code"]))
            continue
        mk = x.get("MktNm")
        if mk not in MARKETS or x.get("S33") in (None, "", "9999"):
            continue
        sc = x.get("ScaleCat") or ""
        stocks[code4(x["Code"])] = {"name": x.get("CoName", ""), "sector": x.get("S33Nm", ""), "market": mk,
                                    "scale": sc.replace("TOPIX ", "") if sc.startswith("TOPIX") else ""}
    if len(stocks) < int(os.environ.get("JQ_MIN_STOCKS") or 1000):
        sys.exit(f"銘柄一覧が {len(stocks)} 社しか取れませんでした")
    log(f"銘柄一覧 {len(stocks)} 社")
    return {"updated": today.isoformat(), "stocks": stocks}


# ---------------- 株価（キャッシュ＋差分） ----------------
def load_bars() -> pd.DataFrame:
    try:
        with gzip.open(CACHE / "bars.pkl.gz", "rb") as f:
            return pickle.load(f)
    except Exception:
        return pd.DataFrame(columns=["Date", "Code", *FIELDS])


def save_bars(df: pd.DataFrame):
    CACHE.mkdir(exist_ok=True)
    with gzip.open(CACHE / "bars.pkl.gz", "wb", compresslevel=3) as f:
        pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{"Date": r.get("Date"), "Code": code4(r.get("Code")), **{k: r.get(k) for k in FIELDS}}
                       for r in rows if is_common(r.get("Code"))])
    if df.empty:
        return pd.DataFrame(columns=["Date", "Code", *FIELDS])
    for k in FIELDS:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def update_bars(bars: pd.DataFrame, today: date) -> pd.DataFrame:
    last = pd.to_datetime(bars["Date"]).max().date() if len(bars) else None
    start = last + timedelta(days=1) if last else today - timedelta(days=PRICE_DAYS)
    days = [start + timedelta(days=k) for k in range((today - start).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    log(f"株価：{len(days)}日分を取得（{start}〜{today}）")
    new, resplit = [], set()
    for k, d in enumerate(days):
        rows = jq_api.get("/equities/bars/daily", {"date": d.isoformat()})
        for r in rows:
            if not is_common(r.get("Code")):
                continue
            if str(r.get("AdjFactor") or "1") not in ("1", "1.0") or r.get("ExRT"):
                resplit.add(code4(r.get("Code")))     # 分割など：その銘柄は過去分を調整後の値で取り直す
        if rows:
            new.append(to_frame(rows))
        if k % 100 == 99:
            log(f"  {k + 1}/{len(days)}日")
    if new:
        bars = pd.concat([bars, *new], ignore_index=True)
    done = CACHE / "pref_fixed.txt"                   # 以前の版で優先株の株価が混ざった銘柄を、1回だけ取り直す
    if last and PREF and not done.exists():
        log(f"優先株などと混ざっていた可能性のある銘柄 {len(PREF)} を取り直します")
        resplit |= PREF
    if last and resplit:
        log(f"分割などで過去の株価を取り直す銘柄 {len(resplit)}")
        for c in sorted(resplit):
            rows = jq_api.get("/equities/bars/daily", {"code": f"{c}0", "from": (today - timedelta(days=PRICE_DAYS)).isoformat()})
            if rows:
                bars = pd.concat([bars[bars["Code"] != c], to_frame(rows)], ignore_index=True)
    CACHE.mkdir(exist_ok=True)
    done.write_text("ok")
    bars = bars.drop_duplicates(["Date", "Code"], keep="last")
    keep_from = (today - timedelta(days=PRICE_DAYS + 30)).isoformat()
    return bars[bars["Date"] >= keep_from].sort_values(["Code", "Date"]).reset_index(drop=True)


def price_dict(bars: pd.DataFrame, codes: set) -> dict:
    """screen.py が使う形 {"1234.T": DataFrame(Open, High, Low, Close, Volume)} にする。"""
    out = {}
    sub = bars[bars["Code"].isin(codes | {BENCH})]
    for c, g in sub.groupby("Code", sort=False):
        df = g.set_index(pd.to_datetime(g["Date"]))[list(FIELDS)].rename(columns=FIELDS).sort_index()
        df = df.dropna(subset=["Close"])
        if len(df) >= 60:
            out[f"{c}.T"] = df
    return out


# ---------------- 実行 ----------------
def main():
    if not jq_api.KEY or not PASS:
        sys.exit("JQUANTS_API_KEY と JQ_PASS の両方を Secret に登録してください")
    today = datetime.now(JST).date()
    restore_work()

    u = universe_from_master(today)
    bars = load_bars()
    try:
        bars = update_bars(bars, today)
    finally:
        save_bars(bars)
    prices = price_dict(bars, set(u["stocks"]))
    if f"{BENCH}.T" not in prices:
        sys.exit("TOPIX連動ETF（1306）の株価が取れませんでした")

    store = jq_fins.load_fins()
    try:
        added = jq_fins.update_fins(store, today)
    finally:
        jq_fins.save_cache(store)
    log(f"財務情報：新しく {added} 件、{len(store['recs'])} 社分")
    nxt = jq_fins.next_earnings(today)
    log(f"決算発表予定日：{len(nxt)} 社")

    fins = {}

    def calc(c: str) -> dict:
        if c not in fins:
            fins[c] = jq_fins.compute(store["recs"].get(c, []), today) or {}
        return fins[c]

    def fundamentals(ticker: str) -> dict:
        c = ticker.split(".")[0]
        r = calc(c)
        return {"fetched": today.isoformat(), "qEpsYoY": r.get("qEpsYoY"), "qRevYoY": r.get("qRevYoY"),
                "inst": None, "roe": None, "epsAnnual": r.get("epsAnnual") or [], "epsQuarter": [],
                "epsYoYs": r.get("epsYoYs") or [], "revYoYs": r.get("revYoYs") or [],
                "accelEps": r.get("accelEps"), "accelRev": r.get("accelRev"), "nextEarnings": nxt.get(c)}

    # screen.py を J-Quants のデータで動かす（判定ロジックは Yahoo 版と同じ）
    import screen
    screen.DATA = WORK
    screen.universe = lambda: u
    screen.MARKET_ETF = f"{BENCH}.T"
    os.environ.setdefault("FUND_DAYS", "0")
    screen.FUND_DAYS = 0                              # 業績は毎回キャッシュから計算し直す（APIは使わない）
    screen.run(prices=prices, fundamentals_fn=fundamentals)

    # 仕上げ：C・A を J-Quants の計算に置き換え（年間の伸びは分割の影響がない純利益で）、予想修正などを足す
    sj = json.loads((WORK / "screen.json").read_text(encoding="utf-8"))
    import bases
    import brev
    import climax
    import cup
    import granville
    bad = {}
    for it in sj.get("items", []):
        df = prices.get(f"{it['code']}.T")
        if df is not None:                            # オニール流のベース8つ（bases.py）
            try:
                bl = bases.today(df)
            except Exception as ex:
                bl = []
                bad[type(ex).__name__] = bad.get(type(ex).__name__, 0) + 1
            if bl:
                f = calc(it["code"])
                it["bases"] = bl
                it["good"] = bool((f.get("qEpsYoY") or 0) > 0 or f.get("npNote") == "黒字転換") if f else None
                it["vol50"] = round(float(df["Volume"].iloc[-50:].mean()))
                if "cs" not in it:
                    it["jq"] = {x: f.get(x) for x in ("rev", "fcNpYoY", "fcFY", "period", "lastDisc", "npNote")}
                    it["fund"] = {"nextEarnings": nxt.get(it["code"])}
        if df is not None and len(df) >= 180:         # バイクラの確定（climax.py）：直近5営業日に出ていれば日付を付ける
            try:
                q = climax.signals(df.iloc[-260:]).iloc[-5:]
                if q.any():
                    it["clx"] = f"{q[q].index[-1]:%Y-%m-%d}"
            except Exception as ex:
                bad[type(ex).__name__] = bad.get(type(ex).__name__, 0) + 1
        if df is not None:                            # カップウィズハンドル（トレンドテンプレートの通過とは別に全銘柄で見る）
            try:
                k = cup.today(df)
            except Exception as ex:
                k = None
                bad[type(ex).__name__] = bad.get(type(ex).__name__, 0) + 1
            if k:
                it["cup"] = k
                f = calc(it["code"])                  # 増益・黒字転換（バックテストの「増益・黒字転換」と同じ条件。不明は None）
                k["good"] = bool((f.get("qEpsYoY") or 0) > 0 or f.get("npNote") == "黒字転換") if f else None
                it["vol50"] = round(float(df["Volume"].iloc[-50:].mean()))
                if "cs" not in it:
                    r = calc(it["code"])
                    it["jq"] = {x: r.get(x) for x in ("rev", "fcNpYoY", "fcFY", "period", "lastDisc", "npNote")}
                    it["fund"] = {"nextEarnings": nxt.get(it["code"])}
        if df is not None and it.get("ttPass", 0) < 8:   # B：底打ち反転（A＝トレンドテンプレート通過とは別枠）
            try:
                b = brev.today(df)
            except Exception as ex:
                b = None
                log("  B の判定ができない銘柄がありました", type(ex).__name__)
            if b:
                it["b"] = b
                if "cs" not in it:                    # B だけの銘柄にも業績の補足と決算日を付ける
                    r = calc(it["code"])
                    it["jq"] = {k: r.get(k) for k in ("rev", "fcNpYoY", "fcFY", "period", "lastDisc", "npNote")}
                    it["fund"] = {"nextEarnings": nxt.get(it["code"])}
        if df is not None and it.get("ttPass", 0) < 8:   # グランビル転換（75日線）。B と同じ別枠
            try:
                g = granville.today(df)
            except Exception as ex:
                g = None
                log("  グランビル転換の判定ができない銘柄がありました", type(ex).__name__)
            if g:
                it["g"] = g
                if "cs" not in it:
                    r = calc(it["code"])
                    it["jq"] = {k: r.get(k) for k in ("rev", "fcNpYoY", "fcFY", "period", "lastDisc", "npNote")}
                    it["fund"] = {"nextEarnings": nxt.get(it["code"])}
        if "cs" not in it:
            continue
        r = calc(it["code"])
        it["cs"]["C"], it["cs"]["A"] = r.get("C"), r.get("A")
        it["jq"] = {k: r.get(k) for k in ("rev", "fcNpYoY", "fcFY", "period", "lastDisc", "npNote")}
        df = prices.get(f"{it['code']}.T")
        if df is not None:                            # 場中のブレイク通知（jq_intraday.py）で出来高のペースを見るため
            it["vol50"] = round(float(df["Volume"].iloc[-50:].mean()))
    if bad:
        log(f"  カップ・ベース・バイクラの判定ができない銘柄：{bad}")
    try:                                              # 既存テーマ別の騰落率（themes.py・表示だけ）
        import themes
        sj["themes"] = themes.table(prices, {c: v["name"] for c, v in u["stocks"].items()}, f"{BENCH}.T")
        log(f"テーマ別の騰落率：{len(sj['themes']['rows'])} テーマ、照合で外した銘柄 {len(sj['themes']['skipped'])}")
    except Exception as ex:
        log("テーマ別の騰落率を作れませんでした", type(ex).__name__)
    sj["cupOn"] = True
    sj["granvilleOn"] = True
    sj["basesOn"] = True
    sj["source"] = "J-Quants"
    (WORK / "screen.json").write_text(json.dumps(sj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    try:                                              # 実戦の記録（jq_log.py）。ここで失敗してもスクリーニングは保存する
        import jq_log
        sp = WORK / "signals.json"
        if (DATA / "signals.enc.json").exists() and not sp.exists():
            raise RuntimeError("前回の記録を開けないため、上書きしません")

        def fund(c, d):
            return jq_fins.compute([r for r in store["recs"].get(c, []) if r["DiscDate"] < d.isoformat()], d) or {}
        lg = jq_log.update(json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None, prices, f"{BENCH}.T",
                           {i["code"]: i for i in sj.get("items", [])}, fund, (sj.get("market") or {}).get("state", ""))
        sp.write_text(json.dumps(lg, ensure_ascii=False), encoding="utf-8")
        log(f"実戦の記録：{len(lg['items'])} 件")
    except Exception as ex:
        log("実戦の記録を更新できませんでした", type(ex).__name__)
    seal_work()
    n = sum(1 for i in sj.get("items", []) if i.get("ttPass") == 8)
    nb = sum(1 for i in sj.get("items", []) if i.get("b"))
    log(f"暗号化して保存しました（{sj.get('asof')}、{len(sj.get('items', []))} 銘柄、通過 {n}、B {nb}、グランビル {sum(1 for i in sj.get('items', []) if i.get('g'))}、カップ {sum(1 for i in sj.get('items', []) if i.get('cup'))}）")


if __name__ == "__main__":
    main()
