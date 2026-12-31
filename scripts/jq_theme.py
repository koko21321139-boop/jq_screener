"""
名前のないテーマの発見（検証用・J-Quants・自分専用）。辞書を使わず、値動きと売買代金だけで「急に一緒に動き出した銘柄の群れ」を探す。

毎日の判定（その日の引けまでに分かる値だけ）
  対象    ：20日平均の売買代金3千万円以上（テーマは小型株から始まるため、ほかの判定より広い）
  自分の動き：日々の騰落率から、売買代金の規模が近い銘柄群（3分割）の中央値を引く。決算短信・業績修正の当日と翌日は0とみなす
            （同じ日に決算を出しただけの銘柄が、群れに見えるのを防ぐ）
  強い銘柄 ：5日合計の自分の動きが+8%以上、かつ普段の値動きの2倍以上、売買代金が普段（前の60日）の2倍以上
  つながり ：強い銘柄どうしで、直近10日の自分の動きの相関が0.7以上、かつ一緒に強く上げた日が直近5日で2日以上
  群れ    ：4〜40銘柄で、どの銘柄も仲間の6割以上とつながっている
  通知    ：直近20営業日に知らせた群れと半分以上重ならない新しい群れを、1日3つまで（銘柄数×強さの順）
業種の平均は引かない（海運のように、業種全体がテーマになる場合を消してしまうため）

試験（基準は結果を見る前に決めたもの）
  発見：下の QUIZ の10テーマのうち、動き出し（構成銘柄の平均が5日で+10%以上）から5営業日以内に6つ以上を通知できること
  誤報：銘柄ごとに日付をずらして組み合わせをばらばらにした偽データより、通知が3倍以上多いこと
  売買：通知の翌日の始値で群れを等分に買い、5営業日後の終値で売る。費用0.3%と TOPIX を引いて、平均・前半・後半がプラス、
        月ごとに引き直した下位5%もプラスなら合格。群れに入らなかった「強い銘柄」とも比べる
結果は暗号化して data/theme.enc.json に保存。公開ログに銘柄・成績は出さない
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jq_api
import jq_backtest_b as bt
import jq_crypto
from jq_api import code4, is_common, log

MIN_TURN, GAIN, ZMIN, SURGE = 3e7, 0.08, 2.0, 2.0
CORR, BOTH, SIZE, DENSE = 0.7, 2, (4, 40), 0.6
QUIET, PER_DAY, COST, HOLDS = 20, 3, 0.3, (3, 5, 10)
# 答え合わせ用（検出には使わない）。期間は「その時期に動いた」と分かっている範囲。銘柄名は、コードの間違いを見つけるために使う
QUIZ = [
    ("仮想通貨", "2017-04-01", "2017-12-31", {"3825": "リミックス", "3696": "セレス", "8732": "マネーパートナーズ", "6172": "メタップス", "3853": "アステリア", "2315": "ＣＡＩＣＡ"}),
    ("マスク・感染症", "2020-01-06", "2020-02-28", {"3604": "川本産業", "3161": "アゼアス", "7980": "重松製作所", "7963": "興研", "4558": "中京医薬品", "6291": "日本エアーテック"}),
    ("テレワーク", "2020-02-03", "2020-05-29", {"3681": "ブイキューブ", "4776": "サイボウズ", "3565": "アセンテック", "3040": "ソリトン", "3694": "オプティム"}),
    ("海運", "2021-01-04", "2021-09-30", {"9101": "日本郵船", "9104": "商船三井", "9107": "川崎汽船", "9110": "ＮＳユナイテッド", "9119": "飯野海運", "9308": "乾汽船"}),
    ("防衛", "2022-02-14", "2022-04-28", {"6203": "豊和工業", "6208": "石川製作所", "4274": "細谷火工", "7011": "三菱重工", "7721": "東京計器", "6946": "日本アビオニクス"}),
    ("生成AI", "2023-01-04", "2023-06-30", {"3993": "ＰＫＳＨＡ", "4259": "エクサウィザーズ", "4382": "ＨＥＲＯＺ", "4488": "ＡＩ　ｉｎｓｉｄｅ", "4011": "ヘッドウォータース", "3984": "ユーザーローカル", "2488": "ＪＴＰ"}),
    ("電線", "2024-01-04", "2024-07-31", {"5803": "フジクラ", "5801": "古河電気", "5802": "住友電気", "5805": "ＳＷＣＣ", "5821": "平河ヒューテック"}),
    ("量子", "2024-12-02", "2025-02-28", {"3687": "フィックスターズ", "6597": "ＨＰＣシステムズ", "6864": "エヌエフ", "3915": "テラスカイ", "3858": "ユビキタス", "7713": "シグマ光機"}),
    ("レアアース", "2025-10-01", "2026-03-31", {"6330": "東洋エンジ", "4082": "第一稀元素", "6269": "三井海洋", "7746": "岡本硝子", "5715": "古河機械", "1662": "石油資源"}),
    ("サイバーセキュリティ", "2026-07-01", "2026-12-30", {"3692": "ＦＦＲＩ", "4258": "網屋", "2326": "デジタルアーツ", "3968": "セグエ", "4704": "トレンド", "4493": "サイバーセキュリティクラウド", "3040": "ソリトン"}),
]
rd = lambda x, d=2: None if x is None or pd.isna(x) else round(float(x), d)
norm = lambda s: "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in str(s)).replace("\u3000", "").replace(" ", "").upper()


def matrices(p: pd.DataFrame, stocks: set, fins: dict) -> dict:
    """日付×銘柄の表。mask：決算短信・業績修正の当日と翌営業日。"""
    q = p[p["Code"].isin(stocks)]
    w = {k: q.pivot(index="Date", columns="Code", values=k).astype("float32") for k in ("Open", "High", "Low", "Close", "Volume")}
    days, codes = w["Close"].index, w["Close"].columns
    ev = np.zeros((len(days), len(codes)), bool)
    col = {c: j for j, c in enumerate(codes)}
    iso = np.array([f"{d:%Y-%m-%d}" for d in days])
    for c, recs in fins.items():
        if c in col:
            for d in {r["DiscDate"] for r in recs}:
                i = int(np.searchsorted(iso, d))
                ev[i:i + 2, col[c]] = True
    return {"days": days, "codes": np.array(codes), "o": w["Open"].to_numpy(), "h": w["High"].to_numpy(), "l": w["Low"].to_numpy(),
            "c": w["Close"].to_numpy(), "turn": (w["Close"] * w["Volume"]).to_numpy("float64"), "ev": ev}


def features(m: dict) -> dict:
    c = pd.DataFrame(m["c"])
    r = c.pct_change(fill_method=None)
    t = pd.DataFrame(m["turn"])
    t20 = t.rolling(20, min_periods=15).mean()
    live = t20 >= MIN_TURN
    band = t20.where(live).rank(axis=1, pct=True)
    e = pd.DataFrame(0.0, index=r.index, columns=r.columns)
    for a, b in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)):          # 規模が近い銘柄の中央値を引く
        k = (band > a) & (band <= b)
        e = e.where(~k, r.sub(r.where(k).median(axis=1), axis=0))
    e = e.where(~pd.DataFrame(m["ev"]), 0.0).where(r.notna())
    sd = e.rolling(60, min_periods=40).std().shift(5)
    base = t.rolling(60, min_periods=40).mean().shift(5)
    s5 = e.rolling(5, min_periods=4).sum()
    z = s5 / (sd * 5 ** 0.5)
    strong = live & (s5 >= GAIN) & (z >= ZMIN) & (t.rolling(5, min_periods=4).mean() >= SURGE * base)
    return {"e": e.to_numpy("float64"), "u": (e / sd).to_numpy("float64"), "z": z.to_numpy("float64"), "strong": strong.to_numpy(bool)}


def clusters(f: dict, i: int) -> list[tuple[np.ndarray, float]]:
    """i 日目の群れ（銘柄の列番号, 強さ）。強い順。"""
    idx = np.flatnonzero(f["strong"][i])
    if len(idx) < SIZE[0] or i < 80:
        return []
    u = np.clip(np.nan_to_num(f["u"][i - 9:i + 1][:, idx]), -3, 3)    # 1日の急騰だけで相関が高く見えないように抑える
    x = u - u.mean(axis=0)
    n = np.sqrt((x ** 2).sum(axis=0))
    n[n == 0] = np.inf
    cor = (x.T @ x) / np.outer(n, n)
    up = (u[-5:] >= 1).astype(float)
    link = (cor >= CORR) & (up.T @ up >= BOTH)
    np.fill_diagonal(link, False)
    free, out = np.ones(len(idx), bool), []
    while True:
        deg = (link & free & free[:, None]).sum(axis=1) * free
        k = int(deg.argmax())
        if deg[k] < SIZE[0] - 1:
            break
        mem = np.flatnonzero((link[k] & free) | (np.arange(len(idx)) == k))
        while len(mem) >= SIZE[0]:
            d = link[np.ix_(mem, mem)].sum(axis=1)
            if d.min() >= DENSE * (len(mem) - 1):
                break
            mem = np.delete(mem, int(d.argmin()))
        if len(mem) >= SIZE[0]:
            free[mem] = False
            if len(mem) <= SIZE[1]:
                out.append((idx[mem], float(len(mem) * np.clip(f["z"][i, idx[mem]], 0, 6).mean())))
        else:
            free[k] = False
    return sorted(out, key=lambda g: -g[1])


def scan(f: dict, start: int) -> tuple[list[dict], list[dict]]:
    """（知らせた群れ, 毎日の群れの記録）。続きの群れは、最初に知らせた群れの番号を引き継ぐ。"""
    alerts, daily = [], []
    recent: list[tuple[int, int, set]] = []                         # （日, 番号, 銘柄）
    for i in range(start, len(f["strong"])):
        recent = [x for x in recent if i - x[0] <= QUIET]
        new = 0
        for mem, sc in clusters(f, i):
            s = set(mem.tolist())
            same = [x for x in recent if len(s & x[2]) >= 0.5 * min(len(s), len(x[2]))]
            if same:
                no = same[-1][1]
            elif new < PER_DAY:
                new += 1
                no = len(alerts)
                alerts.append({"i": i, "mem": mem, "score": sc})
            else:
                continue
            recent.append((i, no, s))
            daily.append({"i": i, "no": no, "mem": s})
    return alerts, daily


def placebo(m: dict, seed: int = 0) -> dict:
    """銘柄ごとに日付を20〜250日ずらし、「一緒に動いた」関係だけを壊した偽データ。"""
    rng = np.random.default_rng(seed)
    T, N = m["c"].shape
    f = features(m)
    out = {k: v.copy() for k, v in f.items()}
    for j in range(N):
        s = int(rng.integers(20, 251)) * (1 if rng.random() < 0.5 else -1)
        for k in out:
            out[k][:, j] = np.roll(f[k][:, j], s)
    return out


def forward(m: dict, bench: pd.DataFrame, i: int, mem) -> dict | None:
    """i 日目の引け後に知り、翌日の始値で等分に買った場合（%）。寄らずの張り付き（四本値が同じ）は買えないので除く。"""
    T = len(m["days"])
    if i + 1 >= T:
        return None
    o, h, l = m["o"][i + 1, mem], m["h"][i + 1, mem], m["l"][i + 1, mem]
    prev = m["c"][i, mem]
    ok = np.isfinite(o) & (o > 0) & ~((h == l) & (o > prev))
    if ok.sum() < max(1, len(mem) / 2):
        return None
    r = {"skip": int((~ok).sum())}
    bo, bc = bench["Open"].to_numpy(float), bench["Close"].to_numpy(float)
    for n in HOLDS:
        if i + n >= T:
            continue
        c = pd.DataFrame(m["c"][i + 1:i + n + 1][:, mem]).ffill().iloc[-1].to_numpy()
        x = (c[ok] / o[ok] - 1) * 100
        r[f"r{n}"] = float(np.nanmean(x)) - COST
        r[f"x{n}"] = r[f"r{n}"] - (bc[i + n] / bo[i + 1] - 1) * 100
    return r


def boot(d: pd.Series, x: pd.Series) -> float | None:
    g = x.groupby(d.dt.to_period("M")).agg(["sum", "count"]).to_numpy(float)
    if len(g) < 10:
        return None
    y = g[np.random.default_rng(0).integers(0, len(g), (5000, len(g)))].sum(axis=1)
    return float(np.percentile(y[:, 0] / y[:, 1], 5))


def perf(t: pd.DataFrame) -> dict:
    out = {"n": int(len(t))}
    mid = pd.Timestamp(bt.MID)
    for n in HOLDS:
        if f"x{n}" not in t:
            continue
        x = t.dropna(subset=[f"x{n}"])
        if len(x) < 5:
            continue
        v = x[f"x{n}"]
        out[str(n)] = {"mean": rd(x[f"r{n}"].mean()), "ex": rd(v.mean()), "med": rd(v.median()), "win": rd((v > 0).mean() * 100, 0),
                       "h1": rd(v[x["date"] < mid].mean()), "h2": rd(v[x["date"] >= mid].mean()), "lo": rd(boot(x["date"], v))}
    return out


def quiz(m: dict, alerts: list, daily: list, names: dict) -> list[dict]:
    col = {c: j for j, c in enumerate(m["codes"])}
    days, c = m["days"], pd.DataFrame(m["c"])
    out = []
    for name, a, b, mem in QUIZ:
        wrong = [k for k, v in mem.items() if k in names and norm(v) not in norm(names[k])]      # コードの間違い（社名変更も含む）
        js = [col[k] for k in mem if k in col and k not in wrong]
        i0, i1 = days.searchsorted(pd.Timestamp(a)), min(days.searchsorted(pd.Timestamp(b), side="right"), len(days)) - 1
        row = {"name": name, "n": len(js), "wrong": wrong, "hit": False}
        out.append(row)
        if len(js) < 4 or i0 >= len(days):
            row["note"] = "銘柄不足"
            continue
        px = c.iloc[max(0, i0 - 5):i1 + 1, js]
        idx = (1 + px.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
        g5 = (idx / idx.shift(5) - 1).loc[i0:]
        on = g5[g5 >= 0.10]
        if on.empty:
            row["note"] = "期間内に大きな動きなし"
            continue
        st = int(on.index[0])
        ids = set(js)
        found = [x for x in daily if i0 - 10 <= x["i"] <= i1 and len(x["mem"] & ids) >= 3 and len(x["mem"] & ids) >= 0.25 * len(x["mem"])]
        row["start"] = f"{days[st]:%Y-%m-%d}"
        if found:
            x = found[0]
            lag = x["i"] - st
            after = idx.loc[x["i"]:] if x["i"] >= idx.index[0] else idx
            lowest = float(idx.loc[:max(x["i"], idx.index[0])].min())
            top = float(after.max())
            now = float(after.iloc[0])
            row.update(found=f"{days[x['i']]:%Y-%m-%d}", lag=int(lag), hit=lag <= 5, size=len(x["mem"]), inside=len(x["mem"] & ids),
                       done=rd((now - lowest) / (top - lowest) * 100, 0) if top > lowest else None, left=rd((top / now - 1) * 100, 0))
    return out


def study(m: dict, bench: pd.DataFrame, names: dict) -> dict:
    f = features(m)
    start = max(80, int(m["days"].searchsorted(pd.Timestamp("2017-04-03"))) if len(m["days"]) else 80)
    alerts, daily = scan(f, start)
    fake, _ = scan(placebo(m), start)
    log("群れの検出まで終わりました")
    rows, ctl, rng = [], [], np.random.default_rng(1)
    for a in alerts:
        d = m["days"][a["i"]]
        r = forward(m, bench, a["i"], a["mem"])
        if r:
            rows.append({"date": d, "size": len(a["mem"]), **r})
        rest = np.setdiff1d(np.flatnonzero(f["strong"][a["i"]]), a["mem"])       # 同じ日に強かったが、群れに入らなかった銘柄
        if len(rest) >= 4:
            r = forward(m, bench, a["i"], rng.choice(rest, min(len(rest), len(a["mem"])), replace=False))
            if r:
                ctl.append({"date": d, **r})
    t, u = pd.DataFrame(rows), pd.DataFrame(ctl)
    q = quiz(m, alerts, daily, names)
    hits, P = sum(x["hit"] for x in q), perf(t) if len(t) else {"n": 0}
    five = P.get("5") or {}
    y = pd.Series([m["days"][a["i"]].year for a in alerts]).value_counts().sort_index()
    yf = pd.Series([m["days"][a["i"]].year for a in fake]).value_counts()
    yp = t.dropna(subset=["x5"]).groupby(t["date"].dt.year)["x5"].mean() if len(t) and "x5" in t else {}
    recent = [{"date": f"{m['days'][a['i']]:%Y-%m-%d}", "codes": [{"c": m["codes"][j], "n": names.get(m["codes"][j], "")} for j in
               sorted(a["mem"], key=lambda j: -np.nan_to_num(f["z"][a["i"], j]))[:12]], "size": len(a["mem"])} for a in alerts[-12:]][::-1]
    ok = [hits >= 6, len(alerts) >= 3 * max(1, len(fake)), bool(five and min(five["ex"], five["h1"] or -1, five["h2"] or -1) > 0 and (five["lo"] or -1) > 0)]
    return {"from": f"{m['days'][start]:%Y-%m-%d}", "to": f"{m['days'][-1]:%Y-%m-%d}", "mid": bt.MID, "cost": COST, "alerts": len(alerts), "fake": len(fake),
            "perWeek": rd(len(alerts) / max(1, len(m["days"]) - start) * 5, 1), "medSize": rd(np.median([len(a["mem"]) for a in alerts]), 0) if alerts else None,
            "quiz": q, "hits": hits, "group": P, "control": perf(u) if len(u) else {"n": 0},
            "years": [{"y": int(k), "n": int(v), "fake": int(yf.get(k, 0)), "x5": rd(yp.get(k)) if len(yp) else None} for k, v in y.items()],
            "recent": recent, "checks": ok, "found": ok[0] and ok[1], "trade": ok[2], "updated": datetime.now(bt.JST).isoformat(timespec="minutes")}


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
    names = {code4(x["Code"]): x.get("CoName", "") for x in jq_api.get("/equities/master") if is_common(x.get("Code"))}
    b = p[p["Code"] == bt.BENCH].set_index("Date")[["Open", "Close"]].astype(float)
    m = matrices(p, stocks, fins)
    del p
    bench = b.reindex(m["days"]).ffill()
    log(f"株価 {m['c'].shape[0]} 日 × {m['c'].shape[1]} 銘柄")
    res = study(m, bench, names)
    bt.DATA.mkdir(exist_ok=True)
    (bt.DATA / "theme.enc.json").write_text(json.dumps(jq_crypto.encrypt(res, bt.PASS)), encoding="utf-8")
    log("暗号化して保存しました（結果はアプリの「地合い」タブの一番下の「検証結果」で見られます）")


if __name__ == "__main__":
    main()
