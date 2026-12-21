"""
J-Quants の財務情報（決算短信のサマリー）と決算発表予定日から、銘柄ごとの業績の指標を計算する。

  - 四半期の純利益・売上の前年同期比（直近3期）と加速（CAN-SLIM の C）
      ※ 決算短信の数字は年度の累計なので、前の四半期との差で単独の四半期にしてから比べる
      ※ EPS は株式分割で数字が飛ぶため、伸び率は純利益で計算する（表示の年間EPSは決算短信の値）
  - 通期の純利益の伸び（直近3期、CAN-SLIM の A）
  - 会社予想（純利益）の修正：直近30日に上がった／下がった（決算発表時・単独の修正発表とも）
  - 今期予想の伸び（会社予想の純利益 ÷ 前期の純利益）
  - 次の決算発表予定日
取得した生データは .jqcache/（Actions のキャッシュ。公開されない）にだけ置く。
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import jq_api
from jq_api import code4, log, num

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".jqcache"
BACKFILL_DAYS = int(os.environ.get("JQ_FINS_BACKFILL") or 1180)   # 初回：約3年3か月（通期の伸び3期分）
KEEP = ["DiscDate", "DiscTime", "DiscNo", "DocType", "CurPerType", "CurPerEn", "CurFYSt", "CurFYEn", "NxtFYEn",
        "Sales", "OP", "NP", "EPS", "FSales", "FOP", "FNP", "FEPS", "NxFSales", "NxFOP", "NxFNp", "NxFEPS"]


# ---------------- 取得（キャッシュ付き） ----------------
def load_fins() -> dict:
    try:
        return json.loads((CACHE / "fins.json").read_text(encoding="utf-8"))
    except Exception:
        return {"lastDate": None, "recs": {}}


def update_fins(store: dict, today: date) -> int:
    last = store.get("lastDate")
    start = (date.fromisoformat(last) - timedelta(days=3)) if last else today - timedelta(days=BACKFILL_DAYS)
    days = [start + timedelta(days=k) for k in range((today - start).days + 1)]
    days = [d for d in days if d.weekday() < 5 or (today - d).days <= 7]   # 過去分は平日だけ
    log(f"財務情報：{start} 〜 {today}（{len(days)}日分）")
    seen = {c: {r.get("DiscNo") for r in v} for c, v in store["recs"].items()}
    added = 0
    for k, d in enumerate(days):
        for r in jq_api.get("/fins/summary", {"date": d.isoformat()}):
            c = code4(r.get("Code"))
            if not c or r.get("DiscNo") in seen.setdefault(c, set()):
                continue
            store["recs"].setdefault(c, []).append({f: r.get(f, "") for f in KEEP})
            seen[c].add(r.get("DiscNo"))
            added += 1
        if k % 100 == 99:
            log(f"  {k + 1}/{len(days)}日")
            store["lastDate"] = d.isoformat()
            save_cache(store)                       # 途中で止まっても続きから取れるように
    store["lastDate"] = today.isoformat()
    return added


def save_cache(store: dict):
    CACHE.mkdir(exist_ok=True)
    (CACHE / "fins.json").write_text(json.dumps(store, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def next_earnings(today: date, days=60) -> dict:
    """これから60日の決算発表予定日（銘柄 → いちばん近い日）。"""
    out = {}
    for k in range(days + 1):
        d = today + timedelta(days=k)
        if d.weekday() >= 5:
            continue
        for r in jq_api.get("/fins/earnings-date", {"scheduled_date": d.isoformat()}):
            s, c = r.get("SchDate"), code4(r.get("Code"))
            if s and c and s >= today.isoformat() and (c not in out or s < out[c]):
                out[c] = s
    return out


# ---------------- 計算 ----------------
QN = {"1Q": 1, "2Q": 2, "3Q": 3, "FY": 4}


def pct(a, b):
    return None if a is None or b is None or b <= 0 else round((a / b - 1) * 100, 1)


def compute(recs: list[dict], today: date) -> dict | None:
    recs = sorted(recs, key=lambda r: (r["DiscDate"], r.get("DiscTime") or ""))
    # 決算短信：期（年度の開始日・四半期）ごとに最新の開示
    st = {}
    for r in recs:
        if "FinancialStatements" in (r.get("DocType") or "") and r.get("CurPerType") in QN and r.get("CurFYSt"):
            st[(r["CurFYSt"], QN[r["CurPerType"]])] = r
    if not st:
        return None
    fys = sorted({k[0] for k in st})

    def ytd(fy, n, f):
        r = st.get((fy, n))
        return num(r.get(f)) if r else None

    def single(fy, n, f):                           # 累計 → 単独の四半期
        v = ytd(fy, n, f)
        if v is None or n == 1:
            return v
        p = ytd(fy, n - 1, f)
        return None if p is None else v - p

    def prev_fy(fy):
        d = date.fromisoformat(fy)
        c = [x for x in fys if 300 <= (d - date.fromisoformat(x)).days <= 430]
        return c[-1] if c else None

    quarters = sorted(st)
    yo = {"NP": [], "Sales": []}
    for fy, n in quarters:
        pf = prev_fy(fy)
        for f in yo:
            yo[f].append(pct(single(fy, n, f), single(pf, n, f)) if pf else None)
    e = [v for v in yo["NP"][-4:] if v is not None][-3:] if yo["NP"] and yo["NP"][-1] is not None else []
    s = [v for v in yo["Sales"][-4:] if v is not None][-3:] if yo["Sales"] and yo["Sales"][-1] is not None else []
    out = {"lastDisc": quarters and st[quarters[-1]]["DiscDate"],
           "period": f"{st[quarters[-1]]['CurPerEn'][:7]}（{st[quarters[-1]]['CurPerType']}）",
           "qEpsYoY": e[-1] if e else None, "qRevYoY": s[-1] if s else None, "epsYoYs": e, "revYoYs": s}
    for k, o in (("epsYoYs", "accelEps"), ("revYoYs", "accelRev")):
        g = out[k]
        out[o] = None if len(g) < 2 else bool(g[-1] > g[-2] and g[-1] > 0)
    # 赤字・黒字転換（伸び率が出せないときの説明。直近の四半期の純利益で判定）
    fy, n = quarters[-1]
    cur = single(fy, n, "NP")
    pf = prev_fy(fy)
    old = single(pf, n, "NP") if pf else None
    out["npNote"] = None
    if cur is not None:
        if cur <= 0:
            out["npNote"] = "赤字縮小" if old is not None and old < 0 and cur > old else "赤字"
        elif old is not None and old <= 0:
            out["npNote"] = "黒字転換"
    # 通期
    fyr = [st[(fy, 4)] for fy in fys if (fy, 4) in st]
    out["epsAnnual"] = [[r["CurFYEn"][:7], num(r.get("EPS"))] for r in fyr][-4:]
    np_ = [num(r.get("NP")) for r in fyr][-3:]
    if len(np_) < 3 or any(v is None for v in np_):
        out["A"] = None
    elif all(v > 0 for v in np_):
        g = [(np_[i] / np_[i - 1] - 1) * 100 for i in (1, 2)]
        out["A"] = all(x >= 20 for x in g) and (np_[2] / np_[0]) ** 0.5 - 1 >= 0.20
    else:
        out["A"] = False
    out["C"] = None if out["qEpsYoY"] is None else out["qEpsYoY"] >= 25
    # 会社予想（純利益）の推移：対象の年度ごとに、開示の順に並べる
    fc = []
    for r in recs:
        t = r.get("DocType") or ""
        if t.startswith("FY") and "FinancialStatements" in t:
            target, v = r.get("NxtFYEn"), num(r.get("NxFNp"))
        elif "FinancialStatements" in t or t == "EarnForecastRevision":
            target, v = r.get("CurFYEn"), num(r.get("FNP"))
        else:
            continue
        if target and v is not None:
            fc.append((r["DiscDate"], target, v, t))
    out["rev"] = None
    if len(fc) >= 2:
        d, tgt, v, t = fc[-1]
        prev = [x for x in fc[:-1] if x[1] == tgt and x[0] < d]
        if prev and (today - date.fromisoformat(d)).days <= 30 and prev[-1][2] > 0:
            chg = round((v / prev[-1][2] - 1) * 100, 1)
            if abs(chg) >= 1:
                out["rev"] = {"date": d, "dir": "up" if chg > 0 else "down", "chg": chg,
                              "kind": "修正発表" if t == "EarnForecastRevision" else "決算発表時"}
    if fc:
        d, tgt, v, _ = fc[-1]
        tg = date.fromisoformat(tgt)
        base = next((num(r.get("NP")) for r in reversed(fyr)
                     if 330 <= (tg - date.fromisoformat(r["CurFYEn"])).days <= 400), None)   # 前期（1年前）の実績
        out["fcNpYoY"] = pct(v, base)
        out["fcFY"] = tgt[:7]
    return out


