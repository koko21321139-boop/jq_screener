"""
既存テーマ別の騰落率（表示だけ。通知・判定には使わない）。

themes.json：テーマ → 構成銘柄（コードと社名）。社名は、コードの間違い・上場廃止後のコード再利用に気づくための照合用。
J-Quants の銘柄一覧にない、または社名が合わない銘柄は自動で外し、残りが3社未満のテーマは出さない。
テーマの騰落率は構成銘柄の中央値（1社だけの急騰で順位が上がらないように）。期間の数え方は業種別と同じ（screen.period_returns）。
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pandas as pd

from screen import period_returns

FILE = Path(__file__).resolve().parent.parent / "themes.json"
PERIODS = ("d1", "w1", "m1", "m3", "ytd")
MIN_N = 3
norm = lambda s: unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("・", "").upper()


def same(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    return bool(a and b) and (a.startswith(b) or b.startswith(a) or a[:4] == b[:4])


def _med(xs):
    xs = [x for x in xs if x is not None and not pd.isna(x)]
    return round(float(pd.Series(xs).median()), 2) if xs else None


def _rets(c):
    return {k: None if v is None or pd.isna(v) else round(float(v), 2) for k, v in period_returns(c).items()}


def _rank(rows, key):
    order = sorted([x for x in rows if x.get(key) is not None], key=lambda x: -x[key])
    return {x["name"]: k for k, x in enumerate(order, 1)}


def table(prices: dict, names: dict, bench: str, spec: dict | None = None) -> dict:
    """prices：{"1234.T": 日足}、names：{"1234": 社名}（J-Quants の銘柄一覧）、bench：TOPIX連動ETFのキー。"""
    spec = spec or json.loads(FILE.read_text(encoding="utf-8"))
    asof = prices[bench].index[-1]
    cache, skipped, rows = {}, {}, []

    def stock(c):
        if c not in cache:
            df = prices.get(f"{c}.T")
            if df is None or len(df) < 70 or (asof - df.index[-1]).days > 7:      # 値が付いていない・上場直後
                cache[c] = None
            else:
                v = (df["Close"] * df["Volume"]).fillna(0)
                old = df["Close"].iloc[:-5]                                       # 5営業日前の時点での値（順位の変化用）
                cache[c] = {"r": _rets(df["Close"]), "old": _rets(old).get("m1"),
                            "v5": float(v.iloc[-5:].mean()), "v60": float(v.iloc[-65:-5].mean())}
        return cache[c]

    for t in spec["themes"]:
        ms = []
        for c, nm in t["members"].items():
            if c not in names:
                skipped[c] = nm
                continue
            if not same(names[c], nm):
                skipped[c] = f"{nm}→{names[c]}"
                continue
            s = stock(c)
            if s:
                ms.append((c, s))
        if len(ms) < MIN_N:
            continue
        v60 = sum(s["v60"] for _, s in ms)
        row = {"name": t["name"], "cat": t["cat"], "n": len(ms),
               **{k: _med([s["r"].get(k) for _, s in ms]) for k in PERIODS},
               "up": sum((s["r"].get("m1") or 0) > 0 for _, s in ms),
               "vol": round(sum(s["v5"] for _, s in ms) / v60, 1) if v60 else None,
               "old": _med([s["old"] for _, s in ms]),
               "m": [[c, names[c], *[s["r"].get(k) for k in PERIODS]] for c, s in ms]}
        rows.append(row)
    now, old = _rank(rows, "m1"), _rank(rows, "old")
    for x in rows:
        x["rk"], x["rk0"] = now.get(x["name"]), old.get(x["name"])
        x.pop("old")
    b = _rets(prices[bench]["Close"])
    return {"rows": rows, "bench": {k: b.get(k) for k in PERIODS}, "skipped": skipped, "updated": spec.get("updated"), "asof": f"{asof:%Y-%m-%d}"}
