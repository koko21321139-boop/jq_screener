"""
スマホへの通知（ntfy）

自動実行（スクリーニング・地合い回復の合図・ショート）が終わるたびに動き、
前回からの変化があったときだけ通知する。
  - カップウィズハンドル（RS70以上）と、ダブルボトム（RS70以上＋増益）の形成中・上抜け
    （総合スコア45点以上の通知は SCORE_NOTIFY=False で停止中）
  - 地合い回復の合図（フォロースルーデー）が点灯した／消えた／安値更新で数え直しになった
  - ショートの「買い戻しを検討」の警告が出た（日本版のみ）

点数はアプリ（index.html の longScore）と同じ式で計算する。
通知先は GitHub の Secret「NTFY_TOPIC」（ntfy アプリで購読するトピック名）。
前回の状態は data/notify_state.json に保存する。
"""

from __future__ import annotations

import functools
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
JST = timezone(timedelta(hours=9))

TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
FLAG = os.environ.get("NOTIFY_FLAG", "🇯🇵")
APP_URL = os.environ.get("APP_URL", "")
STOP_MODE = os.environ.get("STOP_MODE", "atr")        # atr＝銘柄ごとのATR幅（日本版）／fix8＝8%固定（米国版）
CURRENCY = os.environ.get("CURRENCY", "JPY")
GOOD, RS_MIN, MAX_LINES = 45, 80, 6


def double_bottoms(screen: dict, excl) -> list:
    """通知するダブルボトム（銘柄, 形）。検証で成績が良かった RS70以上＋増益・黒字転換だけ。"""
    return [(i, k) for i in screen.get("items", []) if i.get("good") and (i.get("rs") or 0) >= CUP_RS and i.get("code") not in excl
            for k in i.get("bases") or [] if k["k"] == "DB"]


SCORE_NOTIFY = False   # 総合スコアの通知は停止（10年検証で、45点以上も60点以上もTOPIXとほぼ同じかそれ以下だったため）
CUP_RS = 70           # カップウィズハンドルを知らせる RS の下限


def load(name, default):
    try:
        return json.loads((DATA / name).read_text(encoding="utf-8"))
    except Exception:
        return default


def money(v):
    return f"${v:,.2f}" if CURRENCY == "USD" else f"{round(v):,}円"


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def days_to(i):
    d = (i.get("fund") or {}).get("nextEarnings")
    if not d:
        return None
    today = datetime.now(JST).date()
    return (datetime.strptime(d, "%Y-%m-%d").date() - today).days


def frozen(i):
    con = [x for x in (i.get("con") or []) if x is not None]
    return (con and con[-1] <= 2) or (i.get("atrPct") is not None and i["atrPct"] <= 0.5)


@functools.lru_cache(maxsize=1)
def disc():
    """EDINETの開示から自動判定した TOB対象・増資の届出（data/disclosures.json）。"""
    j = load("disclosures.json", {}) or {}
    return j.get("tob") or {}, j.get("dilution") or {}


def excluded():
    """手動の除外（exclude.json）＋ TOBの対象（EDINET）。"""
    return {**load("exclude.json", {}), **disc()[0]}


def jq_note(i):
    """J-Quants 版だけ：業績の補足（予想修正・赤字・黒字転換）。Yahoo 版のデータには無いので空になる。"""
    j = i.get("jq") or {}
    out = []
    if j.get("rev"):
        r = j["rev"]
        out.append(f"{'上方' if r['dir'] == 'up' else '下方'}修正{r['chg']:+.0f}%")
    if j.get("npNote"):
        out.append(j["npNote"])
    return f"　［{'・'.join(out)}］" if out else ""


def long_score(i):
    """index.html の longScore と同じ計算（ミネルヴィニの重視点に沿った配点）。"""
    p, c = i.get("pivot"), i.get("close")
    if not p or not c:
        return None
    if i.get("code") in disc()[1]:                        # 増資・新株予約権などの届出から60日以内は除外
        return None
    r = c / p - 1
    if r < -0.03 or r > 0.05 or frozen(i) or (i.get("rs") or 0) < RS_MIN:
        return None
    dte = days_to(i)
    if dte is not None and 0 <= dte <= 14:
        return None
    con = [x for x in (i.get("con") or []) if x is not None]
    base = 0.0
    if len(con) >= 2:
        base += sum(1 for k in range(1, len(con)) if con[k] < con[k - 1]) / (len(con) - 1) * 10
    if con:
        base += clamp((15 - con[-1]) / 10) * 10
    if i.get("dryUp") is not None:
        base += clamp((1 - i["dryUp"]) / 0.5) * 10
    if i.get("vcp"):
        base = max(base, 20)
    sc = clamp(base, 0, 30)
    sc += clamp(((i.get("rs") or RS_MIN) - RS_MIN) / (99 - RS_MIN)) * 10
    sc += 10 if i.get("rsLead") else 7 if i.get("rsLineHigh") else 0
    sc += clamp((15 + (i.get("fromHigh") if i.get("fromHigh") is not None else -15)) / 15) * 5
    if i.get("breakout") and (i.get("volRatio") or 0) >= 1.4:
        sc += 15
    elif i.get("breakout"):
        sc += 4
    sc += (1 - abs(r) / 0.05) * 15
    cs = i.get("cs") or {}
    sc += 5 if cs.get("C") is None and cs.get("A") is None else (6 if cs.get("C") else 0) + (4 if cs.get("A") else 0)
    if i.get("fromLow") is not None:
        sc += clamp((300 - i["fromLow"]) / 200) * 5
    return round(clamp(sc, 0, 100))


def stop_price(i):
    pct = 8.0 if STOP_MODE == "fix8" else (i.get("stopPct") or 7.0)
    return i["pivot"] * (1 - pct / 100)


FAILED = []


def send(title, message, tags=""):
    if not TOPIC:
        print("NTFY_TOPIC が未設定のため送信できません:", title, "\n" + message)
        FAILED.append(title)
        return
    body = {"topic": TOPIC, "title": title, "message": message}
    if tags:
        body["tags"] = tags.split(",")
    if APP_URL:
        body["click"] = APP_URL
    req = urllib.request.Request("https://ntfy.sh", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print("送信:", title)
    except Exception as e:
        print("送信に失敗:", e, file=sys.stderr)
        FAILED.append(title)


def main():
    prev = load("notify_state.json", {})
    first = not prev
    state = dict(prev)

    # ---- ① 45点以上の買い候補 ----
    screen = load("screen.json", None)
    if screen:
        excl = excluded()
        scored = []
        for i in screen.get("items", []):
            if i.get("ttPass") != 8 or i.get("code") in excl:
                continue
            s = long_score(i)
            if s is not None and s >= GOOD:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        codes = [i["code"] for _, i in scored]
        if screen.get("asof") != prev.get("asof"):            # 新しい日のデータのときだけ比べる
            old = set(prev.get("good", []))
            new = [(s, i) for s, i in scored if i["code"] not in old]
            if new and SCORE_NOTIFY:
                lines = [f"{i['name']}（{i['code']}）{s}点　買い {money(i['pivot'])} / 損切り {money(stop_price(i))}{jq_note(i)}"
                         for s, i in new[:MAX_LINES]]
                if len(new) > MAX_LINES:
                    lines.append(f"ほか{len(new) - MAX_LINES}銘柄")
                head = "現在の買い候補（45点以上）" if first else "新しい買い候補（45点以上）"
                mstate = (screen.get("market") or {}).get("state", "")
                if mstate and mstate != "上昇トレンド":
                    lines.append(f"※地合いは「{mstate}」。少額から、損切りを徹底。")
                send(f"{FLAG} {head} {len(new)}銘柄", "\n".join(lines), "chart_with_upwards_trend")
            state.update(asof=screen.get("asof"), good=codes)

    # ---- ⑤ カップウィズハンドル（RS70以上＋増益・黒字転換だけ。J-Quants 版だけ。Yahoo 版のデータには無い） ----
    if screen and screen.get("cupOn") and screen.get("asof") != prev.get("asof"):
        excl = excluded()
        cups = sorted([i for i in screen.get("items", []) if i.get("cup") and i["cup"].get("good") and (i.get("rs") or 0) >= CUP_RS
                       and i.get("code") not in excl], key=lambda i: -i["rs"])
        old = set(prev.get("cup", []))
        brk = [i for i in cups if i["cup"]["stage"] == "break"]
        new = [i for i in cups if i["cup"]["stage"] == "handle" and i["code"] not in old]

        def row(i):
            k, d = i["cup"], days_to(i)
            return (f"{'◎増益 ' if k.get('good') else ''}{i['name']}（{i['code']}）RS{round(i['rs'])}　買い {money(k['pivot'])} / 損切り {money(k['stop'])}"
                    + (f"　⚠決算まで{d}日" if d is not None and 0 <= d <= 14 else "") + jq_note(i))
        lines = []
        for head, xs in (("【ハンドルを上抜け】", brk), ("【ハンドル形成中：上抜けを待つ】", new)):
            if xs:
                lines += [head] + [row(i) for i in xs[:MAX_LINES]]
                if len(xs) > MAX_LINES:
                    lines.append(f"ほか{len(xs) - MAX_LINES}銘柄")
        if lines:
            mstate = (screen.get("market") or {}).get("state", "")
            if mstate and mstate != "上昇トレンド":
                lines.append(f"※地合いは「{mstate}」。弱い年は過去の検証でも負けが多い形です。少額で、損切りを徹底。")
            send(f"{FLAG} ☕ カップ：上抜け{len(brk)}・形成中{len(new)}", "\n".join(lines), "")
        state["cup"] = [i["code"] for i in cups if i["cup"]["stage"] == "handle"]

        # ---- ⑥ ダブルボトム（bases.py の8つの形のうち、10年検証で目安を満たした条件だけ：RS70以上＋増益・黒字転換） ----
        dbs = sorted(double_bottoms(screen, excl), key=lambda x: -x[0]["rs"])
        old = set(prev.get("db", []))
        brk = [x for x in dbs if x[1]["stage"] == "break"]
        new = [x for x in dbs if x[1]["stage"] == "form" and x[0]["code"] not in old]
        lines = []
        for head, xs in (("【間の山を上抜け】", brk), ("【形成中：買い場まで5%以内】", new)):
            if xs:
                lines.append(head)
                for i, k in xs[:MAX_LINES]:
                    d = days_to(i)
                    lines.append(f"{i['name']}（{i['code']}）RS{round(i['rs'])}　買い {money(k['pivot'])} / 損切り {money(k['stop'])}"
                                 + (f"　⚠決算まで{d}日" if d is not None and 0 <= d <= 14 else "") + jq_note(i))
                if len(xs) > MAX_LINES:
                    lines.append(f"ほか{len(xs) - MAX_LINES}銘柄")
        if lines:
            mstate = (screen.get("market") or {}).get("state", "")
            if mstate and mstate != "上昇トレンド":
                lines.append(f"※地合いは「{mstate}」。過去の検証では、弱い地合いだと成績が大きく落ちた形です。少額で、損切りを徹底。")
            send(f"{FLAG} Ⓦ ダブルボトム：上抜け{len(brk)}・形成中{len(new)}", "\n".join(lines), "")
        state["db"] = [i["code"] for i, k in dbs if k["stage"] == "form"]

    # ---- ② 地合い回復の合図 ----
    sig = load("market_signal.json", None)
    if sig and sig.get("overall"):
        now, before = sig["overall"], prev.get("signal")
        detail = "\n".join(f"{x['name']}：{x['label']}" for x in sig.get("indices", []))
        if before and now != before:
            if now == "go":
                send(f"{FLAG} 🟢 フォロースルーデー点灯", detail + "\n新規の買いを少額から再開してよい合図です。", "green_circle")
            elif before == "go":
                send(f"{FLAG} 合図が弱まりました", detail + "\n新規の買いは慎重に。", "warning")
            elif now == "wait" and before == "attempt":
                send(f"{FLAG} 🔴 安値更新：反発の試みは数え直し", detail, "red_circle")
            elif now == "attempt" and before == "wait":
                send(f"{FLAG} 🟡 反発の試みが始まりました", detail, "yellow_circle")
        state["signal"] = now

    # ---- ④ 投げ売り局面（逆張りのチャンス） ----
    if screen and screen.get("washout"):
        w = screen["washout"]
        active = bool(w.get("active"))
        if active and not prev.get("washout"):
            excl = excluded()
            cands = sorted([i for i in screen.get("items", []) if i.get("ext25") is not None
                            and i["ext25"] <= -10 and i.get("code") not in excl], key=lambda i: i["ext25"])
            lines = [f"全銘柄の{w['breadth25']}%が25日線から-10%以下（基準{w['threshold']}%）"]
            for i in cands[:MAX_LINES]:
                ma25 = i["close"] / (1 + i["ext25"] / 100)
                ma10 = i["close"] / (1 + i["ext10"] / 100) if i.get("ext10") is not None else None
                tgt = (f"半分 {money(ma10)}（10日線）・残り {money(ma25)}（25日線）" if ma10 else f"{money(ma25)}（25日線）")
                lines.append(f"{i['name']}（{i['code']}）25日線乖離{i['ext25']}%　売り {tgt} / 損切り {money(i['close'] * 0.92)}")
            if len(cands) > MAX_LINES:
                lines.append(f"ほか{len(cands) - MAX_LINES}銘柄")
            lines.append("半分を10日線、残りを25日線で売る（過去の検証で勝率84%）。数銘柄に分けて、損切り-8%は必ず守る。")
            send(f"{FLAG} 🟢 投げ売り局面：逆張りのチャンス", "\n".join(lines), "green_circle")
        state["washout"] = active

    # ---- ③ ショートの買い戻し警告（日本版のみ） ----
    short = load("short.json", None)
    if short:
        cover = bool((short.get("market") or {}).get("cover_alert"))
        if cover and not prev.get("cover"):
            reasons = "\n".join((short.get("market") or {}).get("cover_reasons") or [])
            send(f"{FLAG} ⚠ ショートの買い戻しを検討", reasons + "\n地合いが反転し始めたサインです。", "warning")
        state["cover"] = cover

    if FAILED:
        # 送れなかった通知があるときは「通知済み」の記録を残さない（次回もう一度送る）
        sys.exit("通知を送れませんでした。GitHub の Settings → Secrets and variables → Actions に "
                 "NTFY_TOPIC が登録されているか確認してください。")
    state["updated"] = datetime.now(JST).isoformat(timespec="minutes")
    (DATA / "notify_state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
