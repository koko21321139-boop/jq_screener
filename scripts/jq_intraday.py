"""
場中のブレイク通知（J-Quants 版・自分専用）。

前日のスクリーニングでピボットの少し下にいる買い候補（総合スコアが付く銘柄）を見張り、
場中に次の両方を満たしたら ntfy に通知する（同じ銘柄は1日1回まで）。
カップウィズハンドルのハンドル形成中の銘柄（RS70以上）も、ハンドルの高値を買い場として一緒に見張る。
  - 株価：ピボットを超えて、+5% 以内（伸びきる前）
  - 出来高：今のペースで行けば、50日平均の1.5倍以上（かつ、すでに平均の25%以上できている）

場中の株価は Yahoo Finance（約20分遅れ）。ピボット・平均出来高は J-Quants の結果（暗号化）から。
通知した記録も暗号化して、Actions のキャッシュに置く（リポジトリには入れない）。
公開される実行ログには、銘柄名・数字を出さない。
必要な Secret：JQ_PASS、NTFY_TOPIC
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jq_crypto

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = ROOT / ".jqwork"
STATE = ROOT / ".jqintra" / "state.enc.json"      # Actions のキャッシュに置く
JST = timezone(timedelta(hours=9))
PASS = os.environ.get("JQ_PASS", "").strip()
TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
FLAG = os.environ.get("NOTIFY_FLAG", "🔒JQ")
APP_URL = os.environ.get("APP_URL", "")
MAX_WATCH = 40          # 見張る銘柄の上限（スコアの高い順）
UP_MAX = 1.05           # ピボット +5% まで
PACE_MIN = 1.5          # 出来高のペース（50日平均の何倍）
DONE_MIN = 0.25         # すでにできている出来高（50日平均に対して）
SESSION = 330           # 取引時間（分）：前場 9:00〜11:30（150）＋ 後場 12:30〜15:30（180）


def log(*a):
    print(*a, flush=True)


def elapsed_min(t: datetime) -> float:
    """その時刻までに経過した取引時間（分）。昼休みは数えない。"""
    m = t.hour * 60 + t.minute + t.second / 60
    am = min(max(m - 540, 0), 150)        # 9:00〜11:30
    pm = min(max(m - 750, 0), 180)        # 12:30〜15:30
    return am + pm


# ---------------- 見張る銘柄 ----------------
def open_screen() -> dict:
    box = DATA / "screen.enc.json"
    if not box.exists():
        sys.exit("まだスクリーニングの結果がありません")
    return jq_crypto.decrypt(json.loads(box.read_text()), PASS)


def watchlist(sj: dict) -> list[dict]:
    """前日の終値がピボットの −3%〜±0 にいて、総合スコアが付く銘柄（アプリ・通知と同じ条件）。"""
    WORK.mkdir(exist_ok=True)
    for name in ("exclude.json", "disclosures.json"):
        p = DATA / name
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            if name == "disclosures.json":
                j["dilution"] = {}                  # 増資は表示だけ（除外しない）
            (WORK / name).write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    import notify
    notify.DATA = WORK
    notify.disc.cache_clear()
    ex = notify.excluded()
    out = []
    for i in sj.get("items", []):
        if i.get("code") in ex or not i.get("vol50") or not i.get("pivot") or not i.get("close"):
            continue
        if i["close"] > i["pivot"]:                # 前日すでに超えている銘柄は対象外（場中に新しく超えたものだけ）
            continue
        sc = notify.long_score(i)
        if sc is None:
            continue
        out.append({**i, "_score": sc, "_stop": notify.stop_price(i), "_note": notify.jq_note(i)})
    out.sort(key=lambda x: -x["_score"])
    # カップウィズハンドルのハンドル形成中（RS70以上）。買い場はハンドルの高値。両方に当たる銘柄はこちらを優先
    cups = []
    for i in sj.get("items", []):
        k = i.get("cup")
        if (not k or k["stage"] != "handle" or i.get("code") in ex or not i.get("vol50")
                or (i.get("rs") or 0) < notify.CUP_RS or i["close"] > k["pivot"]):
            continue
        d = notify.days_to(i)
        note = notify.jq_note(i) + (f"　⚠決算まで{d}日" if d is not None and 0 <= d <= 14 else "")
        cups.append({**i, "pivot": k["pivot"], "_score": notify.long_score(i) or 0, "_stop": k["stop"],
                     "_note": note, "_cup": True, "_good": bool(k.get("good")), "_label": "☕カップ"})
    have = {x["code"] for x in cups}
    for i, k in notify.double_bottoms(sj, ex):             # ダブルボトム（RS70以上＋増益）。買い場はWの間の山
        if k["stage"] != "form" or i["code"] in have or not i.get("vol50") or i["close"] > k["pivot"]:
            continue
        d = notify.days_to(i)
        note = notify.jq_note(i) + (f"　⚠決算まで{d}日" if d is not None and 0 <= d <= 14 else "")
        cups.append({**i, "pivot": k["pivot"], "_score": notify.long_score(i) or 0, "_stop": k["stop"],
                     "_note": note, "_cup": True, "_good": True, "_label": "Ⓦダブルボトム"})
    cups.sort(key=lambda x: (not x["_good"], -x["rs"]))
    cups = cups[:MAX_WATCH // 2]
    codes = {x["code"] for x in cups}
    return cups + [x for x in out if x["code"] not in codes][:MAX_WATCH - len(cups)]


# ---------------- 場中の株価（Yahoo・約20分遅れ） ----------------
def fetch_intraday(codes: list[str]) -> dict:
    """{code: {"last", "high", "vol", "time"}}。今日の足が無い銘柄（休日・売買なし）は入らない。"""
    import pandas as pd
    import yfinance as yf
    tickers = [f"{c}.T" for c in codes]
    df = None
    for attempt in range(3):
        try:
            df = yf.download(tickers, period="1d", interval="5m", group_by="ticker", auto_adjust=False,
                             threads=True, progress=False, prepost=False)
            break
        except Exception as e:
            log(f"場中の株価の取得に失敗（{attempt + 1}回目）", type(e).__name__)
            time.sleep(15)
    if df is None or df.empty:
        return {}
    today = datetime.now(JST).date()
    out = {}
    for c, t in zip(codes, tickers):
        try:
            sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
        except KeyError:
            continue
        sub = sub.dropna(subset=["Close"])
        if sub.empty:
            continue
        idx = sub.index.tz_convert(JST) if sub.index.tz is not None else sub.index.tz_localize(JST)
        sub = sub[[d.date() == today for d in idx]]
        if sub.empty:
            continue
        last_t = idx[len(idx) - 1].to_pydatetime() + timedelta(minutes=5)   # 最後の5分足が終わる時刻
        out[c] = {"last": float(sub["Close"].iloc[-1]), "high": float(sub["High"].max()),
                  "vol": float(sub["Volume"].fillna(0).sum()), "time": last_t}
    return out


def judge(i: dict, q: dict) -> dict | None:
    p, v50 = i["pivot"], i["vol50"]
    if not (p < q["last"] <= p * UP_MAX):
        return None
    done = elapsed_min(q["time"]) / SESSION
    if done <= 0:
        return None
    pace = q["vol"] / done / v50
    if pace < PACE_MIN or q["vol"] < v50 * DONE_MIN:
        return None
    return {"pace": pace, "over": (q["last"] / p - 1) * 100}


# ---------------- 通知 ----------------
def send(title: str, message: str) -> bool:
    if not TOPIC:
        log("NTFY_TOPIC が未設定のため送信できません")
        return False
    body = {"topic": TOPIC, "title": title, "message": message, "tags": ["rocket"], "priority": 4}
    if APP_URL:
        body["click"] = APP_URL
    for attempt in range(3):
        req = urllib.request.Request("https://ntfy.sh", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=20).read()
            return True
        except Exception as e:
            log(f"送信に失敗（{attempt + 1}回目）:", e)
            time.sleep(30 * (attempt + 1))
    return False


def load_state(today: str) -> dict:
    try:
        s = jq_crypto.decrypt(json.loads(STATE.read_text()), PASS)
        if s.get("date") == today:
            return s
    except Exception:
        pass
    return {"date": today, "sent": []}


def save_state(s: dict):
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(jq_crypto.encrypt(s, PASS)), encoding="utf-8")


def main():
    if not PASS:
        sys.exit("JQ_PASS が未設定です")
    now = datetime.now(JST)
    if now.weekday() >= 5 and not os.environ.get("FORCE"):
        log("土日のため終了")
        return
    today = now.date().isoformat()
    sj = open_screen()
    watch = watchlist(sj)
    if not watch:
        if sj.get("items") and not any(i.get("vol50") for i in sj["items"]):
            log("平均出来高がまだ入っていません。次のスクリーニングのあとから動きます")
        else:
            log("見張る銘柄がありません")
        return
    state = load_state(today)
    watch = [i for i in watch if i["code"] not in state["sent"]]
    log(f"見張る銘柄 {len(watch)}（通知済み {len(state['sent'])}）")
    if not watch:
        return

    quotes = fetch_intraday([i["code"] for i in watch])
    if not quotes:
        log("今日の場中の株価がありません（休日・寄り付き前・取得失敗）")
        return
    log(f"場中の株価 {len(quotes)} 銘柄（最新 {max(q['time'] for q in quotes.values()):%H:%M} ごろ）")

    hits = []
    for i in watch:
        q = quotes.get(i["code"])
        if q and (j := judge(i, q)):
            hits.append((i, q, j))
    log(f"ブレイク {len(hits)} 銘柄")
    if not hits:
        return

    hits.sort(key=lambda h: (not h[0].get("_cup"), not h[0]["_good"], -h[0]["_score"]) if h[0].get("_cup")
              else (True, True, -h[0]["_score"]))      # カップ・ダブルボトム（増益が先）→ 通常の候補（点数順）
    lines = []
    for i, q, j in hits[:8]:
        lines.append(f"{i['code']} {i['name']}（{('◎増益・' if i['_good'] else '') + i['_label'] + '・RS' + str(round(i['rs'])) if i.get('_cup') else str(i['_score']) + '点'}）{i['_note']}\n"
                     f"　{round(q['last']):,}円＝ピボット{j['over']:+.1f}%・出来高ペース{j['pace']:.1f}倍"
                     f"・損切り{round(i['_stop']):,}円")
    t = max(q["time"] for _, q, _ in hits)
    msg = "\n".join(lines) + f"\n\n{t:%H:%M}ごろの株価（約20分遅れ）。引けで上半分を保てるか確認を。"
    if not send(f"{FLAG} ブレイク {len(hits)}銘柄", msg):
        sys.exit("通知を送れませんでした（記録は保存しないので、次回また送ります）")
    log("送信しました")
    state["sent"] += [i["code"] for i, _, _ in hits]
    save_state(state)


if __name__ == "__main__":
    main()
