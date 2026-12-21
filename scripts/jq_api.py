"""J-Quants API（V2）の取得まわり：APIキー（x-api-key）、ページ送り、回数制限（429）への対応。"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://api.jquants.com/v2"
KEY = os.environ.get("JQUANTS_API_KEY", "").strip()
# 1分あたりの上限：Standard は全体120回、財務情報（/fins/summary）は60回。余裕をみて間隔をあける
PACE = {"/fins/summary": 1.1}
DEFAULT_PACE = 0.6
_last = [0.0]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def get(path: str, params: dict | None = None) -> list[dict]:
    """data 配列を全ページぶん返す。範囲外（400/404）は空。認証エラーは止める。"""
    params = dict(params or {})
    pace = PACE.get(path, DEFAULT_PACE)
    out, key = [], None
    while True:
        q = dict(params, **({"pagination_key": key} if key else {}))
        url = f"{BASE}{path}" + (f"?{urllib.parse.urlencode(q)}" if q else "")
        for attempt in range(5):
            wait = pace - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
            try:
                req = urllib.request.Request(url, headers={"x-api-key": KEY, "User-Agent": "jq-screener"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    j = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    log("  回数制限（429）。2分待ちます")
                    time.sleep(125)
                    continue
                if e.code in (400, 404):
                    return out
                if e.code in (401, 403):
                    sys.exit(f"J-Quants の認証エラー（{e.code}）：{path}。APIキーと契約プランを確認してください")
                log(f"  {path} HTTP {e.code}（{attempt + 1}回目）")
                time.sleep(15)
            except Exception as e:
                log(f"  {path} 通信エラー（{attempt + 1}回目）", type(e).__name__)
                time.sleep(15)
        else:
            raise RuntimeError(f"{path} を取得できませんでした")
        out += j.get("data") or []
        key = j.get("pagination_key")
        if not key:
            return out


def num(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def code4(c) -> str:
    """J-Quants の5桁コード（末尾0）→ アプリで使う4桁。"""
    c = str(c or "").strip()
    return c[:4] if len(c) == 5 else c


def is_common(c) -> bool:
    """普通株（5桁コードの末尾が0）か。優先株など（例：25935）は4桁にすると普通株（25930）と重なるので使わない。"""
    c = str(c or "").strip()
    return len(c) != 5 or c.endswith("0")
