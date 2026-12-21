"""
J-Quants 版の通知。中身は notify.py（Yahoo 版と同じ通知の仕組み）で、暗号化したデータを開いてから動かす。

  - data/screen.enc.json を合言葉（JQ_PASS）で開き、作業場所（.jqwork/、コミットしない）に置く
  - 前回の通知状態も暗号化して data/notify_state.enc.json に保存する（候補の銘柄名を公開しないため）
  - 増資の届出は、この版ではトップ3から外さない（警告の表示だけ）ので、通知でも外さない
必要な Secret：JQ_PASS、NTFY_TOPIC
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jq_crypto

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = ROOT / ".jqwork"
PASS = os.environ.get("JQ_PASS", "").strip()


def main():
    if not PASS:
        sys.exit("JQ_PASS が未設定です")
    WORK.mkdir(exist_ok=True)
    box = DATA / "screen.enc.json"
    if not box.exists():
        sys.exit("まだスクリーニングの結果がありません")
    (WORK / "screen.json").write_text(json.dumps(jq_crypto.decrypt(json.loads(box.read_text()), PASS),
                                                 ensure_ascii=False), encoding="utf-8")
    st = DATA / "notify_state.enc.json"
    if st.exists():
        (WORK / "notify_state.json").write_text(json.dumps(jq_crypto.decrypt(json.loads(st.read_text()), PASS),
                                                           ensure_ascii=False), encoding="utf-8")
    for name in ("exclude.json", "disclosures.json"):
        p = DATA / name
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            if name == "disclosures.json":
                j["dilution"] = {}                      # 増資は表示だけ（除外しない）
            (WORK / name).write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")

    import notify
    notify.DATA = WORK
    notify.main()                                       # 送信に失敗したらここで止まる（状態は保存しない）

    s = WORK / "notify_state.json"
    if s.exists():
        st.write_text(json.dumps(jq_crypto.encrypt(json.loads(s.read_text(encoding="utf-8")), PASS)), encoding="utf-8")


if __name__ == "__main__":
    main()
