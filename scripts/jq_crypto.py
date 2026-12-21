"""
J-Quants のデータを公開リポジトリに置くための暗号化（合言葉で AES-GCM）。

J-Quants の規約では、データを他人が見られる形で配布できない。そこで Actions で暗号化してから保存し、
合言葉（Secret の JQ_PASS）を入れた端末のブラウザだけが中身を読めるようにする。
形式：{"v":1,"kdf":"PBKDF2-SHA256","iter":N,"salt":b64,"iv":b64,"ct":b64}、中身は gzip した JSON。
index.html の jqDecrypt() と同じ手順で復号できる。
"""

from __future__ import annotations

import base64
import gzip
import json
import os

ITER = 200_000


def _key(passphrase: str, salt: bytes, iterations: int) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations).derive(passphrase.encode("utf-8"))


def encrypt(obj, passphrase: str) -> dict:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, iv = os.urandom(16), os.urandom(12)
    data = gzip.compress(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    ct = AESGCM(_key(passphrase, salt, ITER)).encrypt(iv, data, None)
    b = lambda x: base64.b64encode(x).decode("ascii")
    return {"v": 1, "kdf": "PBKDF2-SHA256", "iter": ITER, "salt": b(salt), "iv": b(iv), "ct": b(ct)}


def decrypt(box: dict, passphrase: str):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    d = lambda k: base64.b64decode(box[k])
    raw = AESGCM(_key(passphrase, d("salt"), int(box.get("iter", ITER)))).decrypt(d("iv"), d("ct"), None)
    return json.loads(gzip.decompress(raw).decode("utf-8"))
