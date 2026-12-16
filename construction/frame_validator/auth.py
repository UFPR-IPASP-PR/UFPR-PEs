import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
USERS_FILE = BASE_DIR / "users.json"
SECRET_FILE = BASE_DIR / "secret.key"
AUTH_LOG = BASE_DIR / "auth_log.jsonl"

SESSION_COOKIE = "fv_session"
SESSION_TTL = 12 * 3600

SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1

_users_cache = {"mtime": None, "data": {}}
_secret_cache = {"value": None}


def write_private_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        algo, n, r, p, salt_hex, digest_hex = stored.split("$")
    except (AttributeError, ValueError):
        return False
    if algo != "scrypt":
        return False
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=int(n), r=int(r), p=int(p))
    return hmac.compare_digest(digest, bytes.fromhex(digest_hex))


def load_users():
    if not USERS_FILE.is_file():
        return {}
    mtime = USERS_FILE.stat().st_mtime_ns
    if _users_cache["mtime"] != mtime:
        _users_cache["data"] = json.loads(USERS_FILE.read_text(encoding="utf-8"))
        _users_cache["mtime"] = mtime
    return _users_cache["data"]


def is_active(name):
    user = load_users().get(name or "")
    return bool(user and user.get("active"))


def check_credentials(name, password):
    user = load_users().get(name)
    if not user or not user.get("active"):
        return False
    return verify_password(password, user.get("hash"))


def _secret():
    if _secret_cache["value"] is None:
        if not SECRET_FILE.is_file():
            fd = os.open(SECRET_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(secrets.token_hex(32))
        _secret_cache["value"] = SECRET_FILE.read_text().strip().encode()
    return _secret_cache["value"]


def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload):
    return _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())


def make_token(name):
    body = json.dumps({"u": name, "exp": int(time.time()) + SESSION_TTL})
    payload = _b64(body.encode())
    return f"{payload}.{_sign(payload)}"


def read_token(token):
    try:
        payload, sig = token.split(".")
    except (AttributeError, ValueError):
        return None
    if not hmac.compare_digest(sig, _sign(payload)):
        return None
    try:
        data = json.loads(_unb64(payload))
    except ValueError:
        return None
    if data.get("exp", 0) < time.time():
        return None
    name = data.get("u")
    return name if is_active(name) else None


def log_auth(event, name, ok):
    entry = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "event": event,
        "annotator": name,
        "ok": ok,
    }
    with AUTH_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")