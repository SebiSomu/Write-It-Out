"""Local accounts, each with its own encrypted journal.

Layout under data/:
    users.json                 account names -> folder (no secrets)
    users/<folder>/journal.sqlite3   SQLCipher database
    users/<folder>/kdf.json          Argon2id salt + parameters (not secret)

The password is stretched with Argon2id into a 256-bit key that opens that
account's SQLCipher file. There is no stored password hash: a correct password
is whatever successfully decrypts the journal. The key lives only in this
process's memory while someone is logged in, and is dropped on log out, on
idle timeout, or when the server stops. There is no password reset.
"""
import json
import os
import re
import secrets
import shutil
import sqlite3 as plain_sqlite
import threading
import time
from pathlib import Path

import sqlcipher3
from argon2.low_level import Type, hash_secret_raw

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
USERS_PATH = DATA_DIR / "users.json"
USERS_DIR = DATA_DIR / "users"
LEGACY_DB = DATA_DIR / "journal.sqlite3"   # single-journal versions
LEGACY_KDF = DATA_DIR / "kdf.json"

# Argon2id: 64 MiB memory, 3 passes, 4 lanes (OWASP-recommended range). ~0.3-1 s per try.
ARGON2 = {"time_cost": 3, "memory_cost": 64 * 1024, "parallelism": 4, "hash_len": 32}
IDLE_SECONDS = 15 * 60
MIN_PASSWORD = 8
USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{3,32}$")
GENERIC_LOGIN_ERROR = "Wrong username or password"


class Locked(Exception):
    pass


class VaultError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


_lock = threading.Lock()
_session: dict | None = None   # {"username", "dir", "key"}
_last_seen = 0.0
_failures = 0


# ---------- key derivation ----------

def _derive(password: str, kdf: dict) -> bytes:
    return hash_secret_raw(
        password.encode("utf-8"), bytes.fromhex(kdf["salt"]),
        time_cost=kdf["time_cost"], memory_cost=kdf["memory_cost"],
        parallelism=kdf["parallelism"], hash_len=kdf["hash_len"], type=Type.ID,
    )


def key_pragma(key: bytes) -> str:
    # Raw-key form: SQLCipher uses these bytes directly instead of running its own PBKDF2.
    return f"PRAGMA key = \"x'{key.hex()}'\""


def _new_kdf() -> dict:
    return {"version": 1, "kdf": "argon2id", "salt": os.urandom(16).hex(), **ARGON2}


def _opens(db: Path, key: bytes) -> bool:
    con = sqlcipher3.connect(db)
    try:
        con.execute("PRAGMA cipher_log_level = NONE")  # a wrong key is expected here, not an error
        con.execute(key_pragma(key))
        con.execute("SELECT count(*) FROM sqlite_master").fetchone()
        return True
    except sqlcipher3.DatabaseError:
        return False
    finally:
        con.close()


def _is_plaintext(path: Path) -> bool:
    con = plain_sqlite.connect(path)
    try:
        con.execute("SELECT count(*) FROM sqlite_master").fetchone()
        return True
    except plain_sqlite.DatabaseError:
        return False
    finally:
        con.close()


def _encrypt_in_place(db: Path, key: bytes) -> None:
    tmp = db.with_suffix(".encrypting")
    tmp.unlink(missing_ok=True)
    con = sqlcipher3.connect(db)  # no key: opens the plaintext file
    try:
        con.execute(f"ATTACH DATABASE ? AS encrypted KEY \"x'{key.hex()}'\"", (str(tmp),))
        con.execute("SELECT sqlcipher_export('encrypted')")
        con.execute("DETACH DATABASE encrypted")
    finally:
        con.close()
    os.replace(tmp, db)


# ---------- account list ----------

def _read_users() -> list[dict]:
    if not USERS_PATH.exists():
        return []
    return json.loads(USERS_PATH.read_text(encoding="utf-8"))["users"]


def _write_users(users: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = USERS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"users": users}, indent=2), encoding="utf-8")
    os.replace(tmp, USERS_PATH)


def _find(username: str) -> dict | None:
    wanted = username.strip().lower()
    return next((u for u in _read_users() if u["key"] == wanted), None)


def legacy_state() -> str:
    """'encrypted' or 'plain' if a journal from the single-journal versions exists and no account does."""
    if _read_users() or not LEGACY_DB.exists():
        return "none"
    if LEGACY_KDF.exists():
        return "encrypted"
    return "plain" if _is_plaintext(LEGACY_DB) else "none"


def _check_username(username: str) -> str:
    name = username.strip()
    if not USERNAME_RE.match(name):
        raise VaultError(422, "Use 3–32 letters, numbers, dots, dashes or underscores for the username")
    return name


def _check_password(password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise VaultError(422, f"Use at least {MIN_PASSWORD} characters for the password")


def _start(user: dict, key: bytes) -> None:
    global _session, _last_seen, _failures
    _session = {"username": user["username"], "dir": user["dir"], "key": key}
    _last_seen = time.monotonic()
    _failures = 0


# ---------- public API ----------

def status() -> dict:
    _expire_if_idle()
    return {
        "status": "in" if _session else "out",
        "username": _session["username"] if _session else None,
        "has_accounts": bool(_read_users()),
        "legacy": legacy_state(),
        "min_password": MIN_PASSWORD,
    }


def register(username: str, password: str) -> None:
    with _lock:
        name = _check_username(username)
        _check_password(password)
        if _find(name):
            raise VaultError(409, "That username is taken")
        legacy = legacy_state()
        if legacy == "encrypted":
            raise VaultError(409, "Move your existing journal into an account first")
        kdf = _new_kdf()
        key = _derive(password, kdf)
        folder = "u_" + secrets.token_hex(8)
        path = USERS_DIR / folder
        path.mkdir(parents=True)
        try:
            if legacy == "plain":                      # adopt the first, unencrypted journal
                shutil.move(str(LEGACY_DB), path / "journal.sqlite3")
                _encrypt_in_place(path / "journal.sqlite3", key)
            (path / "kdf.json").write_text(json.dumps(kdf, indent=2), encoding="utf-8")
            user = {"username": name, "key": name.lower(), "dir": folder}
            _write_users(_read_users() + [user])        # written last: a failed setup leaves no account
        except Exception:
            if legacy == "plain" and not LEGACY_DB.exists() and (path / "journal.sqlite3").exists():
                shutil.move(str(path / "journal.sqlite3"), LEGACY_DB)
            shutil.rmtree(path, ignore_errors=True)
            raise
        _start(user, key)


def claim_legacy(username: str, password: str) -> None:
    """Move a journal made by the passphrase-only version into a new account. Its passphrase is the password."""
    global _failures
    with _lock:
        name = _check_username(username)
        if legacy_state() != "encrypted":
            raise VaultError(409, "There is no existing journal to move")
        if _failures:
            time.sleep(min(_failures, 30))
        kdf = json.loads(LEGACY_KDF.read_text(encoding="utf-8"))
        key = _derive(password, kdf)
        if not _opens(LEGACY_DB, key):
            _failures += 1
            raise VaultError(401, "That isn't the passphrase of the existing journal")
        folder = "u_" + secrets.token_hex(8)
        path = USERS_DIR / folder
        path.mkdir(parents=True)
        shutil.move(str(LEGACY_DB), path / "journal.sqlite3")
        shutil.move(str(LEGACY_KDF), path / "kdf.json")
        user = {"username": name, "key": name.lower(), "dir": folder}
        _write_users([user])
        _start(user, key)


def login(username: str, password: str) -> None:
    global _failures
    with _lock:
        if _failures:  # slow down repeated guesses: 1 s, 2 s, ... up to 30 s
            time.sleep(min(_failures, 30))
        user = _find(username)
        if user is None:
            _derive(password, {"salt": "00" * 16, **ARGON2})  # same cost, so timing doesn't reveal usernames
            _failures += 1
            raise VaultError(401, GENERIC_LOGIN_ERROR)
        base = USERS_DIR / user["dir"]
        key = _derive(password, json.loads((base / "kdf.json").read_text(encoding="utf-8")))
        if not _opens(base / "journal.sqlite3", key):
            _failures += 1
            raise VaultError(401, GENERIC_LOGIN_ERROR)
        _start(user, key)


def logout() -> None:
    global _session
    _session = None


def delete_account(password: str) -> None:
    global _session
    with _lock:
        s = _require()
        base = USERS_DIR / s["dir"]
        key = _derive(password, json.loads((base / "kdf.json").read_text(encoding="utf-8")))
        if not _opens(base / "journal.sqlite3", key):
            raise VaultError(401, "That password is wrong")
        _session = None
        shutil.rmtree(base)
        _write_users([u for u in _read_users() if u["dir"] != s["dir"]])


# ---------- session ----------

def _expire_if_idle() -> None:
    if _session and time.monotonic() - _last_seen > IDLE_SECONDS:
        logout()


def _require() -> dict:
    global _last_seen
    _expire_if_idle()
    if _session is None:
        raise Locked()
    _last_seen = time.monotonic()
    return _session


def current_key() -> bytes:
    return _require()["key"]


def current_db_path() -> Path:
    return USERS_DIR / _require()["dir"] / "journal.sqlite3"
