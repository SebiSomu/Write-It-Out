"""Passphrase lock for the journal.

The passphrase is stretched with Argon2id into a 256-bit key, and that key opens
the SQLCipher database. Only the salt and Argon2 parameters are stored (in
data/kdf.json); they are not secret. The key lives in this process's memory
while unlocked and is dropped on lock, on idle timeout, or when the server stops.
"""
import json
import os
import sqlite3 as plain_sqlite
import threading
import time
from pathlib import Path

import sqlcipher3
from argon2.low_level import Type, hash_secret_raw

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "journal.sqlite3"
KDF_PATH = DATA_DIR / "kdf.json"

# Argon2id: 64 MiB memory, 3 passes, 4 lanes (OWASP-recommended range). ~0.3-1 s per try.
ARGON2 = {"time_cost": 3, "memory_cost": 64 * 1024, "parallelism": 4, "hash_len": 32}
IDLE_SECONDS = 15 * 60
MIN_PASSPHRASE = 8


class Locked(Exception):
    pass


class VaultError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


_lock = threading.Lock()
_key: bytes | None = None
_last_seen = 0.0
_failures = 0


def _derive(passphrase: str, kdf: dict) -> bytes:
    return hash_secret_raw(
        passphrase.encode("utf-8"), bytes.fromhex(kdf["salt"]),
        time_cost=kdf["time_cost"], memory_cost=kdf["memory_cost"],
        parallelism=kdf["parallelism"], hash_len=kdf["hash_len"], type=Type.ID,
    )


def key_pragma(key: bytes) -> str:
    # Raw-key form: SQLCipher uses these bytes directly instead of running its own PBKDF2.
    return f"PRAGMA key = \"x'{key.hex()}'\""


def _opens(key: bytes) -> bool:
    con = sqlcipher3.connect(DB_PATH)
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


def _encrypt_existing(key: bytes) -> None:
    """Encrypt a journal created before encryption existed, then replace it."""
    tmp = DB_PATH.with_suffix(".encrypting")
    tmp.unlink(missing_ok=True)
    con = sqlcipher3.connect(DB_PATH)  # no key: opens the plaintext file
    try:
        con.execute(f"ATTACH DATABASE ? AS encrypted KEY \"x'{key.hex()}'\"", (str(tmp),))
        con.execute("SELECT sqlcipher_export('encrypted')")
        con.execute("DETACH DATABASE encrypted")
    finally:
        con.close()
    os.replace(tmp, DB_PATH)


def status() -> str:
    _expire_if_idle()
    if not KDF_PATH.exists():
        return "new"
    return "unlocked" if _key else "locked"


def setup(passphrase: str) -> None:
    global _key, _last_seen
    with _lock:
        if KDF_PATH.exists():
            raise VaultError(409, "A passphrase is already set")
        if len(passphrase) < MIN_PASSPHRASE:
            raise VaultError(422, f"Use at least {MIN_PASSPHRASE} characters")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        kdf = {"version": 1, "kdf": "argon2id", "salt": os.urandom(16).hex(), **ARGON2}
        key = _derive(passphrase, kdf)
        if DB_PATH.exists() and _is_plaintext(DB_PATH):
            _encrypt_existing(key)
        tmp = KDF_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(kdf, indent=2), encoding="utf-8")
        os.replace(tmp, KDF_PATH)  # written last: a failed setup leaves no lock behind
        _key, _last_seen = key, time.monotonic()


def unlock(passphrase: str) -> None:
    global _key, _last_seen, _failures
    with _lock:
        if not KDF_PATH.exists():
            raise VaultError(409, "No passphrase is set yet")
        if not DB_PATH.exists():
            raise VaultError(500, "The journal file is missing from backend/data")
        if _failures:  # slow down repeated guesses: 1 s, 2 s, ... up to 30 s
            time.sleep(min(_failures, 30))
        key = _derive(passphrase, json.loads(KDF_PATH.read_text(encoding="utf-8")))
        if not _opens(key):
            _failures += 1
            raise VaultError(401, "That passphrase is wrong")
        _failures = 0
        _key, _last_seen = key, time.monotonic()


def lock() -> None:
    global _key
    _key = None


def _expire_if_idle() -> None:
    if _key and time.monotonic() - _last_seen > IDLE_SECONDS:
        lock()


def current_key() -> bytes:
    """Key for the open journal; raises Locked otherwise. Counts as activity."""
    global _last_seen
    _expire_if_idle()
    if _key is None:
        raise Locked()
    _last_seen = time.monotonic()
    return _key
