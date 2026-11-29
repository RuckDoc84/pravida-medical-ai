"""Local transactional bearer ledger. The application never logs a credential."""

import ctypes
import errno
import fcntl
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path

TOKEN = re.compile(r"([0-9a-f]{32})\.[A-Za-z0-9_-]{43}", re.ASCII)
RETENTION_SECONDS = 30 * 86400
MAX_PAGES = 16384
SCHEMA = """
CREATE TABLE budgets (
 id TEXT PRIMARY KEY, max_requests INTEGER NOT NULL, max_inputs INTEGER NOT NULL,
 max_completions INTEGER NOT NULL, requests INTEGER NOT NULL DEFAULT 0,
 inputs INTEGER NOT NULL DEFAULT 0, completions INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE credentials (
 id TEXT PRIMARY KEY, budget TEXT NOT NULL REFERENCES budgets(id),
 digest BLOB NOT NULL, expires INTEGER NOT NULL, revoked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE runs (
 id TEXT PRIMARY KEY, credential TEXT NOT NULL REFERENCES credentials(id),
 profile TEXT NOT NULL, input_tokens INTEGER NOT NULL, completion_limit INTEGER NOT NULL,
 request_units INTEGER NOT NULL DEFAULT 1, started INTEGER NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('active','complete','uncertain','cleared')),
 ended INTEGER, actual_completion INTEGER
);
CREATE INDEX runs_state ON runs(state, ended);
PRAGMA user_version = 1;
"""


class Denied(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message
        super().__init__(message)


def _darwin_acl_api():
    if sys.platform != "darwin":
        return None
    # Signatures and constants follow the Darwin SDK's sys/acl.h.
    api = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    api.acl_get_link_np.argtypes = (ctypes.c_char_p, ctypes.c_int)
    api.acl_get_link_np.restype = ctypes.c_void_p
    api.acl_get_entry.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
    api.acl_get_tag_type.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))
    api.acl_free.argtypes = (ctypes.c_void_p,)
    return api


_ACL = _darwin_acl_api()


def _reject_acl_grants(path):
    # POSIX ACL grants on Linux are limited by the group-class bits already checked here.
    if _ACL is None:
        return
    acl = _ACL.acl_get_link_np(os.fsencode(path), 0x100)  # ACL_TYPE_EXTENDED; no link following
    if not acl:
        if ctypes.get_errno() == errno.ENOENT:  # Darwin's no-extended-ACL indication
            return
        raise PermissionError("Cannot verify state path ACL")
    try:
        entry, tag = ctypes.c_void_p(), ctypes.c_int()
        index = 0  # ACL_FIRST_ENTRY
        while True:
            status = _ACL.acl_get_entry(acl, index, ctypes.byref(entry))
            if status != 0:
                if ctypes.get_errno() != errno.EINVAL:  # Darwin signals end of entries with EINVAL
                    raise PermissionError("Cannot read state path ACL entries")
                break
            if _ACL.acl_get_tag_type(entry, ctypes.byref(tag)) != 0 or tag.value != 2:  # ACL_EXTENDED_DENY
                raise PermissionError("Allow ACL entries are not permitted on the state path")
            index = -1  # ACL_NEXT_ENTRY
    finally:
        _ACL.acl_free(acl)


def _trust_ancestors(path):
    for directory in reversed(path.parents):
        info = directory.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid not in (0, os.getuid())
            or (info.st_mode & 0o022 and not (info.st_uid == 0 and info.st_mode & stat.S_ISVTX))
        ):
            raise PermissionError("State path has a replaceable or untrusted ancestor")
        _reject_acl_grants(directory)


def secure(path, is_dir):
    info = path.lstat()
    kind, mode = (stat.S_ISDIR, 0o700) if is_dir else (stat.S_ISREG, 0o600)
    if (
        not kind(info.st_mode)
        or stat.S_IMODE(info.st_mode) != mode
        or info.st_uid != os.getuid()
        or info.st_dev != Path.home().stat().st_dev
        or (not is_dir and info.st_nlink != 1)
    ):
        raise PermissionError("State must be owner-only on the internal home filesystem")
    _reject_acl_grants(path)


class Store:
    def __init__(self, path):
        self.path = Path(os.path.abspath(Path(path).expanduser()))
        if self.path.resolve() != self.path:
            raise PermissionError("State path must not use symbolic links")

    @classmethod
    def initialize(cls, path):
        obj = cls(path)
        _trust_ancestors(obj.path.parent)
        obj.path.parent.mkdir(mode=0o700, exist_ok=True)
        secure(obj.path.parent, True)
        fd = os.open(obj.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        with obj.connect() as db:
            db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "\nCOMMIT;")
        return obj

    @contextmanager
    def connect(self):
        _trust_ancestors(self.path.parent)
        secure(self.path.parent, True)
        secure(self.path, False)
        for suffix in ("-journal", "-wal", "-shm"):
            sidecar = self.path.with_name(self.path.name + suffix)
            try:
                secure(sidecar, False)
            except FileNotFoundError:
                pass
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=0.25, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA synchronous = EXTRA")
            if sys.platform == "darwin":
                db.execute("PRAGMA fullfsync = ON")
                fsync_flag = db.execute("PRAGMA fullfsync").fetchone()
                if fsync_flag is None or fsync_flag[0] != 1:
                    raise sqlite3.DatabaseError("Full filesystem synchronization unavailable")
            pages = db.execute(f"PRAGMA max_page_count = {MAX_PAGES}").fetchone()[0]
            if (
                pages != MAX_PAGES
                or db.execute("PRAGMA synchronous").fetchone()[0] != 3
                or db.execute("PRAGMA page_size").fetchone()[0] != 4096
                or db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"
            ):
                raise sqlite3.DatabaseError("Unexpected state storage settings")
            yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                    raise sqlite3.DatabaseError("Unexpected state schema")
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @contextmanager
    def operator_lock(self):
        _trust_ancestors(self.path.parent)
        secure(self.path.parent, True)
        lock = self.path.with_name(self.path.name + ".lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            secure(lock, False)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(fd)

    @staticmethod
    def _new(db, budget, valid_seconds):
        cid = secrets.token_hex(16)
        bearer = cid + "." + secrets.token_urlsafe(32)
        db.execute(
            "INSERT INTO credentials(id,budget,digest,expires) VALUES (?,?,?,?)",
            (
                cid,
                budget,
                hashlib.sha256(bearer.encode("ascii")).digest(),
                int(time.time()) + valid_seconds,
            ),
        )
        return cid, bearer

    @staticmethod
    def _validate(*values):
        if any(type(n) is not int or not 1 <= n <= 10**12 for n in values):
            raise ValueError("Invalid positive allocation")

    def issue(self, valid_seconds=7 * 86400, requests=1000, inputs=8_000_000, completions=2_000_000):
        self._validate(valid_seconds, requests, inputs, completions)
        with self.transaction() as db:
            budget = secrets.token_hex(16)
            db.execute(
                "INSERT INTO budgets(id,max_requests,max_inputs,max_completions) VALUES (?,?,?,?)",
                (budget, requests, inputs, completions),
            )
            return self._new(db, budget, valid_seconds)

    def revoke(self, cid):
        with self.transaction() as db:
            if db.execute("UPDATE credentials SET revoked=1 WHERE id=?", (cid,)).rowcount != 1:
                raise ValueError("Unknown credential")

    def rotate(self, cid, valid_seconds=7 * 86400):
        self._validate(valid_seconds)
        with self.transaction() as db:
            row = db.execute("SELECT budget FROM credentials WHERE id=? AND revoked=0", (cid,)).fetchone()
            if row is None:
                raise ValueError("Credential is unknown or revoked")
            db.execute("UPDATE credentials SET revoked=1 WHERE id=?", (cid,))
            return self._new(db, row["budget"], valid_seconds)

    @staticmethod
    def _auth(db, bearer):
        match = TOKEN.fullmatch(bearer)
        if not match:
            raise Denied(401, "Unauthorized")
        cid = match[1]
        row = db.execute("SELECT * FROM credentials WHERE id=?", (cid,)).fetchone()
        digest = hashlib.sha256(bearer.encode("ascii")).digest()
        ok = hmac.compare_digest(digest, row["digest"] if row else bytes(32))
        if not ok or row is None or row["revoked"] or row["expires"] <= time.time():
            raise Denied(401, "Unauthorized")
        return row

    def authenticate(self, bearer):
        with self.transaction() as db:
            return self._auth(db, bearer)["id"]

    def reserve(self, bearer, profile, inputs, completions, simultaneous):
        self._validate(inputs, completions, simultaneous)
        if profile not in ("lingsante-native", "lingsante-r256", "lingsante-r1024", "lingsante-thinking"):
            raise ValueError("Invalid audit profile")
        with self.transaction() as db:
            row = self._auth(db, bearer)
            if db.execute("SELECT 1 FROM runs WHERE state='uncertain' LIMIT 1").fetchone():
                raise Denied(503, "Upstream requires operator review")
            if db.execute("SELECT count(*) FROM runs WHERE state='active'").fetchone()[0] >= simultaneous:
                raise Denied(429, "Inference server busy")
            now = int(time.time())
            db.execute(
                "DELETE FROM runs WHERE state IN ('complete','cleared') AND ended < ?",
                (now - RETENTION_SECONDS,),
            )
            if (
                db.execute(
                    """UPDATE budgets SET requests=requests+1, inputs=inputs+?,
                             completions=completions+? WHERE id=? AND requests < max_requests
                             AND inputs <= max_inputs-? AND completions <= max_completions-?""",
                    (inputs, completions, row["budget"], inputs, completions),
                ).rowcount
                != 1
            ):
                raise Denied(429, "Credential allocation exhausted")
            rid = secrets.token_hex(16)
            db.execute(
                """INSERT INTO runs(id,credential,profile,input_tokens,completion_limit,started,state)
                          VALUES (?,?,?,?,?,?,'active')""",
                (rid, row["id"], profile, inputs, completions, now),
            )
            return rid

    def finish(self, rid, actual):
        state = "uncertain" if actual is None else "complete"
        with self.transaction() as db:
            if (
                db.execute(
                    "UPDATE runs SET state=?, ended=?, actual_completion=? WHERE id=? AND state='active'",
                    (state, int(time.time()), actual, rid),
                ).rowcount
                != 1
            ):
                raise sqlite3.DatabaseError("Active reservation missing")

    def recover_on_startup(self):
        with self.transaction() as db:
            db.execute(
                "UPDATE runs SET state='uncertain', ended=? WHERE state='active'", (int(time.time()),)
            )

    def clear_offline(self, rid):
        with self.operator_lock(), self.transaction() as db:
            if (
                db.execute(
                    "UPDATE runs SET state='cleared', ended=? WHERE id=? AND state IN ('active','uncertain')",
                    (int(time.time()), rid),
                ).rowcount
                != 1
            ):
                raise ValueError("No unresolved request with this ID")

    def status(self):
        with self.transaction() as db:
            return tuple(
                dict(row)
                for row in db.execute(
                    "SELECT id,state,started FROM runs WHERE state IN ('active','uncertain') ORDER BY started"
                )
            )

    def credentials(self):
        with self.transaction() as db:
            return tuple(
                dict(row)
                for row in db.execute("""SELECT c.id,c.expires,c.revoked,
                b.max_requests,b.max_inputs,b.max_completions,b.requests,b.inputs,b.completions
                FROM credentials c JOIN budgets b ON c.budget=b.id ORDER BY c.expires,c.id""")
            )
