"""Anonymous sessions, expiring file links and persistent public-use limits."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time


@dataclass(frozen=True)
class PublicLimits:
    upload_bytes: int = 500 * 1024**2
    video_seconds: int = 0
    active_per_session: int = 1
    attempts_per_hour: int = 0
    sessions_per_hour: int = 30
    runtime_seconds: int = 0
    retention_hours: int = 24
    download_seconds: int = 900

    def __post_init__(self):
        if any(type(value) is not int or value < (0 if name in {"video_seconds", "runtime_seconds", "attempts_per_hour"} else 1)
               for name, value in vars(self).items()):
            raise ValueError("Public limits must be positive integers; video/runtime seconds and attempts per hour may be zero (unlimited)")


class LimitExceeded(Exception):
    pass


class PublicAccess:
    session_seconds = 30 * 86400

    def __init__(self, data_dir: Path, limits: PublicLimits):
        self.limits = limits
        data_dir.mkdir(parents=True, exist_ok=True)
        secret_file = data_dir / "session-secret"
        try:
            fd = os.open(secret_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            self.secret = secret_file.read_bytes()
        else:
            self.secret = secrets.token_bytes(32)
            with os.fdopen(fd, "wb") as handle:
                handle.write(self.secret)
        if len(self.secret) != 32:
            raise ValueError("Invalid session-secret; restore it from backup")
        self.database = data_dir / "usage.sqlite3"
        with sqlite3.connect(self.database) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS events (kind TEXT, bucket TEXT, created REAL)")
            db.execute("CREATE INDEX IF NOT EXISTS events_lookup ON events(kind,bucket,created)")

    def _signature(self, value: str) -> str:
        return hmac.new(self.secret, value.encode(), hashlib.sha256).hexdigest()

    def verify_session(self, token: str) -> str | None:
        if len(token) > 200:
            return None
        parts = token.split(".")
        if (len(parts) != 3 or not re.fullmatch(r"[a-f0-9]{32}", parts[0])
                or not re.fullmatch(r"[0-9]{1,12}", parts[1]) or not re.fullmatch(r"[a-f0-9]{64}", parts[2])):
            return None
        owner, expiry, signature = parts
        if int(expiry) <= time.time() or not hmac.compare_digest(signature, self._signature(f"session:{owner}.{expiry}")):
            return None
        return owner

    def session(self, ip: str, token: str = "") -> dict:
        owner = self.verify_session(token)
        if owner is None:
            self.consume([("session-creation", self._signature(ip), self.limits.sessions_per_hour)])
            owner = secrets.token_hex(16)
        expires = int(time.time()) + self.session_seconds
        payload = f"{owner}.{expires}"
        return {"token": f"{payload}.{self._signature('session:' + payload)}", "expires_at": expires}

    def consume(self, buckets: list[tuple[str, str, int]]) -> None:
        """Check all limits and increment together; cannot bypass by racing requests."""
        now = time.time()
        with sqlite3.connect(self.database, timeout=10) as db:
            db.execute("BEGIN IMMEDIATE")
            for kind, bucket, limit in buckets:
                count = db.execute("SELECT COUNT(*) FROM events WHERE kind=? AND bucket=? AND created>?",
                                   (kind, bucket, now - 3600)).fetchone()[0]
                if count >= limit:
                    raise LimitExceeded("Đã đạt giới hạn lượt dùng trong 60 phút gần nhất. Vui lòng thử lại sau.")
            for kind, bucket, _ in buckets:
                db.execute("INSERT INTO events VALUES (?,?,?)", (kind, bucket, now))
            db.execute("DELETE FROM events WHERE created <= ?", (now - 3600,))

    def attempt(self, owner: str, ip: str) -> None:
        if self.limits.attempts_per_hour == 0:
            return
        # Hash IP addresses at rest; also cap a client that keeps creating new sessions.
        self.consume([("session-attempt", owner, self.limits.attempts_per_hour),
                      ("ip-attempt", self._signature(ip), self.limits.attempts_per_hour)])

    def download(self, job_id: str, output_id: str) -> str:
        expiry = int(time.time()) + self.limits.download_seconds
        signature = self._signature(f"file:{job_id}:{output_id}:{expiry}")
        return f"/api/jobs/{job_id}/outputs/{output_id}?expires={expiry}&token={signature}"

    def verify_download(self, job_id: str, output_id: str, expiry: str, token: str) -> bool:
        if not re.fullmatch(r"[0-9]{1,12}", expiry) or not re.fullmatch(r"[a-f0-9]{64}", token):
            return False
        if not time.time() < int(expiry) <= time.time() + self.limits.download_seconds:
            return False
        return hmac.compare_digest(token, self._signature(f"file:{job_id}:{output_id}:{expiry}"))
