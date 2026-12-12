"""Persistent, expiring viewer-device approvals in a separate SQLite database."""

import hashlib
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path


class AccessControlStore:
    APPROVAL_TTL_SECONDS = 90 * 24 * 60 * 60
    MAX_APPROVED_VIEWERS = 4
    MAX_VIEWER_DEVICES = MAX_APPROVED_VIEWERS

    def __init__(self, database_path):
        self.database_path = str(database_path)
        self._lock = threading.RLock()
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS approved_devices (
                    device_id TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL UNIQUE,
                    client_ip TEXT NOT NULL,
                    device_name TEXT NOT NULL,
                    approved_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_approved_devices_expiry "
                "ON approved_devices(expires_at)"
            )

    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _hash_device_token(device_token):
        return hashlib.sha256(device_token.encode("utf-8")).hexdigest()

    def approve(self, device_token, client_ip, device_name, now=None):
        now = time.time() if now is None else now
        token_hash = self._hash_device_token(device_token)
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM approved_devices WHERE expires_at <= ?", (now,)
            )
            existing = connection.execute(
                "SELECT device_id FROM approved_devices WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if existing:
                device_id = existing["device_id"]
                connection.execute(
                    """
                    UPDATE approved_devices
                    SET client_ip = ?, device_name = ?, approved_at = ?, expires_at = ?
                    WHERE device_id = ?
                    """,
                    (
                        str(client_ip),
                        str(device_name),
                        now,
                        now + self.APPROVAL_TTL_SECONDS,
                        device_id,
                    ),
                )
            else:
                count = connection.execute(
                    "SELECT COUNT(*) FROM approved_devices WHERE expires_at > ?",
                    (now,),
                ).fetchone()[0]
                if count >= self.MAX_VIEWER_DEVICES:
                    raise ValueError("The maximum of four approved viewer devices has been reached.")
                device_id = "dev-" + secrets.token_hex(8)
                connection.execute(
                    """
                    INSERT INTO approved_devices
                        (device_id, token_hash, client_ip, device_name, approved_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        device_id,
                        token_hash,
                        str(client_ip),
                        str(device_name),
                        now,
                        now + self.APPROVAL_TTL_SECONDS,
                    ),
                )
        return self.get_device(device_id, now=now)

    def get_by_token(self, device_token, now=None):
        if not device_token:
            return None
        now = time.time() if now is None else now
        token_hash = self._hash_device_token(device_token)
        with self._lock, self._connect() as connection:
            connection.execute(
                "DELETE FROM approved_devices WHERE expires_at <= ?", (now,)
            )
            row = connection.execute(
                """
                SELECT device_id, client_ip, device_name, approved_at, expires_at
                FROM approved_devices WHERE token_hash = ? AND expires_at > ?
                """,
                (token_hash, now),
            ).fetchone()
        return dict(row) if row else None

    def get_device(self, device_id, now=None):
        now = time.time() if now is None else now
        with self._lock, self._connect() as connection:
            connection.execute(
                "DELETE FROM approved_devices WHERE expires_at <= ?", (now,)
            )
            row = connection.execute(
                """
                SELECT device_id, client_ip, device_name, approved_at, expires_at
                FROM approved_devices WHERE device_id = ? AND expires_at > ?
                """,
                (device_id, now),
            ).fetchone()
        return dict(row) if row else None

    def list_devices(self, now=None):
        now = time.time() if now is None else now
        with self._lock, self._connect() as connection:
            connection.execute(
                "DELETE FROM approved_devices WHERE expires_at <= ?", (now,)
            )
            rows = connection.execute(
                """
                SELECT device_id, client_ip, device_name, approved_at, expires_at
                FROM approved_devices WHERE expires_at > ? ORDER BY approved_at
                """,
                (now,),
            ).fetchall()
        return [dict(row) for row in rows]

    def revoke(self, device_id):
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM approved_devices WHERE device_id = ?", (device_id,)
            )
            return cursor.rowcount > 0
