"""Administrator token and process-local browser session management."""

import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path


class AuthManager:
    SESSION_COOKIE = "cybergraph_session"
    SESSION_TTL_SECONDS = 8 * 60 * 60
    LOGIN_WINDOW_SECONDS = 15 * 60
    LOGIN_MAX_ATTEMPTS = 5
    LOGIN_LOCK_SECONDS = 15 * 60

    def __init__(self):
        self._lock = threading.RLock()
        self._sessions = {}
        self._login_failures = defaultdict(deque)
        self._login_locked_until = {}
        self._admin_token = None

    @staticmethod
    def _token_file():
        configured = os.environ.get("CYBERGRAPH_ADMIN_TOKEN_FILE")
        if configured:
            return Path(configured)
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            local_app_data = str(Path.home() / "AppData" / "Local")
        return Path(local_app_data) / "CyberGraph" / "admin-token.txt"

    def _load_admin_token(self):
        configured = os.environ.get("CYBERGRAPH_ADMIN_TOKEN")
        if configured:
            if len(configured) < 32:
                raise RuntimeError("CYBERGRAPH_ADMIN_TOKEN must contain at least 32 characters.")
            return configured

        token_path = self._token_file()
        try:
            if token_path.exists():
                token = token_path.read_text(encoding="utf-8").strip()
                if len(token) >= 32:
                    return token
        except (PermissionError, OSError):
            pass

        try:
            token_path.parent.mkdir(parents=True, exist_ok=True)
            with token_path.open("x", encoding="utf-8") as token_file:
                token = secrets.token_urlsafe(48)
                token_file.write(token)
                token_file.flush()
                os.fsync(token_file.fileno())
                return token
        except (FileExistsError, PermissionError, OSError):
            try:
                if token_path.exists():
                    token = token_path.read_text(encoding="utf-8").strip()
                    if len(token) >= 32:
                        return token
            except Exception:
                pass
            return secrets.token_urlsafe(48)

    @staticmethod
    def _session_key(token):
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _get_admin_token(self):
        if self._admin_token is None:
            self._admin_token = self._load_admin_token()
        return self._admin_token

    def get_admin_token(self) -> str:
        """Return the persistent administrator token for this installation.

        The token is either loaded from CYBERGRAPH_ADMIN_TOKEN (environment) or
        from the local secret store; a fresh token is generated once and
        persisted if neither exists.
        """
        return self._get_admin_token()

    def login(self, token, remote_addr, now=None):
        now = time.time() if now is None else now
        client = str(remote_addr or "unknown")
        with self._lock:
            locked_until = self._login_locked_until.get(client, 0)
            if locked_until > now:
                return None, int(locked_until - now) + 1

            attempts = self._login_failures[client]
            while attempts and now - attempts[0] >= self.LOGIN_WINDOW_SECONDS:
                attempts.popleft()

            if not isinstance(token, str) or not hmac.compare_digest(
                token, self._get_admin_token()
            ):
                attempts.append(now)
                if len(attempts) >= self.LOGIN_MAX_ATTEMPTS:
                    self._login_locked_until[client] = now + self.LOGIN_LOCK_SECONDS
                    attempts.clear()
                    return None, self.LOGIN_LOCK_SECONDS
                return None, 0

            self._login_failures.pop(client, None)
            self._login_locked_until.pop(client, None)
            session_token = secrets.token_urlsafe(32)
            csrf_token = secrets.token_urlsafe(32)
            self._sessions[self._session_key(session_token)] = {
                "role": "admin",
                "csrf_token": csrf_token,
                "created_at": now,
                "expires_at": now + self.SESSION_TTL_SECONDS,
            }
            return {
                "session_token": session_token,
                "csrf_token": csrf_token,
                "expires_at": now + self.SESSION_TTL_SECONDS,
            }, 0

    def get_session(self, session_token, now=None):
        if not session_token:
            return None
        now = time.time() if now is None else now
        key = self._session_key(session_token)
        with self._lock:
            session = self._sessions.get(key)
            if not session:
                return None
            if session["expires_at"] <= now:
                self._sessions.pop(key, None)
                return None
            return dict(session)

    def logout(self, session_token):
        if not session_token:
            return False
        with self._lock:
            return self._sessions.pop(self._session_key(session_token), None) is not None
