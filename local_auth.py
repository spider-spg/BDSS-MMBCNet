import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
from pathlib import Path
from typing import Any


PASSWORD_ITERATIONS = 310_000
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def default_user_store_path() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "MMBCNet" / "users.json"
    return Path.home() / ".local" / "share" / "MMBCNet" / "users.json"


class LocalAuthStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._users = self._load_users()

    def _load_users(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as file:
                users = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Unable to read local account file: {self.path}") from error
        if not isinstance(users, dict):
            raise RuntimeError(f"Local account file has an invalid format: {self.path}")
        return users

    def register(
        self,
        title: str,
        full_name: str,
        designation: str,
        email: str,
        password: str,
    ) -> dict[str, str]:
        title = title.strip()
        full_name = full_name.strip()
        designation = designation.strip()
        email = email.strip().lower()
        if not title or not full_name or not designation:
            raise ValueError("Title, full name, and designation are required.")
        if not EMAIL_PATTERN.fullmatch(email):
            raise ValueError("Enter a valid email address.")
        if not password:
            raise ValueError("Password is required.")

        with self._lock:
            if email in self._users:
                raise ValueError("An account with this email already exists.")
            salt = secrets.token_bytes(16)
            password_hash = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
            )
            self._users[email] = {
                "title": title,
                "full_name": full_name,
                "designation": designation,
                "email": email,
                "salt": base64.b64encode(salt).decode("ascii"),
                "password_hash": base64.b64encode(password_hash).decode("ascii"),
            }
            self._save_users()
            return self._public_profile(self._users[email])

    def authenticate(self, email: str, password: str) -> dict[str, str] | None:
        normalized_email = email.strip().lower()
        with self._lock:
            user = self._users.get(normalized_email)
            if user is None:
                return None
            salt = base64.b64decode(user["salt"], validate=True)
            expected_hash = base64.b64decode(user["password_hash"], validate=True)
            actual_hash = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
            )
            if not hmac.compare_digest(actual_hash, expected_hash):
                return None
            return self._public_profile(user)

    def _save_users(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f"{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump(self._users, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            temporary_path.replace(self.path)
        except OSError as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise RuntimeError(f"Unable to save local account file: {self.path}") from error

    @staticmethod
    def _public_profile(user: dict[str, Any]) -> dict[str, str]:
        return {
            "title": user["title"],
            "full_name": user["full_name"],
            "designation": user["designation"],
            "email": user["email"],
        }
