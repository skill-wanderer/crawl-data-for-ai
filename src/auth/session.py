"""The cookies that keep a browser signed in. They are encrypted and authenticated (Fernet), so only this app can read
or change them, and they never reach the page's JavaScript (HttpOnly)."""

from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# How long a sign-in may take, from leaving for Keycloak to coming back.
LOGIN_MAX_AGE = 10 * 60


@dataclass(frozen=True, slots=True)
class Session:
    """A browser's sign-in.

    Only the refresh token is kept, not the access or ID token: the app never calls another API on the user's behalf.
    It needs to know who they are, and every few minutes it asks Keycloak again (`check_at`), which also brings role
    changes, disabled accounts and sign-outs elsewhere into effect.
    """

    subject: str
    username: str | None
    name: str | None
    roles: tuple[str, ...]
    refresh_token: str | None
    # Epoch seconds: ask Keycloak again from then on (when the access token it issued expires).
    check_at: int
    # Epoch seconds: the sign-in ends then, unless asking Keycloak again extends it.
    expires_at: int

    @property
    def display_name(self) -> str:
        return self.name or self.username or self.subject


@dataclass(frozen=True, slots=True)
class LoginAttempt:
    """What a sign-in needs to remember between leaving for Keycloak and coming back."""

    state: str
    nonce: str
    code_verifier: str
    return_to: str


class CookieSealer:
    """Encrypts the session and sign-in cookies with keys derived from SESSION_SECRET, one key for each kind of cookie,
    so that one can't be passed off as the other."""

    def __init__(self, secret: str):
        self._session = Fernet(_derive_key(secret, b"session cookie"))
        self._login = Fernet(_derive_key(secret, b"sign-in cookie"))

    def seal_session(self, session: Session) -> str:
        return _seal(self._session, asdict(session))

    def open_session(self, value: str, *, now: float) -> Session | None:
        """The session in a cookie, or None for one that was changed, sealed with another secret, is malformed, or has
        ended."""
        data = _open(self._session, value, ttl=None)
        if data is None:
            return None
        try:
            session = Session(
                subject=_text(data["subject"]),
                username=_optional_text(data["username"]),
                name=_optional_text(data["name"]),
                roles=tuple(_text(role) for role in data["roles"]),
                refresh_token=_optional_text(data["refresh_token"]),
                check_at=int(data["check_at"]),
                expires_at=int(data["expires_at"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        return session if session.expires_at > now else None

    def seal_login(self, attempt: LoginAttempt) -> str:
        return _seal(self._login, asdict(attempt))

    def open_login(self, value: str) -> LoginAttempt | None:
        """The sign-in in a cookie, or None for one that is changed, foreign, malformed or older than LOGIN_MAX_AGE."""
        data = _open(self._login, value, ttl=LOGIN_MAX_AGE)
        if data is None:
            return None
        try:
            return LoginAttempt(
                state=_text(data["state"]),
                nonce=_text(data["nonce"]),
                code_verifier=_text(data["code_verifier"]),
                return_to=_text(data["return_to"]),
            )
        except (KeyError, TypeError, ValueError):
            return None


def _derive_key(secret: str, purpose: bytes) -> bytes:
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"crawl-data-for-ai", info=purpose).derive(
        secret.encode("utf-8")
    )
    return base64.urlsafe_b64encode(key)


def _seal(fernet: Fernet, data: dict[str, Any]) -> str:
    token = fernet.encrypt(json.dumps(data, separators=(",", ":")).encode("utf-8")).decode("ascii")
    # Without the base64 padding the value needs no quoting in a cookie.
    return token.rstrip("=")


def _open(fernet: Fernet, value: str, *, ttl: int | None) -> dict[str, Any] | None:
    try:
        padded = value + "=" * (-len(value) % 4)
        data = json.loads(fernet.decrypt(padded.encode("ascii"), ttl=ttl))
    except (InvalidToken, ValueError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def _text(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("expected text")
    return value


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None
