"""Who may use the crawler: people signed in through the staff realm in a browser, and callers with an access token
from that realm, as long as they have the realm role (AI-CRAWLER)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from starlette.requests import Request
from starlette.responses import Response

from src.auth.keycloak import InvalidGrant, InvalidToken, Keycloak, KeycloakUnavailable, realm_roles
from src.auth.session import LOGIN_MAX_AGE, CookieSealer, LoginAttempt, Session
from src.config import Settings

logger = logging.getLogger(__name__)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
# Ask Keycloak again this long before the access token it issued expires.
CHECK_LEEWAY_SECONDS = 30
# How long a sign-in lasts when Keycloak doesn't say.
DEFAULT_SESSION_SECONDS = 12 * 60 * 60
# How long the outcome of asking Keycloak again is shared with requests that still carry the cookie it replaced:
# the page sends several requests at once, and the browser stores the new cookie only when the first answer arrives.
SHARED_REFRESH_SECONDS = 60
# Browsers drop cookies over 4096 bytes (name and attributes included) without a word.
MAX_COOKIE_VALUE = 3800

_REFRESH_UNAVAILABLE = "unavailable"


class AuthConfigError(ValueError):
    """The sign-in settings are missing or don't fit together."""


@dataclass(frozen=True, slots=True)
class Principal:
    """Who is calling."""

    subject: str
    """Keycloak user id (`sub`). For an agent with its own client, the id of the client's service account user."""
    username: str | None
    name: str | None
    client_id: str | None
    """The Keycloak client the access token was issued to (`azp`); None for a browser session."""
    roles: frozenset[str]
    """Realm roles."""
    method: Literal["session", "bearer", "local"]
    """`session`: a person in a browser. `bearer`: an access token. `local`: sign-in is off (local development)."""

    @property
    def display_name(self) -> str:
        return self.name or self.username or self.subject


LOCAL_PRINCIPAL = Principal(
    subject="local",
    username="local",
    name="Local development",
    client_id=None,
    roles=frozenset(),
    method="local",
)


def safe_return_to(value: str | None) -> str:
    """A path on this app to return to after signing in. Anything else, such as another site, becomes `/`."""
    if (
        not value
        or not value.startswith("/")
        or value.startswith("//")
        or "\\" in value
        or any(ord(character) < 0x20 or ord(character) == 0x7F for character in value)
        or value.startswith("/auth/")
    ):
        return "/"
    return value


class Auth:
    """The sign-in configuration and the decisions made with it. Build it with `from_settings`."""

    def __init__(
        self,
        *,
        disabled: bool,
        app_url: str,
        keycloak: Keycloak | None,
        sealer: CookieSealer | None,
        required_role: str,
        audience: str,
        clock: Callable[[], float] = time.time,
    ):
        self.disabled = disabled
        self.app_url = app_url
        self.keycloak = keycloak
        self.required_role = required_role
        self.audience = audience
        self._sealer = sealer
        self._clock = clock
        self.secure_cookies = app_url.startswith("https://")
        # __Host- cookies are sent only to this host, only over HTTPS, and can't be set by a sibling subdomain.
        prefix = "__Host-" if self.secure_cookies else ""
        self.session_cookie = f"{prefix}ai_crawler_session"
        self.login_cookie = f"{prefix}ai_crawler_sign_in"
        self._pending: dict[str, asyncio.Task[Session | None | str]] = {}
        self._recent: dict[str, tuple[float, Session | None | str]] = {}

    @classmethod
    def from_settings(cls, settings: Settings, http: httpx.AsyncClient, *, clock: Callable[[], float] = time.time) -> Auth:
        """Checks the settings and fails with every problem at once, so a misconfigured app doesn't start."""
        if settings.auth_disabled:
            logger.warning(
                "AUTH_DISABLED is set: sign-in is off, and the app answers requests from this computer only. "
                "Never set it on a server."
            )
            return cls(
                disabled=True,
                app_url=_normalized_url(settings.app_url),
                keycloak=None,
                sealer=None,
                required_role=settings.keycloak_required_role,
                audience=settings.keycloak_audience,
                clock=clock,
            )

        problems: list[str] = []
        app_url = _normalized_url(settings.app_url)
        issuer = _normalized_url(settings.keycloak_issuer)
        problems += _url_problems("APP_URL", app_url, origin_only=True)
        problems += _url_problems("KEYCLOAK_ISSUER", issuer, origin_only=False)
        if not settings.keycloak_client_id.strip():
            problems.append("KEYCLOAK_CLIENT_ID is required: this app's client in the realm")
        client_secret = settings.keycloak_client_secret.get_secret_value()
        if not client_secret:
            problems.append("KEYCLOAK_CLIENT_SECRET is required: the client's secret, from its Credentials tab")
        if not settings.keycloak_required_role.strip():
            problems.append("KEYCLOAK_REQUIRED_ROLE is required: the realm role every caller needs")
        if not settings.keycloak_audience.strip():
            problems.append("KEYCLOAK_AUDIENCE is required: the audience access tokens must list")
        session_secret = settings.session_secret.get_secret_value()
        if len(session_secret) < 32:
            problems.append("SESSION_SECRET must be at least 32 characters")
        if problems:
            raise AuthConfigError(
                "Sign-in isn't configured: "
                + "; ".join(problems)
                + ". To run without sign-in on your own computer only, set AUTH_DISABLED=true."
            )

        keycloak = Keycloak(
            issuer=issuer,
            client_id=settings.keycloak_client_id.strip(),
            client_secret=client_secret,
            http=http,
        )
        auth = cls(
            disabled=False,
            app_url=app_url,
            keycloak=keycloak,
            sealer=CookieSealer(session_secret),
            required_role=settings.keycloak_required_role.strip(),
            audience=settings.keycloak_audience.strip(),
            clock=clock,
        )
        logger.info(
            "Sign-in through %s with client %s at %s; callers need the realm role %s",
            issuer,
            keycloak.client_id,
            app_url,
            auth.required_role,
        )
        return auth

    @property
    def callback_url(self) -> str:
        return f"{self.app_url}/auth/callback"

    # --- Browser sign-in ---

    async def begin_login(self, return_to: str) -> tuple[str, LoginAttempt]:
        """The Keycloak URL to send the browser to, and what to remember until it comes back."""
        keycloak = self._require_keycloak()
        metadata = await keycloak.metadata()
        attempt = LoginAttempt(
            state=secrets.token_urlsafe(32),
            nonce=secrets.token_urlsafe(32),
            code_verifier=secrets.token_urlsafe(64),
            return_to=safe_return_to(return_to),
        )
        url = keycloak.authorization_url(
            metadata,
            redirect_uri=self.callback_url,
            state=attempt.state,
            nonce=attempt.nonce,
            code_verifier=attempt.code_verifier,
        )
        return url, attempt

    async def finish_login(self, attempt: LoginAttempt, code: str) -> Session:
        """Exchanges the code Keycloak sent back. Raises InvalidGrant, InvalidToken or KeycloakUnavailable."""
        keycloak = self._require_keycloak()
        tokens = await keycloak.exchange_code(code, redirect_uri=self.callback_url, code_verifier=attempt.code_verifier)
        if not tokens.id_token:
            raise InvalidToken("Keycloak sent no ID token; the client must allow the 'openid' scope")
        id_claims = await keycloak.verify(tokens.id_token, typ="ID", audience=keycloak.client_id, nonce=attempt.nonce)
        access_claims = await keycloak.verify(tokens.access_token, typ="Bearer", authorized_party=keycloak.client_id)
        if access_claims["sub"] != id_claims["sub"]:
            raise InvalidToken("the ID token and the access token are for different users")
        return self._session_from(access_claims, id_claims, tokens.expires_in, tokens.refresh_token, tokens.refresh_expires_in)

    def read_session(self, request: Request) -> Session | None:
        value = request.cookies.get(self.session_cookie)
        if not value or self._sealer is None:
            return None
        return self._sealer.open_session(value, now=self._clock())

    def read_login_attempt(self, request: Request) -> LoginAttempt | None:
        value = request.cookies.get(self.login_cookie)
        if not value or self._sealer is None:
            return None
        return self._sealer.open_login(value)

    def check_due(self, session: Session) -> bool:
        return self._clock() >= session.check_at - CHECK_LEEWAY_SECONDS

    async def refresh_session(self, session: Session) -> Session | None:
        """Asks Keycloak again whether the sign-in still stands, and with which roles.

        Returns the renewed session, or None when it ended (signed out, expired, user disabled). Raises
        KeycloakUnavailable when Keycloak can't be asked; the caller may keep the session until it expires. Requests
        that carry the same session at the same moment share one answer.
        """
        key = hashlib.sha256((session.refresh_token or session.subject).encode("utf-8")).hexdigest()
        now = self._clock()
        for old_key, (finished_at, _) in list(self._recent.items()):
            if now - finished_at > SHARED_REFRESH_SECONDS:
                del self._recent[old_key]

        if key in self._recent:
            outcome = self._recent[key][1]
        else:
            task = self._pending.get(key)
            if task is None:
                task = asyncio.create_task(self._refresh_outcome(session))
                self._pending[key] = task
                task.add_done_callback(lambda finished, key=key: self._settle(key, finished))
            outcome = await asyncio.shield(task)

        if isinstance(outcome, str):
            raise KeycloakUnavailable("Couldn't ask Keycloak whether the sign-in still stands")
        return outcome

    async def end_session(self, session: Session) -> None:
        """Ends the user's Keycloak session too, so the next sign-in asks for their password again."""
        if self.keycloak is not None and session.refresh_token:
            await self.keycloak.logout(session.refresh_token)

    # --- Access tokens ---

    async def principal_from_token(self, token: str) -> Principal:
        """The caller behind an `Authorization: Bearer` access token. Raises InvalidToken or KeycloakUnavailable."""
        keycloak = self._require_keycloak()
        claims = await keycloak.verify(token, typ="Bearer", audience=self.audience)
        return Principal(
            subject=str(claims["sub"]),
            username=_claim_text(claims, "preferred_username"),
            name=_display_name(claims),
            client_id=_claim_text(claims, "azp"),
            roles=realm_roles(claims),
            method="bearer",
        )

    # --- Requests ---

    def session_principal(self, session: Session) -> Principal:
        return Principal(
            subject=session.subject,
            username=session.username,
            name=session.name,
            client_id=None,
            roles=frozenset(session.roles),
            method="session",
        )

    def is_same_origin(self, request: Request) -> bool:
        """Whether a browser request comes from this app's own pages; refuses cross-site requests that would ride on
        the session cookie."""
        expected = self.app_url or str(request.base_url).rstrip("/")
        origin = request.headers.get("origin")
        if origin is not None:
            return origin.rstrip("/") == expected
        # Browsers send Origin with every request that changes something; Sec-Fetch-Site is the fallback.
        return request.headers.get("sec-fetch-site") == "same-origin"

    def set_session_cookie(self, response: Response, session: Session) -> None:
        sealer = self._require_sealer()
        value = sealer.seal_session(session)
        if len(value) > MAX_COOKIE_VALUE:
            logger.error(
                "The session for %s is %d bytes, too large for a cookie; they'll have to sign in again",
                session.display_name,
                len(value),
            )
            self.clear_session_cookie(response)
            return
        max_age = max(1, int(session.expires_at - self._clock()))
        self._set_cookie(response, self.session_cookie, value, max_age)

    def clear_session_cookie(self, response: Response) -> None:
        self._set_cookie(response, self.session_cookie, "", 0)

    def set_login_cookie(self, response: Response, attempt: LoginAttempt) -> None:
        self._set_cookie(response, self.login_cookie, self._require_sealer().seal_login(attempt), LOGIN_MAX_AGE)

    def clear_login_cookie(self, response: Response) -> None:
        self._set_cookie(response, self.login_cookie, "", 0)

    # --- Internals ---

    def _set_cookie(self, response: Response, name: str, value: str, max_age: int) -> None:
        response.set_cookie(
            name,
            value,
            max_age=max_age,
            path="/",
            secure=self.secure_cookies,
            httponly=True,
            # Lax, not Strict: the cookies must survive the top-level redirect back from Keycloak.
            samesite="lax",
        )

    async def _refresh_outcome(self, session: Session) -> Session | None | str:
        try:
            return await self._refresh(session)
        except KeycloakUnavailable as exc:
            logger.warning("Couldn't ask Keycloak about %s's sign-in: %s", session.display_name, exc)
            return _REFRESH_UNAVAILABLE

    async def _refresh(self, session: Session) -> Session | None:
        keycloak = self._require_keycloak()
        if not session.refresh_token:
            return None
        try:
            tokens = await keycloak.refresh(session.refresh_token)
        except InvalidGrant as exc:
            logger.info("Keycloak ended %s's sign-in: %s", session.display_name, exc)
            return None
        try:
            claims = await keycloak.verify(tokens.access_token, typ="Bearer", authorized_party=keycloak.client_id)
        except InvalidToken as exc:
            logger.error("Refused Keycloak's renewed access token for %s: %s", session.display_name, exc)
            return None
        if claims["sub"] != session.subject:
            logger.error("Keycloak renewed %s's sign-in for another user; ending it", session.display_name)
            return None
        return self._session_from(
            claims,
            None,
            tokens.expires_in,
            tokens.refresh_token or session.refresh_token,
            tokens.refresh_expires_in,
            previous=session,
        )

    def _settle(self, key: str, task: asyncio.Task[Session | None | str]) -> None:
        self._pending.pop(key, None)
        if not task.cancelled() and task.exception() is None:
            self._recent[key] = (self._clock(), task.result())

    def _session_from(
        self,
        access_claims: Mapping[str, Any],
        id_claims: Mapping[str, Any] | None,
        expires_in: int,
        refresh_token: str | None,
        refresh_expires_in: int | None,
        *,
        previous: Session | None = None,
    ) -> Session:
        now = int(self._clock())
        claims = {**access_claims, **(id_claims or {})}
        check_at = now + expires_in
        if refresh_token:
            expires_at = now + (refresh_expires_in or DEFAULT_SESSION_SECONDS)
        else:
            # Without a refresh token the sign-in can't be renewed: it ends with the access token.
            expires_at = check_at
        return Session(
            subject=str(access_claims["sub"]),
            username=_claim_text(claims, "preferred_username") or (previous.username if previous else None),
            name=_display_name(claims) or (previous.name if previous else None),
            roles=tuple(sorted(realm_roles(access_claims))),
            refresh_token=refresh_token,
            check_at=check_at,
            expires_at=expires_at,
        )

    def _require_keycloak(self) -> Keycloak:
        if self.keycloak is None:
            raise KeycloakUnavailable("Sign-in is turned off (AUTH_DISABLED)")
        return self.keycloak

    def _require_sealer(self) -> CookieSealer:
        if self._sealer is None:
            raise KeycloakUnavailable("Sign-in is turned off (AUTH_DISABLED)")
        return self._sealer


def _claim_text(claims: Mapping[str, Any], name: str) -> str | None:
    value = claims.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _display_name(claims: Mapping[str, Any]) -> str | None:
    full = _claim_text(claims, "name")
    if full:
        return full
    parts = [part for part in (_claim_text(claims, "given_name"), _claim_text(claims, "family_name")) if part]
    return " ".join(parts) or None


def _normalized_url(value: str) -> str:
    return value.strip().rstrip("/")


def _url_problems(name: str, value: str, *, origin_only: bool) -> list[str]:
    if not value:
        return [f"{name} is required"]
    parts = urlsplit(value)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        return [f"{name} must be an http(s) URL, not {value!r}"]
    problems = []
    if parts.scheme == "http" and parts.hostname not in LOOPBACK_HOSTS:
        problems.append(f"{name} must use https (plain http is only for localhost)")
    if origin_only and (parts.path or parts.query or parts.fragment):
        problems.append(f"{name} must be an origin such as https://ai-crawler.example.com, without a path")
    if not origin_only and (parts.query or parts.fragment):
        problems.append(f"{name} must not have a query or fragment")
    return problems
