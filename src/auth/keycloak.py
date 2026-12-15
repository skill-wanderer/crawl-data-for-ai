"""Keycloak as an OpenID Connect provider: its configuration, its token endpoint, ending a session, and checking the
tokens it signs.

Nothing here knows about FastAPI. `src.auth.service` decides what the answers mean for a request.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt

logger = logging.getLogger(__name__)


class KeycloakUnavailable(Exception):
    """Keycloak couldn't be reached, or answered with something this app can't use."""


class InvalidGrant(Exception):
    """Keycloak refused a code or refresh token: it expired, was used already, or its session ended."""


class InvalidToken(Exception):
    """A token this app doesn't accept: bad signature, wrong issuer or audience, expired, or the wrong kind."""


def realm_roles(claims: Mapping[str, Any]) -> frozenset[str]:
    """The realm roles in a Keycloak access token (`realm_access.roles`). Client roles are left out on purpose."""
    access = claims.get("realm_access")
    roles = access.get("roles") if isinstance(access, Mapping) else None
    if not isinstance(roles, list):
        return frozenset()
    return frozenset(role for role in roles if isinstance(role, str) and role)


def pkce_challenge(code_verifier: str) -> str:
    """The S256 code challenge for a PKCE code verifier (RFC 7636)."""
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


@dataclass(frozen=True, slots=True)
class TokenResponse:
    access_token: str
    expires_in: int
    refresh_token: str | None
    # Seconds the refresh token (Keycloak's session) lasts; 0 or None when Keycloak doesn't say.
    refresh_expires_in: int | None
    id_token: str | None


class Keycloak:
    """One realm and this app's confidential client in it."""

    # Asymmetric algorithms only: never HS* (the "key" would be public) or "none".
    ALGORITHMS = frozenset({"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"})

    def __init__(
        self,
        *,
        issuer: str,
        client_id: str,
        client_secret: str,
        http: httpx.AsyncClient,
        leeway_seconds: int = 30,
        min_key_refresh_seconds: float = 10.0,
        max_key_age_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.issuer = issuer.rstrip("/")
        self.client_id = client_id
        self._client_secret = client_secret
        self._http = http
        self._leeway = leeway_seconds
        self._min_key_refresh = min_key_refresh_seconds
        self._max_key_age = max_key_age_seconds
        self._clock = clock
        self._metadata: dict[str, Any] | None = None
        self._metadata_lock = asyncio.Lock()
        self._keys: dict[str, jwt.PyJWK] = {}
        self._keys_fetched_at: float | None = None
        self._keys_lock = asyncio.Lock()

    # --- Discovery ---

    async def metadata(self) -> dict[str, Any]:
        """The realm's OpenID configuration, loaded once. A failure isn't kept: the next call tries again."""
        if self._metadata is not None:
            return self._metadata
        async with self._metadata_lock:
            if self._metadata is None:
                url = f"{self.issuer}/.well-known/openid-configuration"
                document = await self._get_json(url, "Keycloak's OpenID configuration")
                if document.get("issuer") != self.issuer:
                    raise KeycloakUnavailable(
                        f"{url} names the issuer {document.get('issuer')!r}, not {self.issuer!r}: "
                        "set KEYCLOAK_ISSUER to the realm URL exactly as in the tokens' 'iss' claim"
                    )
                missing = [
                    name
                    for name in ("authorization_endpoint", "token_endpoint", "jwks_uri")
                    if not isinstance(document.get(name), str)
                ]
                if missing:
                    raise KeycloakUnavailable(f"{url} has no {', '.join(missing)}")
                self._metadata = document
        return self._metadata

    # --- Signing in ---

    def authorization_url(
        self,
        metadata: Mapping[str, Any],
        *,
        redirect_uri: str,
        state: str,
        nonce: str,
        code_verifier: str,
        scope: str = "openid profile email",
    ) -> str:
        """Where to send a browser to sign in: the authorization code flow with PKCE (S256)."""
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "scope": scope,
            "state": state,
            "nonce": nonce,
            "code_challenge": pkce_challenge(code_verifier),
            "code_challenge_method": "S256",
        }
        endpoint = str(metadata["authorization_endpoint"])
        return f"{endpoint}{'&' if '?' in endpoint else '?'}{urlencode(params)}"

    async def exchange_code(self, code: str, *, redirect_uri: str, code_verifier: str) -> TokenResponse:
        return await self._token_request(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            }
        )

    async def refresh(self, refresh_token: str) -> TokenResponse:
        return await self._token_request({"grant_type": "refresh_token", "refresh_token": refresh_token})

    async def logout(self, refresh_token: str) -> None:
        """Ends the Keycloak session the refresh token belongs to, and with it every app signed in through it.

        This is Keycloak's logout endpoint called by the app itself, with the refresh token and the client's
        credentials, so the browser isn't sent to Keycloak to confirm.
        """
        metadata = await self.metadata()
        endpoint = metadata.get("end_session_endpoint")
        if not isinstance(endpoint, str):
            return
        try:
            response = await self._http.post(endpoint, data={**self._client_auth(), "refresh_token": refresh_token})
        except httpx.HTTPError as exc:
            raise KeycloakUnavailable(f"Couldn't reach Keycloak's logout endpoint: {exc}") from exc
        if response.status_code >= 400 and _error_code(response) != "invalid_grant":
            # invalid_grant means the session had ended already, which is what was asked for.
            raise KeycloakUnavailable(f"Keycloak's logout endpoint answered {response.status_code} {_error_code(response)}")

    # --- Tokens ---

    async def verify(
        self,
        token: str,
        *,
        typ: str,
        audience: str | None = None,
        nonce: str | None = None,
        authorized_party: str | None = None,
    ) -> dict[str, Any]:
        """Checks a token signed by the realm and returns its claims.

        Always: the signature, with the realm's published keys; the issuer; expiry; `sub`; and Keycloak's `typ`
        (`Bearer` for access tokens, `ID` for ID tokens, so one can't pass for the other). Optionally: that `aud`
        lists `audience`, the sign-in's `nonce`, and the client the token was issued to (`azp`).
        """
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise InvalidToken("it isn't a JWT") from exc
        algorithm, kid = header.get("alg"), header.get("kid")
        if algorithm not in self.ALGORITHMS:
            raise InvalidToken(f"it is signed with {algorithm!r}, which isn't accepted")
        if not isinstance(kid, str):
            raise InvalidToken("its header names no signing key")

        key = await self._signing_key(kid)
        if key.algorithm_name != algorithm:
            raise InvalidToken(f"key {kid!r} is for {key.algorithm_name}, not {algorithm}")

        required = ["exp", "iat", "iss", "sub"]
        if audience is not None:
            required.append("aud")
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                key=key.key,
                algorithms=[algorithm],
                issuer=self.issuer,
                audience=audience,
                leeway=self._leeway,
                options={"require": required, "verify_aud": audience is not None},
            )
        except jwt.PyJWTError as exc:
            raise InvalidToken(str(exc)) from exc

        if claims.get("typ", typ) != typ:
            raise InvalidToken(f"it is a {claims.get('typ')!r} token, not {typ!r}")
        if nonce is not None and not hmac.compare_digest(str(claims.get("nonce", "")).encode(), nonce.encode()):
            raise InvalidToken("its nonce doesn't match the sign-in")
        if authorized_party is not None and claims.get("azp") != authorized_party:
            raise InvalidToken(f"it was issued to {claims.get('azp')!r}, not {authorized_party!r}")
        return claims

    # --- Internals ---

    def _client_auth(self) -> dict[str, str]:
        return {"client_id": self.client_id, "client_secret": self._client_secret}

    async def _token_request(self, form: dict[str, str]) -> TokenResponse:
        metadata = await self.metadata()
        try:
            response = await self._http.post(
                metadata["token_endpoint"],
                data={**form, **self._client_auth()},
                headers={"Accept": "application/json"},
            )
        except httpx.HTTPError as exc:
            raise KeycloakUnavailable(f"Couldn't reach Keycloak's token endpoint: {exc}") from exc

        if response.status_code >= 400:
            error = _error_code(response)
            if response.status_code == 400 and error == "invalid_grant":
                raise InvalidGrant(_error_description(response) or error)
            # invalid_client or unauthorized_client mean KEYCLOAK_CLIENT_ID/SECRET don't match the realm's client.
            raise KeycloakUnavailable(f"Keycloak's token endpoint answered {response.status_code} {error}".rstrip())

        try:
            body = response.json()
        except ValueError as exc:
            raise KeycloakUnavailable("Keycloak's token endpoint didn't answer with JSON") from exc
        if not isinstance(body, dict) or not isinstance(body.get("access_token"), str):
            raise KeycloakUnavailable("Keycloak's token endpoint answered without an access token")
        return TokenResponse(
            access_token=body["access_token"],
            expires_in=_seconds(body.get("expires_in")) or 60,
            refresh_token=body["refresh_token"] if isinstance(body.get("refresh_token"), str) else None,
            refresh_expires_in=_seconds(body.get("refresh_expires_in")),
            id_token=body["id_token"] if isinstance(body.get("id_token"), str) else None,
        )

    async def _signing_key(self, kid: str) -> jwt.PyJWK:
        key = self._keys.get(kid)
        if key is not None and not self._keys_too_old():
            return key
        async with self._keys_lock:
            now = self._clock()
            # Load the keys when they're old, or for an unknown key id (Keycloak rotated its keys), but not more often
            # than every few seconds, so tokens with made-up key ids can't make the app hammer Keycloak.
            due = (
                self._keys_fetched_at is None
                or self._keys_too_old()
                or (kid not in self._keys and now - self._keys_fetched_at >= self._min_key_refresh)
            )
            if due:
                await self._load_keys()
        key = self._keys.get(kid)
        if key is None:
            if not self._keys:
                raise KeycloakUnavailable("Couldn't load Keycloak's signing keys")
            raise InvalidToken(f"it is signed with key {kid!r}, which Keycloak doesn't publish")
        return key

    def _keys_too_old(self) -> bool:
        return self._keys_fetched_at is None or self._clock() - self._keys_fetched_at >= self._max_key_age

    async def _load_keys(self) -> None:
        self._keys_fetched_at = self._clock()
        try:
            metadata = await self.metadata()
            document = await self._get_json(str(metadata["jwks_uri"]), "Keycloak's signing keys")
        except KeycloakUnavailable as exc:
            # Keep the keys already loaded, so an outage doesn't sign everyone out.
            logger.warning("%s", exc)
            return

        keys: dict[str, jwt.PyJWK] = {}
        entries = document.get("keys")
        for entry in entries if isinstance(entries, list) else []:
            # Keycloak also publishes an encryption key ("use": "enc"), which must never check a signature.
            if not isinstance(entry, dict) or entry.get("use", "sig") != "sig" or not isinstance(entry.get("kid"), str):
                continue
            try:
                key = jwt.PyJWK(entry)
            except (jwt.PyJWTError, ValueError, KeyError, TypeError):
                continue
            if key.algorithm_name in self.ALGORITHMS:
                keys[entry["kid"]] = key
        if keys:
            self._keys = keys
        else:
            logger.warning("Keycloak's key set has no signing keys this app can use")

    async def _get_json(self, url: str, what: str) -> dict[str, Any]:
        try:
            response = await self._http.get(url, headers={"Accept": "application/json"})
            response.raise_for_status()
            document = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise KeycloakUnavailable(f"Couldn't load {what} from {url}: {exc}") from exc
        if not isinstance(document, dict):
            raise KeycloakUnavailable(f"{what} at {url} isn't a JSON object")
        return document


def _error_code(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    return str(body.get("error", "")) if isinstance(body, dict) else ""


def _error_description(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    return str(body.get("error_description", "")) if isinstance(body, dict) else ""


def _seconds(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value) if value > 0 else None
