"""Sign-in through Keycloak: the browser flow, sessions, access tokens, and what each caller may do.

A fake Keycloak (discovery, keys, token and logout endpoints) answers through httpx.MockTransport, so these tests need
neither the network nor Docker.
"""

from __future__ import annotations

import asyncio
import secrets
import time
import unittest
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src import app as app_module
from src.auth import Auth, AuthConfigError, CookieSealer, InvalidToken, Keycloak, LoginAttempt, Session, safe_return_to
from src.auth.keycloak import pkce_challenge
from src.config import Settings

ISSUER = "https://sso.example.com/realms/staff"
APP_URL = "https://crawler.example.com"
CLIENT_ID = "ai-crawler"
CLIENT_SECRET = "test-client-secret"
ROLE = "AI-CRAWLER"
AUDIENCE = "skill-wanderer-mcp"
SESSION_COOKIE = "__Host-ai_crawler_session"
LOGIN_COOKIE = "__Host-ai_crawler_sign_in"


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "app_url": APP_URL,
        "keycloak_issuer": ISSUER,
        "keycloak_client_id": CLIENT_ID,
        "keycloak_client_secret": SecretStr(CLIENT_SECRET),
        "keycloak_required_role": ROLE,
        "keycloak_audience": AUDIENCE,
        "session_secret": SecretStr("a-test-session-secret-that-is-long-enough"),
        "gemini_api_key": "test",
        "qdrant_host": "qdrant.test",
        "qdrant_port": 6333,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


class FakeKeycloak:
    """Just enough of Keycloak: one realm, one confidential client, and users with realm roles."""

    def __init__(self) -> None:
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.kid = "key-1"
        self.users: dict[str, dict[str, Any]] = {
            "alice": {"sub": "user-alice", "preferred_username": "alice", "name": "Alice Admin", "roles": [ROLE]},
            "bob": {"sub": "user-bob", "preferred_username": "bob", "name": "Bob Staff", "roles": ["CLIENT"]},
        }
        self.codes: dict[str, dict[str, Any]] = {}
        self.refresh_tokens: dict[str, str] = {}
        self.token_requests: list[dict[str, str]] = []
        self.logout_requests: list[dict[str, str]] = []
        self.down = False
        self.qdrant_ready = True
        self.id_token_nonce_override: str | None = None

    # --- Tokens ---

    def jwk(self) -> dict[str, Any]:
        public = jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
        return {**public, "kid": self.kid, "use": "sig", "alg": "RS256"}

    def sign(self, claims: dict[str, Any], *, key: Any = None, kid: str | None = None, algorithm: str = "RS256") -> str:
        return jwt.encode(claims, key or self.key, algorithm=algorithm, headers={"kid": kid or self.kid})

    def claims(self, username: str, **extra: Any) -> dict[str, Any]:
        user = self.users[username]
        now = int(time.time())
        claims = {
            "iss": ISSUER,
            "sub": user["sub"],
            "iat": now,
            "exp": now + 300,
            "preferred_username": user["preferred_username"],
            "name": user["name"],
            "realm_access": {"roles": list(user["roles"])},
        }
        claims.update(extra)
        return claims

    def access_token(self, username: str, **extra: Any) -> str:
        """An access token as an agent or the admin front end would send it: aud lists the shared audience."""
        defaults = {"typ": "Bearer", "azp": "skill-wanderer-mcp", "aud": [AUDIENCE, "account"]}
        return self.sign(self.claims(username, **{**defaults, **extra}))

    def _token_response(self, username: str, nonce: str | None) -> httpx.Response:
        refresh_token = secrets.token_urlsafe(24)
        self.refresh_tokens[refresh_token] = username
        access = self.sign(self.claims(username, typ="Bearer", azp=CLIENT_ID, aud=["account"]))
        id_claims = self.claims(username, typ="ID", azp=CLIENT_ID, aud=CLIENT_ID)
        if nonce is not None:
            id_claims["nonce"] = self.id_token_nonce_override or nonce
        body = {
            "access_token": access,
            "expires_in": 300,
            "refresh_token": refresh_token,
            "refresh_expires_in": 1800,
            "token_type": "Bearer",
            "id_token": self.sign(id_claims),
        }
        return httpx.Response(200, json=body)

    # --- The browser at Keycloak's sign-in page ---

    def sign_in(self, authorization_url: str, username: str) -> dict[str, str]:
        """Plays the user signing in at Keycloak: returns the query Keycloak sends the browser back with."""
        query = {name: values[0] for name, values in parse_qs(urlsplit(authorization_url).query).items()}
        code = secrets.token_urlsafe(16)
        self.codes[code] = {
            "username": username,
            "redirect_uri": query["redirect_uri"],
            "challenge": query["code_challenge"],
            "nonce": query["nonce"],
        }
        return {"code": code, "state": query["state"]}

    # --- HTTP ---

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.url.host == "qdrant.test" and request.url.path == "/readyz":
            return httpx.Response(200 if self.qdrant_ready else 503)
        if self.down:
            raise httpx.ConnectError("Keycloak is down", request=request)
        if url == f"{ISSUER}/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "issuer": ISSUER,
                    "authorization_endpoint": f"{ISSUER}/protocol/openid-connect/auth",
                    "token_endpoint": f"{ISSUER}/protocol/openid-connect/token",
                    "end_session_endpoint": f"{ISSUER}/protocol/openid-connect/logout",
                    "jwks_uri": f"{ISSUER}/protocol/openid-connect/certs",
                },
            )
        if url == f"{ISSUER}/protocol/openid-connect/certs":
            encryption_key = {"kid": "enc-1", "kty": "RSA", "use": "enc", "alg": "RSA-OAEP", "n": "AQAB", "e": "AQAB"}
            return httpx.Response(200, json={"keys": [self.jwk(), encryption_key]})
        form = dict(parse_qsl(request.content.decode()))
        if form.get("client_id") != CLIENT_ID or form.get("client_secret") != CLIENT_SECRET:
            return httpx.Response(401, json={"error": "unauthorized_client"})
        if url == f"{ISSUER}/protocol/openid-connect/token":
            self.token_requests.append(form)
            return self._token(form)
        if url == f"{ISSUER}/protocol/openid-connect/logout":
            self.logout_requests.append(form)
            self.refresh_tokens.pop(form.get("refresh_token", ""), None)
            return httpx.Response(204)
        return httpx.Response(404)

    def _token(self, form: dict[str, str]) -> httpx.Response:
        invalid_grant = httpx.Response(400, json={"error": "invalid_grant", "error_description": "Code not valid"})
        if form.get("grant_type") == "authorization_code":
            entry = self.codes.pop(form.get("code", ""), None)
            if (
                entry is None
                or form.get("redirect_uri") != entry["redirect_uri"]
                or pkce_challenge(form.get("code_verifier", "")) != entry["challenge"]
            ):
                return invalid_grant
            return self._token_response(entry["username"], entry["nonce"])
        if form.get("grant_type") == "refresh_token":
            username = self.refresh_tokens.get(form.get("refresh_token", ""))
            if username is None:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Session not active"})
            return self._token_response(username, None)
        return httpx.Response(400, json={"error": "unsupported_grant_type"})


class FakeVectorStore:
    deleted: list[str] = []

    def prepare_collection(self, collection: str | None = None, *, create: bool = False) -> str:
        return collection or "website_pages"

    def get_domain_stats(self, collection: str | None = None) -> dict[str, int]:
        return {"example.com": 3}

    def get_collection_info(self, collection: str | None = None) -> dict[str, Any]:
        return {"name": "website_pages", "vectors_count": 3, "points_count": 3, "status": "green"}

    def delete_by_domain(self, domain: str, collection: str | None = None) -> int:
        self.deleted.append(domain)
        return 3


async def no_crawl(url: str, vector_store: Any, collection: str) -> None:
    return None


class AppTestCase(unittest.TestCase):
    """The app as deployed, with the fake Keycloak and Qdrant behind it."""

    settings_overrides: dict[str, Any] = {}

    def setUp(self) -> None:
        self.keycloak = FakeKeycloak()
        self.clock = Clock()
        self.settings = make_settings(**self.settings_overrides)
        app_module.crawl_jobs.clear()
        app_module.crawl_tasks.clear()
        FakeVectorStore.deleted = []
        patches = [
            patch.object(app_module, "get_settings", return_value=self.settings),
            patch.object(app_module, "VectorStore", FakeVectorStore),
            patch.object(
                app_module,
                "new_http_client",
                lambda: httpx.AsyncClient(transport=httpx.MockTransport(self.keycloak.handler)),
            ),
            patch.object(app_module, "crawl_and_store", no_crawl),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(app_module.app, base_url=APP_URL, follow_redirects=False)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        state = app_module.app.state
        if not self.settings.auth_disabled:
            # The same Auth the app builds, with a clock the tests can move.
            state.auth = Auth.from_settings(self.settings, state.http, clock=self.clock)

    def sign_in(self, username: str = "alice", return_to: str | None = None) -> httpx.Response:
        params = {"returnTo": return_to} if return_to is not None else {}
        login = self.client.get("/auth/login", params=params)
        self.assertEqual(login.status_code, 303)
        callback = self.keycloak.sign_in(login.headers["location"], username)
        return self.client.get("/auth/callback", params=callback)

    def same_origin(self) -> dict[str, str]:
        return {"Origin": APP_URL}


class BrowserSignInTests(AppTestCase):
    def test_health_checks_need_no_sign_in(self) -> None:
        self.assertEqual(self.client.get("/health/live").text, "Healthy")
        self.assertEqual(self.client.get("/health/ready").status_code, 200)
        self.keycloak.qdrant_ready = False
        self.assertEqual(self.client.get("/health/ready").status_code, 503)

    def test_page_sends_signed_out_visitors_to_sign_in(self) -> None:
        response = self.client.get("/?tab=1")
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/auth/login?returnTo=%2F%3Ftab%3D1")
        self.assertEqual(response.headers["x-frame-options"], "DENY")

    def test_api_answers_signed_out_callers_with_401(self) -> None:
        response = self.client.get("/api/domains")
        self.assertEqual(response.status_code, 401)
        self.assertIn("Bearer", response.headers["www-authenticate"])

    def test_everything_else_needs_sign_in_too(self) -> None:
        for path in ("/static/index.html", "/docs", "/openapi.json", "/no-such-page"):
            self.assertEqual(self.client.get(path).status_code, 303, path)

    def test_sign_in_uses_the_code_flow_with_pkce(self) -> None:
        login = self.client.get("/auth/login")
        self.assertEqual(login.status_code, 303)
        location = urlsplit(login.headers["location"])
        query = {name: values[0] for name, values in parse_qs(location.query).items()}
        self.assertEqual(f"{location.scheme}://{location.netloc}{location.path}", f"{ISSUER}/protocol/openid-connect/auth")
        self.assertEqual(query["response_type"], "code")
        self.assertEqual(query["client_id"], CLIENT_ID)
        self.assertEqual(query["redirect_uri"], f"{APP_URL}/auth/callback")
        self.assertEqual(query["code_challenge_method"], "S256")
        self.assertIn("openid", query["scope"].split())
        self.assertTrue(query["state"] and query["nonce"] and query["code_challenge"])
        cookie = login.headers["set-cookie"]
        self.assertIn(f"{LOGIN_COOKIE}=", cookie)
        for attribute in ("HttpOnly", "Secure", "SameSite=lax", "Path=/"):
            self.assertIn(attribute.lower(), cookie.lower())

    def test_signed_in_person_with_the_role_gets_the_crawler(self) -> None:
        callback = self.sign_in("alice")
        self.assertEqual(callback.status_code, 303)
        self.assertEqual(callback.headers["location"], "/")
        self.assertIn(SESSION_COOKIE, self.client.cookies)
        self.assertNotIn(LOGIN_COOKIE, self.client.cookies)
        self.assertEqual(self.keycloak.token_requests[0]["grant_type"], "authorization_code")

        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Alice Admin", page.text)
        self.assertIn('action="/auth/logout"', page.text)
        self.assertEqual(self.client.get("/api/domains").json()["domains"][0]["domain"], "example.com")

    def test_sign_in_returns_to_the_page_asked_for_and_only_on_this_site(self) -> None:
        self.assertEqual(self.sign_in("alice", "/api/stats").headers["location"], "/api/stats")
        self.client.cookies.clear()
        self.assertEqual(self.sign_in("alice", "https://evil.example/").headers["location"], "/")

    def test_callback_with_another_state_is_refused(self) -> None:
        login = self.client.get("/auth/login")
        callback = self.keycloak.sign_in(login.headers["location"], "alice")
        response = self.client.get("/auth/callback", params={**callback, "state": "forged"})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn(SESSION_COOKIE, self.client.cookies)
        self.assertEqual(self.keycloak.token_requests, [])

    def test_callback_without_the_sign_in_cookie_is_refused(self) -> None:
        login = self.client.get("/auth/login")
        callback = self.keycloak.sign_in(login.headers["location"], "alice")
        self.client.cookies.clear()
        self.assertEqual(self.client.get("/auth/callback", params=callback).status_code, 400)
        self.assertEqual(self.keycloak.token_requests, [])

    def test_callback_reports_keycloak_errors(self) -> None:
        self.client.get("/auth/login")
        response = self.client.get("/auth/callback", params={"error": "access_denied", "state": "x"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("access_denied", response.text)

    def test_id_token_for_another_sign_in_is_refused(self) -> None:
        self.keycloak.id_token_nonce_override = "another-nonce"
        response = self.sign_in("alice")
        self.assertEqual(response.status_code, 502)
        self.assertNotIn(SESSION_COOKIE, self.client.cookies)

    def test_a_code_works_once(self) -> None:
        login = self.client.get("/auth/login")
        callback = self.keycloak.sign_in(login.headers["location"], "alice")
        self.assertEqual(self.client.get("/auth/callback", params=callback).status_code, 303)
        login_again = self.client.get("/auth/login")
        replay = {**callback, "state": dict(parse_qsl(urlsplit(login_again.headers["location"]).query))["state"]}
        self.assertEqual(self.client.get("/auth/callback", params=replay).status_code, 400)

    def test_person_without_the_realm_role_is_refused(self) -> None:
        self.sign_in("bob")
        page = self.client.get("/")
        self.assertEqual(page.status_code, 403)
        self.assertIn(ROLE, page.text)
        self.assertIn('action="/auth/logout"', page.text)
        self.assertEqual(self.client.get("/api/domains").status_code, 403)

    def test_a_client_role_with_the_same_name_does_not_count(self) -> None:
        self.keycloak.users["bob"]["roles"] = []
        original = self.keycloak.claims

        def with_client_role(username: str, **extra: Any) -> dict[str, Any]:
            claims = original(username, **extra)
            claims["resource_access"] = {CLIENT_ID: {"roles": [ROLE]}}
            return claims

        self.keycloak.claims = with_client_role  # type: ignore[method-assign]
        self.sign_in("bob")
        self.assertEqual(self.client.get("/api/domains").status_code, 403)

    def test_tampered_session_cookie_counts_as_signed_out(self) -> None:
        self.client.cookies.set(SESSION_COOKIE, "not-a-real-session")
        response = self.client.get("/api/domains")
        self.assertEqual(response.status_code, 401)
        self.assertIn(f'{SESSION_COOKIE}=""', response.headers["set-cookie"])


class SessionCheckTests(AppTestCase):
    def test_the_session_is_checked_with_keycloak_again_and_role_changes_apply(self) -> None:
        self.sign_in("alice")
        self.assertEqual(self.client.get("/api/domains").status_code, 200)
        self.assertEqual(len(self.keycloak.token_requests), 1)

        self.keycloak.users["alice"]["roles"] = []
        self.clock.now += 290
        response = self.client.get("/api/domains")
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.keycloak.token_requests[-1]["grant_type"], "refresh_token")
        self.assertIn(SESSION_COOKIE, response.headers["set-cookie"])

    def test_session_ended_in_keycloak_signs_out_here(self) -> None:
        self.sign_in("alice")
        self.keycloak.refresh_tokens.clear()
        self.clock.now += 290
        response = self.client.get("/api/domains")
        self.assertEqual(response.status_code, 401)
        self.assertNotIn(SESSION_COOKIE, self.client.cookies)
        self.assertEqual(self.client.get("/").status_code, 303)

    def test_keycloak_outage_keeps_people_signed_in(self) -> None:
        self.sign_in("alice")
        self.keycloak.down = True
        self.clock.now += 290
        self.assertEqual(self.client.get("/api/domains").status_code, 200)

    def test_session_ends_when_keycloak_says_it_does(self) -> None:
        self.sign_in("alice")
        self.keycloak.down = True
        self.clock.now += 1801
        self.assertEqual(self.client.get("/api/domains").status_code, 401)

    def test_requests_from_another_site_are_refused(self) -> None:
        self.sign_in("alice")
        body = {"url": "https://example.com"}
        self.assertEqual(self.client.post("/api/crawl", json=body, headers={"Origin": "https://evil.example"}).status_code, 403)
        self.assertEqual(self.client.post("/api/crawl", json=body).status_code, 403)
        self.assertEqual(self.client.delete("/api/domain/example.com").status_code, 403)
        self.assertEqual(FakeVectorStore.deleted, [])
        self.assertEqual(self.client.post("/api/crawl", json=body, headers=self.same_origin()).status_code, 200)
        same_site_fetch = {"Sec-Fetch-Site": "same-origin"}
        self.assertEqual(self.client.delete("/api/domain/example.com", headers=same_site_fetch).status_code, 200)
        self.assertEqual(FakeVectorStore.deleted, ["example.com"])

    def test_sign_out_ends_the_keycloak_session_too(self) -> None:
        self.sign_in("alice")
        refresh_token = next(iter(self.keycloak.refresh_tokens))
        response = self.client.post("/auth/logout", headers=self.same_origin())
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/auth/signed-out")
        self.assertEqual(self.keycloak.logout_requests[0]["refresh_token"], refresh_token)
        self.assertNotIn(SESSION_COOKIE, self.client.cookies)
        self.assertEqual(self.client.get("/").status_code, 303)
        self.assertEqual(self.client.get("/auth/signed-out").status_code, 200)

    def test_sign_out_from_another_site_is_refused(self) -> None:
        self.sign_in("alice")
        response = self.client.post("/auth/logout", headers={"Origin": "https://evil.example"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.keycloak.logout_requests, [])
        self.assertEqual(self.client.get("/api/domains").status_code, 200)


class AccessTokenTests(AppTestCase):
    def bearer(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_access_token_with_the_role_and_audience_is_accepted(self) -> None:
        response = self.client.get("/api/domains", headers=self.bearer(self.keycloak.access_token("alice")))
        self.assertEqual(response.status_code, 200)

    def test_access_token_can_start_a_crawl_without_an_origin(self) -> None:
        token = self.keycloak.access_token("alice")
        response = self.client.post("/api/crawl", json={"url": "example.com"}, headers=self.bearer(token))
        self.assertEqual(response.status_code, 200)

    def test_access_token_cannot_delete_a_domains_data(self) -> None:
        response = self.client.delete("/api/domain/example.com", headers=self.bearer(self.keycloak.access_token("alice")))
        self.assertEqual(response.status_code, 403)
        self.assertEqual(FakeVectorStore.deleted, [])

    def test_access_token_without_the_role_is_forbidden(self) -> None:
        response = self.client.get("/api/domains", headers=self.bearer(self.keycloak.access_token("bob")))
        self.assertEqual(response.status_code, 403)

    def test_tokens_that_are_not_valid_here_are_refused(self) -> None:
        other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        claims = self.keycloak.claims("alice", typ="Bearer", azp="skill-wanderer-mcp", aud=[AUDIENCE])
        refused = {
            "another audience": self.keycloak.access_token("alice", aud=["account"]),
            "expired": self.keycloak.access_token("alice", exp=int(time.time()) - 120),
            "another issuer": self.keycloak.access_token("alice", iss="https://evil.example/realms/staff"),
            "an ID token": self.keycloak.access_token("alice", typ="ID"),
            "unknown key": self.keycloak.sign(claims, key=other_key, kid="key-2"),
            "symmetric": self.keycloak.sign(claims, key="k" * 64, algorithm="HS256"),
            "not a JWT": "abc.def",
        }
        for name, token in refused.items():
            with self.subTest(name):
                response = self.client.get("/api/domains", headers=self.bearer(token))
                self.assertEqual(response.status_code, 401)
                self.assertIn('error="invalid_token"', response.headers["www-authenticate"])

    def test_other_authorization_schemes_are_refused(self) -> None:
        response = self.client.get("/api/domains", headers={"Authorization": "Basic YWxpY2U6cGFzc3dvcmQ="})
        self.assertEqual(response.status_code, 401)
        self.assertIn('error="invalid_request"', response.headers["www-authenticate"])

    def test_keycloak_outage_is_503_not_401(self) -> None:
        self.keycloak.down = True
        response = self.client.get("/api/domains", headers=self.bearer(self.keycloak.access_token("alice")))
        self.assertEqual(response.status_code, 503)


class LocalDevelopmentTests(AppTestCase):
    settings_overrides = {"auth_disabled": True, "app_url": "", "keycloak_issuer": ""}

    def test_sign_in_off_answers_only_this_computer(self) -> None:
        # The test client's address is "testclient", which isn't this computer's loopback address.
        self.assertEqual(self.client.get("/api/domains").status_code, 403)
        with patch("src.auth.web.LOOPBACK_HOSTS", frozenset({"testclient"})):
            self.assertEqual(self.client.get("/api/domains").status_code, 200)
            self.assertIn("Sign-in is off", self.client.get("/").text)
            response = self.client.post("/api/crawl", json={"url": "example.com"}, headers={"Origin": "https://evil.example"})
            self.assertEqual(response.status_code, 403)

    def test_sign_in_pages_go_home(self) -> None:
        self.assertEqual(self.client.get("/auth/login").headers["location"], "/")


class ConfigurationTests(unittest.TestCase):
    def build(self, **overrides: Any) -> Auth:
        return Auth.from_settings(make_settings(**overrides), httpx.AsyncClient())

    def test_complete_settings_build(self) -> None:
        auth = self.build()
        self.assertFalse(auth.disabled)
        self.assertTrue(auth.secure_cookies)
        self.assertEqual(auth.callback_url, f"{APP_URL}/auth/callback")

    def test_missing_settings_are_all_reported(self) -> None:
        with self.assertRaises(AuthConfigError) as caught:
            self.build(app_url="", keycloak_issuer="", keycloak_client_secret=SecretStr(""), session_secret=SecretStr(""))
        message = str(caught.exception)
        for name in ("APP_URL", "KEYCLOAK_ISSUER", "KEYCLOAK_CLIENT_SECRET", "SESSION_SECRET", "AUTH_DISABLED"):
            self.assertIn(name, message)

    def test_plain_http_only_on_localhost(self) -> None:
        with self.assertRaises(AuthConfigError):
            self.build(keycloak_issuer="http://sso.example.com/realms/staff")
        with self.assertRaises(AuthConfigError):
            self.build(app_url="http://crawler.example.com")
        auth = self.build(app_url="http://localhost:8000", keycloak_issuer="http://localhost:8080/realms/staff")
        self.assertFalse(auth.secure_cookies)
        self.assertEqual(auth.session_cookie, "ai_crawler_session")

    def test_app_url_is_an_origin(self) -> None:
        with self.assertRaises(AuthConfigError):
            self.build(app_url="https://crawler.example.com/crawler")
        self.assertEqual(self.build(app_url="https://crawler.example.com/").app_url, APP_URL)

    def test_short_session_secret_is_refused(self) -> None:
        with self.assertRaises(AuthConfigError):
            self.build(session_secret=SecretStr("too-short"))


class ReturnToTests(unittest.TestCase):
    def test_only_paths_on_this_site(self) -> None:
        self.assertEqual(safe_return_to("/api/stats?x=1"), "/api/stats?x=1")
        for value in (None, "", "https://evil.example", "//evil.example", "/\\evil.example", "/\nx", "/auth/logout"):
            with self.subTest(value=value):
                self.assertEqual(safe_return_to(value), "/")


class CookieTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sealer = CookieSealer("a-test-session-secret-that-is-long-enough")
        self.session = Session("user-1", "alice", "Alice", ("AI-CRAWLER",), "refresh", 1000, 2000)

    def test_session_round_trip(self) -> None:
        value = self.sealer.seal_session(self.session)
        self.assertNotIn("=", value)
        self.assertNotIn("refresh", value)
        self.assertEqual(self.sealer.open_session(value, now=1500), self.session)

    def test_ended_changed_or_foreign_sessions_are_refused(self) -> None:
        value = self.sealer.seal_session(self.session)
        self.assertIsNone(self.sealer.open_session(value, now=2000))
        changed = value[:-6] + ("A" if value[-6] != "A" else "B") + value[-5:]
        self.assertIsNone(self.sealer.open_session(changed, now=1500))
        other = CookieSealer("another-session-secret-that-is-long-enough")
        self.assertIsNone(other.open_session(value, now=1500))

    def test_a_sign_in_cookie_is_not_a_session(self) -> None:
        attempt = LoginAttempt("state", "nonce", "verifier", "/")
        value = self.sealer.seal_login(attempt)
        self.assertEqual(self.sealer.open_login(value), attempt)
        self.assertIsNone(self.sealer.open_session(value, now=0))


class KeycloakClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.fake = FakeKeycloak()
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self.fake.handler))
        self.addAsyncCleanup(self.http.aclose)
        self.monotonic = 0.0
        self.keycloak = Keycloak(
            issuer=ISSUER, client_id=CLIENT_ID, client_secret=CLIENT_SECRET, http=self.http, clock=lambda: self.monotonic
        )

    async def test_rotated_keys_are_loaded_but_not_on_every_unknown_key(self) -> None:
        await self.keycloak.verify(self.fake.access_token("alice"), typ="Bearer", audience=AUDIENCE)
        old_key = self.fake.key
        self.fake.key, self.fake.kid = rsa.generate_private_key(public_exponent=65537, key_size=2048), "key-2"
        rotated = self.fake.access_token("alice")
        with self.assertRaises(InvalidToken):
            await self.keycloak.verify(rotated, typ="Bearer", audience=AUDIENCE)
        self.monotonic += 11
        claims = await self.keycloak.verify(rotated, typ="Bearer", audience=AUDIENCE)
        self.assertEqual(claims["sub"], "user-alice")
        self.assertIsNot(old_key, self.fake.key)

    async def test_issuer_in_the_configuration_must_match(self) -> None:
        keycloak = Keycloak(
            issuer=f"{ISSUER}/", client_id=CLIENT_ID, client_secret=CLIENT_SECRET, http=self.http
        )
        self.assertEqual((await keycloak.metadata())["issuer"], ISSUER)
        wrong = Keycloak(issuer="https://sso.example.com/realms/other", client_id=CLIENT_ID, client_secret="x", http=self.http)
        with self.assertRaises(Exception):
            await wrong.metadata()


class SharedRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def test_requests_at_the_same_moment_share_one_refresh(self) -> None:
        fake = FakeKeycloak()
        http = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
        self.addAsyncCleanup(http.aclose)
        clock = Clock()
        auth = Auth.from_settings(make_settings(), http, clock=clock)
        fake.refresh_tokens["refresh-1"] = "alice"
        session = Session("user-alice", "alice", "Alice Admin", (ROLE,), "refresh-1", int(clock.now), int(clock.now) + 600)

        first, second = await asyncio.gather(auth.refresh_session(session), auth.refresh_session(session))
        self.assertEqual(len(fake.token_requests), 1)
        self.assertEqual(first, second)
        self.assertIsNotNone(first)

        # A request that still carries the old cookie a moment later gets the same answer, not a second refresh.
        self.assertEqual(await auth.refresh_session(session), first)
        self.assertEqual(len(fake.token_requests), 1)

        clock.now += 61
        await auth.refresh_session(session)
        self.assertEqual(len(fake.token_requests), 2)


if __name__ == "__main__":
    unittest.main()
