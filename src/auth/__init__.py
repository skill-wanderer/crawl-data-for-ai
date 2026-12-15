"""Sign-in through Keycloak's staff realm (skill-wanderer-admin), like the client portal's admin side: only callers with
the realm role in KEYCLOAK_REQUIRED_ROLE (AI-CRAWLER) get past AuthMiddleware.

- People sign in in the browser: authorization code flow with PKCE through this app's confidential client, and an
  encrypted, HttpOnly session cookie that is checked with Keycloak again every few minutes.
- Scripts and agents send a Keycloak access token as `Authorization: Bearer`; it must list KEYCLOAK_AUDIENCE.
"""

from src.auth.keycloak import InvalidGrant, InvalidToken, Keycloak, KeycloakUnavailable, realm_roles
from src.auth.service import LOCAL_PRINCIPAL, Auth, AuthConfigError, Principal, safe_return_to
from src.auth.session import CookieSealer, LoginAttempt, Session
from src.auth.web import AuthMiddleware, current_principal, router

__all__ = [
    "LOCAL_PRINCIPAL",
    "Auth",
    "AuthConfigError",
    "AuthMiddleware",
    "CookieSealer",
    "InvalidGrant",
    "InvalidToken",
    "Keycloak",
    "KeycloakUnavailable",
    "LoginAttempt",
    "Principal",
    "Session",
    "current_principal",
    "realm_roles",
    "router",
    "safe_return_to",
]
