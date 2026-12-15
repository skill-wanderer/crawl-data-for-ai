"""The sign-in pages, and the middleware that lets only signed-in callers with the realm role through."""

from __future__ import annotations

import hmac
import logging
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.auth.keycloak import InvalidGrant, InvalidToken, KeycloakUnavailable
from src.auth.service import LOCAL_PRINCIPAL, LOOPBACK_HOSTS, Auth, Principal, Session, safe_return_to

logger = logging.getLogger(__name__)

# Reachable without signing in. Everything else needs a signed-in caller with the realm role.
PUBLIC_PREFIXES = ("/auth/", "/health/")
API_PREFIX = "/api/"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}
CROSS_SITE = "Refused a request from another site. Use the crawler's own page."


class _Keep:
    """Leave the session cookie as it is."""


KEEP = _Keep()

templates = Jinja2Templates(directory="public")

Action = Literal["sign-in", "sign-out"] | None


def current_principal(request: Request) -> Principal:
    """FastAPI dependency: the caller the middleware let through."""
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, Principal):
        raise HTTPException(status_code=401, detail="Sign in to use the crawler.")
    return principal


def page(request: Request, status_code: int, title: str, message: str, action: Action = None) -> Response:
    """A small page about signing in: a title, what happened, and a sign-in or sign-out button."""
    return templates.TemplateResponse(
        request,
        "auth.html",
        {"title": title, "message": message, "action": action},
        status_code=status_code,
    )


class AuthMiddleware(BaseHTTPMiddleware):
    """Lets a request through only for a caller with the realm role: a person with a session cookie, or a caller with
    an access token from the realm. The sign-in pages and the health checks are open to all."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await self._dispatch(request, call_next)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    async def _dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path
        if path.startswith(PUBLIC_PREFIXES):
            return await call_next(request)

        auth: Auth = request.app.state.auth
        wants_json = path.startswith(API_PREFIX)

        if auth.disabled:
            client = request.client.host if request.client else None
            if client not in LOOPBACK_HOSTS:
                return _refuse(
                    request,
                    403,
                    "Sign-in is turned off on this server (AUTH_DISABLED), so it only answers requests from the "
                    "computer it runs on.",
                    wants_json,
                )
            if request.method not in SAFE_METHODS and not auth.is_same_origin(request):
                return _refuse(request, 403, CROSS_SITE, wants_json)
            request.state.principal = LOCAL_PRINCIPAL
            return await call_next(request)

        # KEEP: leave the session cookie as it is. None: clear it. A Session: store it.
        cookie: Session | None | _Keep = KEEP

        authorization = request.headers.get("authorization")
        if authorization is not None:
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not token.strip():
                return _unauthorized("invalid_request", "Send an access token as 'Authorization: Bearer <token>'.")
            try:
                principal = await auth.principal_from_token(token.strip())
            except InvalidToken as exc:
                logger.info("Refused an access token for %s %s: %s", request.method, path, exc)
                return _unauthorized("invalid_token", "The access token isn't valid here.")
            except KeycloakUnavailable as exc:
                logger.warning("Couldn't check an access token: %s", exc)
                return _refuse(request, 503, "Keycloak isn't answering, so the access token can't be checked.", True)
        else:
            had_cookie = bool(request.cookies.get(auth.session_cookie))
            session = auth.read_session(request)
            if session is not None and auth.check_due(session):
                try:
                    renewed = await auth.refresh_session(session)
                except KeycloakUnavailable:
                    # Keep the session until it expires rather than sign everyone out during an outage.
                    renewed = session
                else:
                    cookie = renewed
                session = renewed
            if session is None:
                if had_cookie:
                    cookie = None
                return _with_cookie(auth, _sign_in_first(request, wants_json), cookie)
            if request.method not in SAFE_METHODS and not auth.is_same_origin(request):
                logger.warning("Refused a cross-site %s %s for %s", request.method, path, session.display_name)
                return _with_cookie(auth, _refuse(request, 403, CROSS_SITE, wants_json), cookie)
            principal = auth.session_principal(session)

        if auth.required_role not in principal.roles:
            logger.info(
                "Refused %s %s from %s (%s, client %s): no %s realm role",
                request.method,
                path,
                principal.display_name,
                principal.subject,
                principal.client_id or "browser",
                auth.required_role,
            )
            return _with_cookie(auth, _forbidden(request, auth, principal, wants_json), cookie)

        request.state.principal = principal
        response = await call_next(request)
        return _with_cookie(auth, response, cookie)


def _with_cookie(auth: Auth, response: Response, cookie: Session | None | _Keep) -> Response:
    if cookie is None:
        auth.clear_session_cookie(response)
    elif isinstance(cookie, Session):
        auth.set_session_cookie(response, cookie)
    return response


def _unauthorized(error: str, detail: str) -> Response:
    return JSONResponse(
        {"detail": detail},
        status_code=401,
        headers={"WWW-Authenticate": f'Bearer realm="ai-crawler", error="{error}"'},
    )


def _sign_in_first(request: Request, wants_json: bool) -> Response:
    if wants_json or request.method not in ("GET", "HEAD"):
        return JSONResponse(
            {"detail": "Sign in to use the crawler."},
            status_code=401,
            headers={"WWW-Authenticate": 'Bearer realm="ai-crawler"'},
        )
    target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    return RedirectResponse(f"/auth/login?returnTo={quote(target, safe='')}", status_code=303)


def _forbidden(request: Request, auth: Auth, principal: Principal, wants_json: bool) -> Response:
    if wants_json:
        return JSONResponse(
            {"detail": f"This account needs the Keycloak realm role {auth.required_role}."},
            status_code=403,
        )
    return page(
        request,
        403,
        "No access",
        f"You're signed in as {principal.display_name}, but this account doesn't have the realm role "
        f"{auth.required_role}. Ask an administrator of the staff realm to add it, then sign in again.",
        action="sign-out",
    )


def _refuse(request: Request, status_code: int, message: str, wants_json: bool) -> Response:
    if wants_json:
        return JSONResponse({"detail": message}, status_code=status_code)
    title = "Not available" if status_code >= 500 else "Refused"
    return page(request, status_code, title, message)


# --- Sign-in pages ---

router = APIRouter(include_in_schema=False)


@router.get("/auth/login")
async def login(request: Request, returnTo: str | None = None) -> Response:  # noqa: N803 - query parameter name
    """Sends the browser to Keycloak: the authorization code flow with PKCE."""
    auth: Auth = request.app.state.auth
    if auth.disabled:
        return RedirectResponse("/", status_code=303)
    try:
        url, attempt = await auth.begin_login(safe_return_to(returnTo))
    except KeycloakUnavailable as exc:
        logger.error("Couldn't start a sign-in: %s", exc)
        return page(
            request,
            503,
            "Keycloak isn't answering",
            "Signing in goes through Keycloak, which didn't answer. Try again in a minute.",
            action="sign-in",
        )
    response = RedirectResponse(url, status_code=303)
    auth.set_login_cookie(response, attempt)
    return response


@router.get("/auth/callback")
async def callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """Keycloak sends the browser back here with a code; exchanging it starts the session."""
    auth: Auth = request.app.state.auth
    if auth.disabled:
        return RedirectResponse("/", status_code=303)

    def fail(status_code: int, title: str, message: str) -> Response:
        response = page(request, status_code, title, message, action="sign-in")
        auth.clear_login_cookie(response)
        return response

    if error:
        logger.info("Keycloak ended a sign-in with %r", error)
        return fail(400, "Sign-in didn't finish", f"Keycloak answered “{error}”. Sign in again.")

    attempt = auth.read_login_attempt(request)
    if attempt is None or not code or not state or not hmac.compare_digest(state.encode(), attempt.state.encode()):
        return fail(
            400,
            "Sign-in expired",
            "This sign-in took more than 10 minutes, or was started in another tab. Sign in again.",
        )

    try:
        session = await auth.finish_login(attempt, code)
    except InvalidGrant as exc:
        logger.info("Keycloak refused a sign-in code: %s", exc)
        return fail(400, "Sign-in expired", "Keycloak no longer accepts this sign-in. Sign in again.")
    except (InvalidToken, KeycloakUnavailable) as exc:
        logger.error("A sign-in failed: %s", exc)
        return fail(
            502,
            "Couldn't finish signing in",
            "Keycloak's answer couldn't be used. Try again; if it keeps happening, the app's log says why.",
        )

    logger.info(
        "%s (%s) signed in%s",
        session.display_name,
        session.subject,
        "" if auth.required_role in session.roles else f" without the {auth.required_role} role",
    )
    response = RedirectResponse(attempt.return_to, status_code=303)
    auth.set_session_cookie(response, session)
    auth.clear_login_cookie(response)
    return response


@router.post("/auth/logout")
async def logout(request: Request) -> Response:
    """Signs out here and in Keycloak, so the next sign-in asks for the password again."""
    auth: Auth = request.app.state.auth
    if auth.disabled:
        return RedirectResponse("/", status_code=303)
    if not auth.is_same_origin(request):
        return page(request, 403, "Refused", CROSS_SITE)

    session = auth.read_session(request)
    if session is not None:
        try:
            await auth.end_session(session)
        except KeycloakUnavailable as exc:
            logger.warning("Signed %s out here, but couldn't end their Keycloak session: %s", session.display_name, exc)
        logger.info("%s (%s) signed out", session.display_name, session.subject)
    response = RedirectResponse("/auth/signed-out", status_code=303)
    auth.clear_session_cookie(response)
    return response


@router.get("/auth/signed-out")
async def signed_out(request: Request) -> Response:
    return page(request, 200, "Signed out", "You're signed out of the AI crawler and of Keycloak.", action="sign-in")
