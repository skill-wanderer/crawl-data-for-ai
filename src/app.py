"""
FastAPI application with domain management endpoints and UI.
"""

import asyncio
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, field_validator

from src.auth import Auth, AuthMiddleware, Principal, current_principal
from src.auth import router as auth_router
from src.config import Settings, get_settings
from src.services.crawler import WebCrawler
from src.services.vector_store import (
    AdditiveCrawlSession,
    CollectionMismatch,
    CollectionNotFound,
    VectorStore,
    resolve_collection,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class _SkipHealthChecks(logging.Filter):
    """Kubernetes probes the app every few seconds; those lines would bury the crawl logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return "/health/" not in message and "/readyz" not in message


logging.getLogger("uvicorn.access").addFilter(_SkipHealthChecks())
logging.getLogger("httpx").addFilter(_SkipHealthChecks())

T = TypeVar("T")

# Track crawl jobs and their asyncio tasks by (collection, domain): the same domain can be crawled
# into several collections.
crawl_jobs: dict[tuple[str, str], dict] = {}
crawl_tasks: dict[tuple[str, str], asyncio.Task] = {}


def new_http_client() -> httpx.AsyncClient:
    """Outbound HTTP for Keycloak and the readiness check (not for crawling)."""
    return httpx.AsyncClient(timeout=15.0, follow_redirects=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.http = new_http_client()
    # Checked first: a misconfigured sign-in stops the app before it waits on Qdrant.
    app.state.auth = Auth.from_settings(settings, app.state.http)
    app.state.vector_store = VectorStore()
    try:
        # Creates QDRANT_COLLECTION on the first start.
        app.state.vector_store.prepare_collection()
    except CollectionMismatch as exc:
        # Crawls into it are refused with this message; other collections still work.
        logger.warning("%s", exc)
    logger.info("Vector store initialized.")
    yield
    await app.state.http.aclose()
    # Shutdown: cancel all running crawl tasks
    for (collection, domain), task in list(crawl_tasks.items()):
        if not task.done():
            logger.info("Cancelling the crawl of %s into %s", domain, collection)
            task.cancel()
    # Wait for all tasks to finish cancellation
    if crawl_tasks:
        await asyncio.gather(*crawl_tasks.values(), return_exceptions=True)
        crawl_tasks.clear()
    logger.info("All crawl tasks cleaned up.")


app = FastAPI(title="Web Crawler for AI", lifespan=lifespan)
# Every route needs a signed-in caller with the realm role, except /auth/* and /health/*.
app.add_middleware(AuthMiddleware)
app.include_router(auth_router)
app.mount("/static", StaticFiles(directory="public"), name="static")
templates = Jinja2Templates(directory="public")


# --- Pydantic models ---

class DomainRequest(BaseModel):
    url: str
    # The Qdrant collection to store the pages in; QDRANT_COLLECTION when left out.
    collection: str | None = None
    # Create the collection if it doesn't exist yet. Without it, a crawl into a missing collection
    # is refused, so a mistyped name doesn't start a new collection that nothing reads.
    create_collection: bool = False

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        v = v.strip()
        if not v.startswith(("http://", "https://")):
            v = f"https://{v}"
        parsed = urlparse(v)
        if not parsed.netloc:
            raise ValueError("Invalid URL")
        return v


class DomainResponse(BaseModel):
    domain: str
    collection: str
    status: str
    message: str


class JobStatus(BaseModel):
    domain: str
    collection: str
    status: str  # "crawling", "completed", "failed"
    pages_crawled: int = 0
    vectors_stored: int = 0
    error: str | None = None


# --- Choosing the collection ---

def chosen_collection(collection: str | None = None) -> str:
    """FastAPI dependency: the collection in ?collection=, or QDRANT_COLLECTION without one."""
    try:
        return resolve_collection(collection, app.state.settings.qdrant_collection)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


async def _store_call(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run a blocking vector-store call in a thread. A missing collection answers 404."""
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except CollectionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


# --- Background crawl task ---

async def crawl_and_store(url: str, vector_store: VectorStore, collection: str):
    """Background task: crawl a website and store results in a Qdrant collection.

    The caller has checked the collection with VectorStore.prepare_collection.
    """
    parsed = urlparse(url)
    domain = parsed.netloc.lower().removeprefix("www.")
    key = (collection, domain)

    job = crawl_jobs[key] = {
        "status": "crawling",
        "pages_crawled": 0,
        "vectors_stored": 0,
        "error": None,
    }

    crawler = WebCrawler(url, include_subdomains=False)
    try:
        # Process every URL as a streaming checkpoint:
        # crawl -> check that URL in Qdrant -> embed -> store -> next URL.
        session: AdditiveCrawlSession = await asyncio.to_thread(
            vector_store.start_additive_crawl, domain, collection=collection
        )

        def update_vector_progress(total_added: int):
            job["vectors_stored"] = total_added

        def store_crawled_page(page):
            job["pages_crawled"] += 1
            vector_store.store_page(page, session, update_vector_progress)

        await crawler.crawl(on_page=store_crawled_page, collect_pages=False)

        job["status"] = "completed"
        logger.info(
            f"Streaming additive crawl complete for {domain} into {collection}: "
            f"{crawler.pages_crawled} pages scanned, {session.added} new vectors"
        )

    except asyncio.CancelledError:
        crawler.stop()
        logger.info(f"Crawl cancelled for {domain} into {collection} (server shutting down)")
        job["status"] = "failed"
        job["error"] = "Cancelled due to server shutdown"
    except Exception as e:
        logger.error(f"Crawl failed for {domain} into {collection}: {e}")
        job["status"] = "failed"
        job["error"] = str(e)
    finally:
        crawl_tasks.pop(key, None)


# --- API routes ---

@app.get("/health/live", response_class=PlainTextResponse, include_in_schema=False)
async def health_live():
    """The process answers. No dependencies: a Qdrant outage must not get the pod restarted."""
    return "Healthy"


@app.get("/health/ready", response_class=PlainTextResponse, include_in_schema=False)
async def health_ready(request: Request):
    """Qdrant answers, so crawls can be stored and domains listed."""
    ready = await qdrant_ready(request.app.state.settings, request.app.state.http)
    return PlainTextResponse("Healthy" if ready else "Unhealthy", status_code=200 if ready else 503)


async def qdrant_ready(settings: Settings, http: httpx.AsyncClient) -> bool:
    scheme = "https" if settings.qdrant_https else "http"
    headers = {"api-key": settings.qdrant_api_key} if settings.qdrant_api_key else {}
    try:
        response = await http.get(
            f"{scheme}://{settings.qdrant_host}:{settings.qdrant_port}/readyz", headers=headers, timeout=3.0
        )
    except httpx.HTTPError as exc:
        logger.warning("Qdrant isn't ready: %s", exc)
        return False
    return response.status_code == 200


@app.get("/", response_class=HTMLResponse)
async def index(request: Request, principal: Principal = Depends(current_principal)):
    return templates.TemplateResponse(request, "index.html", {"user": principal})


@app.post("/api/crawl", response_model=DomainResponse)
async def start_crawl(req: DomainRequest, principal: Principal = Depends(current_principal)):
    """Start crawling a domain into a collection: the one the body names, or QDRANT_COLLECTION.

    A collection that doesn't exist yet is created only with "create_collection": true;
    QDRANT_COLLECTION always is. Existing vectors stay untouched. Only content chunks that are
    not already stored for the same source URL are added.
    """
    parsed = urlparse(req.url)
    domain = parsed.netloc.lower().removeprefix("www.")
    collection = chosen_collection(req.collection)
    key = (collection, domain)
    vector_store: VectorStore = app.state.vector_store

    # Refuse a missing or unsuitable collection now, before anything is crawled.
    try:
        await asyncio.to_thread(vector_store.prepare_collection, collection, create=req.create_collection)
    except CollectionNotFound as exc:
        raise HTTPException(
            status_code=404, detail=f'{exc} Send "create_collection": true to create it.'
        ) from None
    except CollectionMismatch as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None

    # No await between this check and registering the task, so two requests can't both start it.
    running = crawl_tasks.get(key)
    if running is not None and not running.done():
        raise HTTPException(status_code=409, detail=f"Crawl already in progress for {domain} in {collection}")

    # Start background crawl as a tracked asyncio task
    logger.info(
        "%s (%s) started a crawl of %s into %s", principal.display_name, principal.subject, req.url, collection
    )
    task = asyncio.create_task(crawl_and_store(req.url, vector_store, collection))
    crawl_tasks[key] = task

    return DomainResponse(
        domain=domain,
        collection=collection,
        status="started",
        message=(
            f"Streaming crawl of {domain} into {collection} started. Each URL will be checked "
            "and stored before the next URL is crawled."
        ),
    )


@app.delete("/api/domain/{domain}", response_model=DomainResponse)
async def delete_domain(
    domain: str,
    collection: str = Depends(chosen_collection),
    principal: Principal = Depends(current_principal),
):
    """Delete all data for a domain from a collection: ?collection=, or QDRANT_COLLECTION.

    Only people may do this, from the crawler's page: an access token can't,
    even with the realm role, so scripts and agents can add data but not remove it.
    """
    if principal.method == "bearer":
        raise HTTPException(
            status_code=403,
            detail="Deleting a domain's data is only possible from the crawler's page, signed in as a person.",
        )
    vector_store: VectorStore = app.state.vector_store
    deleted = await _store_call(vector_store.delete_by_domain, domain, collection)

    # Clear job status
    clean_domain = domain.lower().removeprefix("www.").removeprefix("http://").removeprefix("https://").split("/")[0]
    crawl_jobs.pop((collection, clean_domain), None)
    logger.info(
        "%s (%s) deleted %d vectors for %s from %s",
        principal.display_name,
        principal.subject,
        deleted,
        clean_domain,
        collection,
    )

    return DomainResponse(
        domain=clean_domain,
        collection=collection,
        status="deleted",
        message=f"Deleted {deleted} vectors for {clean_domain} from {collection}.",
    )


@app.get("/api/status/{domain}", response_model=JobStatus)
async def get_crawl_status(domain: str, collection: str = Depends(chosen_collection)):
    """Get the status of a crawl job into a collection: ?collection=, or QDRANT_COLLECTION."""
    clean_domain = domain.lower().removeprefix("www.")
    job = crawl_jobs.get((collection, clean_domain))
    if job is None:
        raise HTTPException(status_code=404, detail=f"No crawl job found for {clean_domain} in {collection}")

    return JobStatus(
        domain=clean_domain,
        collection=collection,
        status=job["status"],
        pages_crawled=job["pages_crawled"],
        vectors_stored=job["vectors_stored"],
        error=job.get("error"),
    )


@app.get("/api/collections")
async def list_collections():
    """List the collections in Qdrant, which ones crawls can write to, and the default one."""
    vector_store: VectorStore = app.state.vector_store
    collections = await _store_call(vector_store.list_collections)
    return {"default": app.state.settings.qdrant_collection, "collections": collections}


@app.get("/api/domains")
async def list_domains(collection: str = Depends(chosen_collection)):
    """List the domains in a collection with their vector counts and crawl status."""
    vector_store: VectorStore = app.state.vector_store
    stats = await _store_call(vector_store.get_domain_stats, collection)

    domains = []
    for domain, count in stats.items():
        job = crawl_jobs.get((collection, domain), {})
        domains.append({
            "domain": domain,
            "vectors_count": count,
            "crawl_status": job.get("status", "unknown"),
            "pages_crawled": job.get("pages_crawled", 0),
        })

    return {"collection": collection, "domains": domains}


@app.get("/api/stats")
async def get_stats(collection: str = Depends(chosen_collection)):
    """Get statistics for a collection: ?collection=, or QDRANT_COLLECTION."""
    vector_store: VectorStore = app.state.vector_store
    return await _store_call(vector_store.get_collection_info, collection)
