from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    gemini_api_key: str = ""

    # --- Sign-in (Keycloak) for the web app and its API ---
    # The web app answers only people and agents with the realm role below. The
    # CLI (src.scripts.crawl_site) doesn't read these settings.
    #
    # Public origin people open the app at, e.g. https://ai-crawler.skill-wanderer.com,
    # without a path or trailing slash. Keycloak sends browsers back to it +
    # /auth/callback, and browser requests that change something must come from it.
    app_url: str = ""
    # The staff realm, exactly as in the tokens' "iss" claim.
    keycloak_issuer: str = ""
    # This app's own confidential client in that realm (standard flow with PKCE).
    keycloak_client_id: str = "ai-crawler"
    keycloak_client_secret: SecretStr = SecretStr("")
    # Realm role every caller needs. A client role with the same name doesn't count.
    keycloak_required_role: str = "AI-CRAWLER"
    # Access tokens sent as "Authorization: Bearer" must list this audience. The
    # staff realm's shared MCP client and the admin front end's client add it; the
    # realm role decides what each app opens.
    keycloak_audience: str = "skill-wanderer-mcp"
    # Encrypts the session cookie: at least 32 characters. Changing it signs everyone out.
    session_secret: SecretStr = SecretStr("")
    # Local development only: no sign-in, and the app answers requests from this
    # computer only. Never set it on a server.
    auth_disabled: bool = False

    # --- Qdrant connection ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    # gRPC sends vectors as packed float32 instead of JSON decimal text
    # (~12KB vs ~65KB per 3072-dim point). Strongly recommended for remote servers.
    qdrant_prefer_grpc: bool = False
    qdrant_https: bool = False
    qdrant_api_key: str = ""
    # Seconds. The client library defaults to httpx's 5s, which is far too low
    # for multi-megabyte upserts over a long-haul link.
    qdrant_timeout: int = 120
    qdrant_collection: str = "website_pages"

    # Deprecated compatibility setting. Writes are now always checkpointed one
    # chunk at a time so completed work survives a later failure.
    qdrant_upsert_batch_size: int = 32
    # Points per scroll request when aggregating stats or finding existing data.
    qdrant_scroll_batch_size: int = 1000

    # --- Qdrant retry policy (exponential backoff) ---
    qdrant_max_retries: int = 5
    qdrant_retry_base_delay: float = 1.0
    qdrant_retry_max_delay: float = 30.0

    # --- Embeddings ---
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 3072
    # Maximum texts per direct Gemini embed_content call. Additive crawling
    # always embeds one chunk at a time to preserve per-chunk checkpoints.
    embedding_batch_size: int = 100

    # --- Chunking ---
    # Changing these changes how stored documents are split; existing vectors
    # are not re-chunked retroactively.
    chunk_size: int = 2000
    chunk_overlap: int = 200

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
