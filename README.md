# crawl-data-for-ai

Web crawler that uses **Playwright** to scrape websites and stores the content in a **Qdrant** vector database using **Google Gemini** embeddings. Built for powering AI chatbots with website knowledge.

## Architecture

```
┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│   Web UI (HTML)  │─────▶│  FastAPI Backend  │─────▶│   Qdrant Vector  │
│  Domain Manager  │      │  /api/crawl       │      │   Database       │
└──────────────────┘      │  /api/domains     │      └──────────────────┘
                          │  /api/status      │              ▲
                          └────────┬──────────┘              │
                                   │                         │
                          ┌────────▼──────────┐     ┌────────┴─────────┐
                          │ Playwright Crawler │     │ Gemini Embeddings│
                          │ (headless browser) │────▶│ (text → vectors) │
                          └───────────────────┘     └──────────────────┘
```

Every page and API route needs the `AI-CRAWLER` realm role from Keycloak's staff realm. That means a person signed in
through Keycloak, or a script or agent with an access token ([Sign-in](#sign-in)).

## Features

- **Playwright-based crawling** — renders JavaScript-heavy sites via headless Chromium
- **Domain-scoped storage** — each crawled page stores its root domain, ready for future subdomain support
- **Choose the collection** — crawl into any Qdrant collection the embeddings fit, picked on the page, in the API or
  on the command line ([Collections](#collections))
- **Qdrant vector database** — stores chunked page content as embeddings for semantic search
- **Gemini embeddings** — uses Google's latest embedding model
- **Additive recrawls** — recrawls embed and store only content chunks that are not already present
- **Web UI** — add domains, monitor crawl progress, add new content, or delete domain data
- **Background processing** — crawls run asynchronously without blocking the API
- **Sign-in through Keycloak** — staff sign in through the `skill-wanderer-admin` realm and need the `AI-CRAWLER` role
- **Runs in k3s** — a container image and manifests for the production cluster, next to the Qdrant the chatbot reads

## Prerequisites

- Python 3.11+
- Docker (for Qdrant)
- Google Gemini API key

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/skill-wanderer/crawl-data-for-ai.git
cd crawl-data-for-ai

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
playwright install chromium
```

### 2. Start Qdrant

```bash
docker compose up -d
```

Qdrant dashboard will be available at http://localhost:6333/dashboard

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env: add your Gemini API key and choose how to sign in (below)
```

Choose one:

- `AUTH_DISABLED=true` runs the app without sign-in. It then answers only requests from your own computer, so never
  set it on a server.
- Or sign in through Keycloak: `APP_URL=http://localhost:8000`, plus `KEYCLOAK_CLIENT_ID`, `KEYCLOAK_CLIENT_SECRET` and
  `SESSION_SECRET` for a client whose redirect URI is `http://localhost:8000/auth/callback` ([Sign-in](#sign-in)).

With neither, the app stops at start and lists the missing settings.

### 4. Run the application

**Web UI + API server:**
```bash
python -m src
```
Open http://localhost:8000 in your browser.

**CLI crawl (standalone):**
```bash
python -m src.scripts.crawl_site https://skill-wanderer.com
python -m src.scripts.crawl_site https://skill-wanderer.com --collection docs_pages   # into another collection
```

## API Endpoints

Every route except `/auth/*` and `/health/*` needs the `AI-CRAWLER` realm role: a person signed in in the browser, or
`Authorization: Bearer <access token>`. Without it, `/api/*` answers 401 (no or invalid sign-in) or 403 (no role), and
pages send the browser to sign in. Browser requests that change something must come from the app's own pages.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `POST` | `/api/crawl` | Start crawling a domain (body: `{"url": "...", "collection": "..."}`; `collection` is optional) |
| `GET` | `/api/collections` | List the Qdrant collections, the default one, and which ones crawls can write to |
| `GET` | `/api/domains` | List the crawled domains in a collection, with stats |
| `GET` | `/api/status/{domain}` | Get crawl job status |
| `DELETE` | `/api/domain/{domain}` | Delete all vectors for a domain from a collection. People only: access tokens get 403 |
| `GET` | `/api/stats` | Get Qdrant collection statistics |
| `GET` | `/auth/login` | Sign in through Keycloak (`?returnTo=/path` to come back to a page) |
| `GET` | `/auth/callback` | Where Keycloak sends the browser back |
| `POST` | `/auth/logout` | Sign out here and in Keycloak |
| `GET` | `/health/live` | The process answers |
| `GET` | `/health/ready` | Qdrant answers |

The routes that read or delete a collection's data take `?collection=`. Without it they use `QDRANT_COLLECTION`.

## Collections

Crawls store pages in the Qdrant collection `QDRANT_COLLECTION` (`website_pages` unless set) unless they name another
one. Each chatbot can read its own collection, so one crawler can feed several.

- **On the page**, pick the collection at the top. The stats, the domain list, *Add New Content* and *Delete* then work
  on that collection, and the address (`?collection=`) keeps the choice. *New collection…* names one that doesn't exist
  yet: the first crawl into it creates it.
- **In the API**, send `"collection"` with `POST /api/crawl`, and `?collection=` to `GET /api/domains`, `GET /api/stats`,
  `GET /api/status/{domain}` and `DELETE /api/domain/{domain}`.
- **On the command line**, pass `--collection NAME`.

Before it crawls anything, a crawl refuses:

- a collection that doesn't exist, unless the crawl asks to create it with `"create_collection": true` or
  `--create-collection`. A mistyped name therefore stops the crawl instead of starting a collection no chatbot reads.
  `QDRANT_COLLECTION` itself is created whenever it is missing.
- a collection the embeddings don't fit. The crawler writes one unnamed `EMBEDDING_DIMENSION` vector per chunk, so a
  collection with another vector size, named vectors or multivectors can't take them.
- a name other than up to 255 letters, digits, `_`, `-` and `.`, starting with a letter, digit or `_`.

Domains are crawled, listed and deleted per collection. The same site can be in several collections, and a recrawl
adds only the chunks missing from the collection it writes to.

## Sign-in

The web app and its API answer only people and agents with the realm role `AI-CRAWLER` in Keycloak's staff realm,
`skill-wanderer-admin`. It is the same realm as the client portal's admin side and the staff MCP servers. The CLI
(`src.scripts.crawl_site`) doesn't sign in: it writes to Qdrant directly.

- **People** open the app, sign in through Keycloak, and stay signed in through an encrypted, HttpOnly cookie. Whenever
  Keycloak's access token is about to expire (5 minutes by default), the app asks Keycloak again. Removing the role,
  disabling the user or ending their Keycloak session therefore locks them out within that time. *Sign out* ends the
  Keycloak session too, so the next sign-in asks for the password again.
- **Scripts and agents** send `Authorization: Bearer <access token>`. The token must come from the same realm, list the
  audience `skill-wanderer-mcp`, and carry the realm role, as for the realm's other staff APIs. They can start crawls
  and read their status, but only people can delete a domain's data.

The log names who started each crawl and who deleted which domain.

### Keycloak setup

In the realm `skill-wanderer-admin`:

1. *Realm roles* › *Create role*: `AI-CRAWLER`. Assign it to the staff who crawl, in *Users* › the user ›
   *Role mapping* (or to a group). Only the realm role counts: a client role with the same name doesn't open anything.
2. *Clients* › *Create client*, client ID `ai-crawler`:
   - *Client authentication* on. *Authentication flow*: *Standard flow* only.
   - *Valid redirect URIs*: `https://ai-crawler.skill-wanderer.com/auth/callback`.
   - *Advanced* › *Proof Key for Code Exchange Code Challenge Method*: `S256`.
   - Keep the default client scopes: `basic` carries the user id and `roles` the realm roles.
3. Copy the secret from *Credentials* into `KEYCLOAK_CLIENT_SECRET`.

To sign in to a copy running on your own computer, create a second client the same way, with the redirect URI
`http://localhost:8000/auth/callback`. Don't add a localhost address to the production client.

### Agents

An agent that runs on its own gets its own confidential client, so the log shows its crawls under its own name:

1. *Create client*: client ID such as `agent-ai-crawler`. *Client authentication* on. *Authentication flow*:
   *Service accounts roles* only.
2. *Service accounts roles* › *Assign role* › filter by realm roles › `AI-CRAWLER`.
3. *Client scopes* › `agent-ai-crawler-dedicated` › *Configure a new mapper* › *Audience*: *Included Custom Audience*
   `skill-wanderer-mcp`, *Add to access token* on.
4. Copy the secret from *Credentials* into the agent's own secret store.

```bash
TOKEN=$(curl -s https://sso.skill-wanderer.com/realms/skill-wanderer-admin/protocol/openid-connect/token \
  -d grant_type=client_credentials -d client_id=agent-ai-crawler --data-urlencode client_secret="$AGENT_SECRET" \
  | jq -r .access_token)
curl -H "Authorization: Bearer $TOKEN" https://ai-crawler.skill-wanderer.com/api/domains
curl -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"url": "https://example.com"}' https://ai-crawler.skill-wanderer.com/api/crawl
```

Other clients in the realm that add the `skill-wanderer-mcp` audience, such as the shared `skill-wanderer-mcp` client
and the admin front end's, issue tokens the crawler accepts too. The realm role still decides: only users with
`AI-CRAWLER` get in.

## Project Structure

```
src/
├── __init__.py
├── __main__.py          # Entry point (uvicorn server)
├── app.py               # FastAPI application + routes
├── config.py            # Settings from .env
├── auth/
│   ├── keycloak.py      # Keycloak: sign-in endpoints and token signature checks
│   ├── session.py       # The encrypted session cookie
│   ├── service.py       # Who may call: sessions, access tokens, the realm role
│   └── web.py           # Sign-in routes and the middleware in front of every route
├── services/
│   ├── crawler.py       # Playwright web crawler
│   └── vector_store.py  # Qdrant + Gemini embeddings
└── scripts/
    └── crawl_site.py    # CLI crawl script
public/
├── index.html           # Web UI
└── auth.html            # Sign-in, sign-out and "no access" pages
tests/                   # unittest suites
k8s/                     # Deployment for the production k3s cluster
Dockerfile               # The app with headless Chromium
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

The sign-in tests run against a fake Keycloak, so nothing else needs to be running.

## Deploying

The production crawler runs in the k3s cluster, next to the Qdrant the chatbot reads. Pushing a `v*.*.*` tag runs the
tests and builds the image. The workflow then checks that the image starts, refuses requests without sign-in, and runs
Chromium, and only then publishes it to `ghcr.io/skill-wanderer/crawl-data-for-ai`.
[k8s/README.md](k8s/README.md) covers configuring, deploying and upgrading.

## How It Works

1. **Crawl one URL** — Playwright renders one same-domain URL and extracts its text, title, headings, and metadata.
2. **Check and chunk** — The page is split into overlapping chunks (2000 chars, 200 overlap), and existing `(URL, content hash)` pairs are skipped.
3. **Embed and store immediately** — Each missing chunk is embedded and upserted to Qdrant one at a time.
4. **Continue** — Only after that URL has been checked and stored does Playwright crawl the next URL. Full page bodies are not accumulated in memory, and completed writes survive a later failure.
5. **Recrawl** — The crawler compares each chunk by source URL and exact content hash, then immediately adds only chunks that are not already stored. Existing vectors are never changed or removed.
6. **Full recrawl** — Delete the domain first, then crawl it again. This is the only workflow that replaces all previously stored data.

Data is tagged with the **root domain** (e.g., `skill-wanderer.com`) so the chatbot microservice can query by domain, and future subdomain crawling will share the same domain tag.

An additive recrawl intentionally keeps historical chunks. If an existing page changes, its new chunks are added and its older chunks remain available. Delete the domain before crawling when the database should contain only the website's current version.

## Future: Chatbot Integration

The data stored in Qdrant is designed to be consumed by a separate chatbot microservice. That service will:
- Accept user questions
- Generate an embedding for the question using Gemini
- Search Qdrant for the most relevant chunks
- Use an LLM to generate an answer based on the retrieved context
