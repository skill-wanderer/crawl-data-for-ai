# Working on crawl-data-for-ai

Notes for coding agents (Codex, Claude Code) working in this repository. Read the [README](README.md) first.

## Credentials

`dev-op/` is git-ignored and exists only on the owner's machine. `dev-op/README.md` says where crawls go and what
access they need; `dev-op/credentials.env` holds the Gemini key, the Qdrant target and k3s SSH access. Use the values
when a task needs them, but never print them, never copy them into tracked files (`src/`, `tests/`, `.env.example`,
the README), and never commit `dev-op/` or `.env`.

## Crawling

```sh
.venv/Scripts/python dev-op/crawl.py --check                 # read-only: Qdrant and Gemini accept the credentials
.venv/Scripts/python dev-op/crawl.py https://example.com     # crawl a site into Qdrant
.venv/Scripts/python dev-op/crawl.py --check --collection NAME              # read-only: check another collection
.venv/Scripts/python dev-op/crawl.py https://example.com --collection NAME  # crawl into it
```

Use `.venv/bin/python` on Linux and macOS. `crawl.py` opens an SSH tunnel to the production Qdrant on the k3s host,
loads `dev-op/credentials.env` over `.env`, and runs `src.scripts.crawl_site` with the options given. Crawls go
straight into the collection the live Pathfinder chatbot reads, unless `--collection` names another; that one feeds
whichever app reads it, so name a collection only when the task does. A collection that doesn't exist stops the crawl
unless `--create-collection` is given. Crawls only add chunks. Deleting a domain's data needs the owner's go-ahead.
