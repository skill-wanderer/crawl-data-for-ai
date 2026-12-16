"""
Standalone script to crawl a website and store data in Qdrant.

Usage:
    python -m src.scripts.crawl_site https://skill-wanderer.com
    python -m src.scripts.crawl_site https://skill-wanderer.com --collection docs_pages
    python -m src.scripts.crawl_site https://skill-wanderer.com --collection docs_pages --create-collection

Pages go into QDRANT_COLLECTION unless --collection names another collection. A collection that
doesn't exist yet is created only with --create-collection (QDRANT_COLLECTION always is), so a
mistyped name stops the crawl instead of starting a new collection that nothing reads.
"""

import argparse
import asyncio
import logging
import sys

from src.config import get_settings
from src.services.crawler import WebCrawler
from src.services.vector_store import (
    CollectionError,
    CollectionNotFound,
    VectorStore,
    resolve_collection,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def main(url: str, collection: str | None = None, create_collection: bool = False):
    logger.info(f"Starting crawl for: {url}")

    store = VectorStore()
    # Refuse a missing or unsuitable collection before anything is crawled.
    collection = await asyncio.to_thread(
        store.prepare_collection, collection, create=create_collection
    )
    logger.info(f"Storing pages in collection: {collection}")

    # Check and store each URL before crawling the next one. Full page bodies
    # and domain-wide Qdrant keys are not retained in memory.
    crawler = WebCrawler(url, include_subdomains=False)
    session = await asyncio.to_thread(
        store.start_additive_crawl, crawler.root_domain, collection=collection
    )

    def store_crawled_page(page):
        store.store_page(page, session)

    await crawler.crawl(on_page=store_crawled_page, collect_pages=False)
    logger.info(
        f"Crawled {crawler.pages_crawled} pages and added "
        f"{session.added} new vectors to {collection}."
    )

    # Print summary
    print(f"\n{'='*50}")
    print(f"Crawl Summary for {crawler.root_domain}")
    print(f"{'='*50}")
    print(f"Collection: {collection}")
    print(f"Pages crawled: {crawler.pages_crawled}")
    print(f"New vectors added: {session.added}")
    print(f"{'='*50}")


def _collection_arg(name: str) -> str:
    try:
        return resolve_collection(name, get_settings().qdrant_collection)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.scripts.crawl_site",
        description="Crawl a website and add its pages to a Qdrant collection.",
    )
    parser.add_argument("url", help="where to start, such as https://skill-wanderer.com")
    parser.add_argument(
        "--collection",
        type=_collection_arg,
        metavar="NAME",
        help="the Qdrant collection to store the pages in (default: QDRANT_COLLECTION)",
    )
    parser.add_argument(
        "--create-collection",
        action="store_true",
        help="create the collection if it doesn't exist yet",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(main(args.url, args.collection, args.create_collection))
    except CollectionNotFound as exc:
        sys.exit(f"{exc} Pass --create-collection to create it.")
    except CollectionError as exc:
        sys.exit(str(exc))
