"""Choosing the Qdrant collection through the web app's API: crawls, domain lists, stats, status and deletes.

The app runs as in tests.test_auth, behind the fake Keycloak, with a vector store that holds a few collections.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

from src import app as app_module
from src.services.vector_store import CollectionMismatch, CollectionNotFound
from tests.test_auth import AppTestCase


class FakeCollections:
    """Qdrant with a few collections, as the vector store reports them."""

    def __init__(self) -> None:
        # Collection -> domain -> vectors.
        self.collections: dict[str, dict[str, int]] = {
            "website_pages": {"example.com": 3},
            "docs_pages": {"docs.example.com": 5},
            "small_vectors": {},
        }
        self.created: list[str] = []
        self.deleted: list[tuple[str, str]] = []

    def _require(self, collection: str) -> None:
        if collection not in self.collections:
            raise CollectionNotFound(f"Qdrant has no collection {collection!r}.")

    def prepare_collection(self, collection: str | None = None, *, create: bool = False) -> str:
        collection = collection or "website_pages"
        if collection not in self.collections:
            if not create:
                raise CollectionNotFound(f"Qdrant has no collection {collection!r}.")
            self.collections[collection] = {}
            self.created.append(collection)
        if collection == "small_vectors":
            raise CollectionMismatch("Crawls can't write to 'small_vectors': it holds 768-dim vectors.")
        return collection

    def list_collections(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "default": name == "website_pages",
                "points_count": sum(domains.values()),
                "usable": name != "small_vectors",
                "problem": "it holds 768-dim vectors" if name == "small_vectors" else None,
            }
            for name, domains in sorted(self.collections.items())
        ]

    def get_domain_stats(self, collection: str) -> dict[str, int]:
        self._require(collection)
        return dict(self.collections[collection])

    def get_collection_info(self, collection: str) -> dict[str, Any]:
        self._require(collection)
        count = sum(self.collections[collection].values())
        return {"name": collection, "vectors_count": count, "points_count": count, "status": "green"}

    def delete_by_domain(self, domain: str, collection: str) -> int:
        self._require(collection)
        self.deleted.append((collection, domain))
        return self.collections[collection].pop(domain, 0)


class CollectionApiTests(AppTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.store = FakeCollections()
        app_module.app.state.vector_store = self.store
        self.crawls: list[tuple[str, str]] = []
        self.crawl_seconds = 0.0

        def record_crawl(url: str, vector_store: Any, collection: str) -> Any:
            # Recorded when the app starts the crawl, before it answers.
            self.crawls.append((url, collection))
            return asyncio.sleep(self.crawl_seconds)

        patcher = patch.object(app_module, "crawl_and_store", record_crawl)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.agent = {"Authorization": f"Bearer {self.keycloak.access_token('alice')}"}

    def crawl(self, **body: Any):
        return self.client.post("/api/crawl", json=body, headers=self.agent)

    def get(self, path: str, **params: str):
        return self.client.get(path, params=params, headers=self.agent)

    def test_the_collections_are_listed_with_the_default(self) -> None:
        body = self.get("/api/collections").json()
        self.assertEqual(body["default"], "website_pages")
        self.assertEqual([c["name"] for c in body["collections"]], ["docs_pages", "small_vectors", "website_pages"])
        self.assertEqual([c["name"] for c in body["collections"] if not c["usable"]], ["small_vectors"])

    def test_a_crawl_goes_into_the_collection_it_names(self) -> None:
        response = self.crawl(url="docs.example.com", collection="docs_pages")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["collection"], "docs_pages")
        self.assertEqual(self.crawls, [("https://docs.example.com", "docs_pages")])

    def test_a_crawl_that_names_no_collection_goes_into_the_default(self) -> None:
        response = self.crawl(url="example.com")
        self.assertEqual(response.json()["collection"], "website_pages")
        self.assertEqual(self.crawls, [("https://example.com", "website_pages")])

    def test_a_missing_collection_is_created_only_when_the_crawl_asks(self) -> None:
        response = self.crawl(url="example.com", collection="new_pages")
        self.assertEqual(response.status_code, 404)
        self.assertIn('"create_collection": true', response.json()["detail"])
        self.assertEqual((self.crawls, self.store.created), ([], []))

        response = self.crawl(url="example.com", collection="new_pages", create_collection=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.store.created, ["new_pages"])
        self.assertEqual(self.crawls, [("https://example.com", "new_pages")])

    def test_a_collection_the_embeddings_dont_fit_is_refused(self) -> None:
        response = self.crawl(url="example.com", collection="small_vectors")
        self.assertEqual(response.status_code, 409)
        self.assertIn("768-dim", response.json()["detail"])
        self.assertEqual(self.crawls, [])

    def test_names_that_could_change_a_qdrant_request_are_refused(self) -> None:
        self.assertEqual(self.crawl(url="example.com", collection="docs_pages/points").status_code, 422)
        self.assertEqual(self.crawl(url="example.com", collection="").status_code, 422)
        for path in ("/api/domains", "/api/stats", "/api/status/example.com"):
            with self.subTest(path):
                self.assertEqual(self.get(path, collection="../website_pages").status_code, 422)
        self.assertEqual(self.crawls, [])

    def test_domains_and_stats_show_the_collection_asked_for(self) -> None:
        domains = self.get("/api/domains", collection="docs_pages").json()
        self.assertEqual(domains["collection"], "docs_pages")
        self.assertEqual([d["domain"] for d in domains["domains"]], ["docs.example.com"])
        stats = self.get("/api/stats", collection="docs_pages").json()
        self.assertEqual((stats["name"], stats["points_count"]), ("docs_pages", 5))

        default = self.get("/api/domains").json()
        self.assertEqual((default["collection"], [d["domain"] for d in default["domains"]]), ("website_pages", ["example.com"]))
        self.assertEqual(self.get("/api/stats", collection="nope").status_code, 404)
        self.assertEqual(self.get("/api/domains", collection="nope").status_code, 404)

    def test_one_domain_can_be_crawled_into_two_collections_at_once(self) -> None:
        self.crawl_seconds = 3600  # each crawl runs until the app stops
        self.assertEqual(self.crawl(url="example.com").status_code, 200)
        self.assertEqual(self.crawl(url="example.com").status_code, 409)
        self.assertEqual(self.crawl(url="example.com", collection="docs_pages").status_code, 200)
        self.assertEqual(
            self.crawls, [("https://example.com", "website_pages"), ("https://example.com", "docs_pages")]
        )

    def test_crawl_status_is_kept_per_collection(self) -> None:
        app_module.crawl_jobs[("docs_pages", "example.com")] = {
            "status": "completed",
            "pages_crawled": 2,
            "vectors_stored": 4,
            "error": None,
        }
        response = self.get("/api/status/example.com", collection="docs_pages")
        self.assertEqual(response.status_code, 200)
        self.assertEqual((response.json()["collection"], response.json()["vectors_stored"]), ("docs_pages", 4))
        # Nothing crawled example.com into the default collection.
        self.assertEqual(self.get("/api/status/example.com").status_code, 404)

    def test_a_person_deletes_a_domain_from_the_chosen_collection_only(self) -> None:
        self.sign_in("alice")
        response = self.client.delete(
            "/api/domain/docs.example.com", params={"collection": "docs_pages"}, headers=self.same_origin()
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["collection"], "docs_pages")
        self.assertIn("from docs_pages", response.json()["message"])
        self.assertEqual(self.store.deleted, [("docs_pages", "docs.example.com")])
        self.assertEqual(self.store.collections["website_pages"], {"example.com": 3})

    def test_an_agent_still_cannot_delete_in_any_collection(self) -> None:
        response = self.client.delete(
            "/api/domain/docs.example.com", params={"collection": "docs_pages"}, headers=self.agent
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.store.deleted, [])
