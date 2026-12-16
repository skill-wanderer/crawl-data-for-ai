from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from qdrant_client.models import (
    CollectionStatus,
    Distance,
    MultiVectorComparator,
    MultiVectorConfig,
    VectorParams,
)

from src.services.crawler import CrawledPage
from src.services.vector_store import (
    CollectionMismatch,
    CollectionNotFound,
    VectorStore,
    _content_hash,
    _point_id,
    resolve_collection,
)

# What the crawler's 3-dim test embeddings fit.
VECTORS = VectorParams(size=3, distance=Distance.COSINE)


class FakeQdrantClient:
    def __init__(self, existing_payloads=None, collections=None):
        self.existing_payloads = existing_payloads or []
        # Collection name -> its vectors config, as Qdrant reports it.
        self.collections = dict(collections) if collections is not None else {"test_collection": VECTORS}
        self.created = []
        self.deleted_from = []
        self.upserted = []
        self.upsert_call_sizes = []
        self.upsert_collections = []
        self.scroll_calls = []

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=name) for name in self.collections])

    def get_collection(self, collection_name):
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=self.collections[collection_name])),
            vectors_count=None,
            points_count=len(self.existing_payloads),
            status=CollectionStatus.GREEN,
        )

    def create_collection(self, collection_name, vectors_config):
        self.created.append((collection_name, vectors_config))
        self.collections[collection_name] = vectors_config

    def scroll(self, **kwargs):
        self.scroll_calls.append(kwargs)
        records = [SimpleNamespace(payload=payload) for payload in self.existing_payloads]
        return records, None

    def upsert(self, **kwargs):
        points = kwargs["points"]
        self.upsert_call_sizes.append(len(points))
        self.upsert_collections.append(kwargs["collection_name"])
        self.upserted.extend(points)
        self.existing_payloads.extend(point.payload for point in points)

    def count(self, **kwargs):
        return SimpleNamespace(count=2)

    def delete(self, **kwargs):
        self.deleted_from.append(kwargs["collection_name"])


def make_store(existing_payloads=None, collections=None):
    store = VectorStore.__new__(VectorStore)
    store.settings = SimpleNamespace(
        qdrant_collection="test_collection",
        embedding_dimension=3,
        qdrant_scroll_batch_size=100,
        qdrant_upsert_batch_size=10,
        qdrant_max_retries=1,
        qdrant_retry_base_delay=0,
        qdrant_retry_max_delay=0,
    )
    store.client = FakeQdrantClient(existing_payloads, collections)
    store._get_embeddings = Mock(side_effect=lambda texts: [[0.1] for _ in texts])
    return store


class AdditiveStoreTests(unittest.TestCase):
    def setUp(self):
        self.page = CrawledPage(
            url="https://example.com/about",
            domain="example.com",
            title="About",
            content="This is enough page content for an additive crawl test.",
            meta_description="Example description",
            headings=["About"],
        )

    def test_legacy_point_without_hash_is_not_added_again(self):
        stored_text = (
            "Title: About\n"
            "Description: Example description\n\n"
            "This is enough page content for an additive crawl test."
        )
        store = make_store([{"url": self.page.url, "text": stored_text}])

        added = store.store_pages([self.page], crawl_id="crawl-test")

        self.assertEqual(added, 0)
        store._get_embeddings.assert_not_called()
        self.assertEqual(store.client.upserted, [])

    def test_only_unseen_chunks_are_embedded_and_upserted(self):
        existing_text = "already stored"
        store = make_store([
            {
                "url": self.page.url,
                "text": existing_text,
                "content_hash": _content_hash(existing_text),
            }
        ])

        with patch(
            "src.services.vector_store._chunk_text",
            return_value=[existing_text, "new content", "new content"],
        ):
            added = store.store_pages([self.page], crawl_id="crawl-test")

        self.assertEqual(added, 1)
        store._get_embeddings.assert_called_once_with(["new content"])
        self.assertEqual(len(store.client.upserted), 1)

        point = store.client.upserted[0]
        expected_hash = _content_hash("new content")
        self.assertEqual(
            str(point.id),
            _point_id(self.page.domain, self.page.url, expected_hash),
        )
        self.assertEqual(point.payload["content_hash"], expected_hash)
        self.assertEqual(point.payload["chunk_index"], 1)
        self.assertEqual(point.payload["total_chunks"], 3)
        self.assertEqual(point.payload["crawl_id"], "crawl-test")

    def test_same_text_at_another_url_is_kept_as_a_separate_source(self):
        text = "shared content"
        store = make_store([
            {
                "url": "https://example.com/first",
                "text": text,
                "content_hash": _content_hash(text),
            }
        ])
        second_page = CrawledPage(
            url="https://example.com/second",
            domain="example.com",
            title="Second",
            content="Second page content long enough to crawl.",
        )

        with patch("src.services.vector_store._chunk_text", return_value=[text]):
            added = store.store_pages([second_page], crawl_id="crawl-test")

        self.assertEqual(added, 1)
        self.assertEqual(store.client.upserted[0].payload["url"], second_page.url)

    def test_streaming_session_checks_qdrant_separately_for_each_url(self):
        store = make_store()
        session = store.start_additive_crawl("example.com", crawl_id="crawl-test")
        second_page = CrawledPage(
            url="https://example.com/second",
            domain="example.com",
            title="Second",
            content="Second page content long enough to crawl.",
        )

        self.assertEqual(store.client.scroll_calls, [])
        store.store_page(self.page, session)
        store.store_page(second_page, session)

        self.assertEqual(len(store.client.scroll_calls), 2)
        filters = [call_args["scroll_filter"] for call_args in store.client.scroll_calls]
        filtered_urls = [
            condition.match.value
            for scroll_filter in filters
            for condition in scroll_filter.must
            if condition.key == "url"
        ]
        self.assertEqual(filtered_urls, [self.page.url, second_page.url])
        self.assertEqual(session.pages_processed, 2)
        self.assertEqual(session.added, 2)

    def test_each_successful_chunk_is_checkpointed_before_a_later_failure(self):
        store = make_store()
        store._get_embeddings = Mock(
            side_effect=[[[0.1]], RuntimeError("resource exhausted")]
        )
        chunks = ["first new chunk", "second new chunk", "third new chunk"]

        with patch("src.services.vector_store._chunk_text", return_value=chunks):
            with self.assertRaisesRegex(RuntimeError, "resource exhausted"):
                store.store_pages([self.page], crawl_id="failed-crawl")

        self.assertEqual(len(store.client.upserted), 1)
        self.assertEqual(store.client.upserted[0].payload["text"], chunks[0])

        # A retry sees the first checkpoint and continues with only the two
        # chunks that did not land during the failed run.
        store._get_embeddings = Mock(side_effect=lambda texts: [[0.2] for _ in texts])
        with patch("src.services.vector_store._chunk_text", return_value=chunks):
            added = store.store_pages([self.page], crawl_id="retry-crawl")

        self.assertEqual(added, 2)
        self.assertEqual(
            [point.payload["text"] for point in store.client.upserted],
            chunks,
        )
        self.assertEqual(store.client.upsert_call_sizes, [1, 1, 1])
        self.assertEqual(
            store._get_embeddings.call_args_list,
            [call([chunks[1]]), call([chunks[2]])],
        )


class CollectionTests(unittest.TestCase):
    page = CrawledPage(
        url="https://example.com/about",
        domain="example.com",
        title="About",
        content="This is enough page content for a collection test.",
    )

    def test_a_crawl_reads_and_writes_only_the_collection_it_was_started_for(self):
        store = make_store(collections={"test_collection": VECTORS, "docs_pages": VECTORS})
        session = store.start_additive_crawl("example.com", crawl_id="crawl-test", collection="docs_pages")

        store.store_page(self.page, session)

        self.assertEqual(session.collection, "docs_pages")
        self.assertEqual([c["collection_name"] for c in store.client.scroll_calls], ["docs_pages"])
        self.assertEqual(store.client.upsert_collections, ["docs_pages"])

    def test_without_a_collection_crawls_use_the_default(self):
        store = make_store()
        store.store_pages([self.page], crawl_id="crawl-test")
        self.assertEqual(store.client.upsert_collections, ["test_collection"])

    def test_a_missing_collection_is_created_only_when_asked(self):
        store = make_store()
        with self.assertRaisesRegex(CollectionNotFound, r"'new_pages'.*test_collection"):
            store.prepare_collection("new_pages")
        self.assertEqual(store.client.created, [])

        self.assertEqual(store.prepare_collection("new_pages", create=True), "new_pages")
        self.assertEqual(store.client.created, [("new_pages", VECTORS)])

    def test_the_default_collection_is_created_when_missing(self):
        store = make_store(collections={})
        self.assertEqual(store.prepare_collection(), "test_collection")
        self.assertEqual(store.client.created, [("test_collection", VECTORS)])

    def test_an_existing_collection_is_used_as_it_is(self):
        store = make_store(collections={"test_collection": VECTORS, "docs_pages": VECTORS})
        self.assertEqual(store.prepare_collection("docs_pages", create=True), "docs_pages")
        self.assertEqual(store.client.created, [])

    def test_collections_the_embeddings_dont_fit_are_refused(self):
        store = make_store(collections={
            "small": VectorParams(size=768, distance=Distance.COSINE),
            "named": {"text": VECTORS},
            "multi": VectorParams(
                size=3,
                distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM),
            ),
        })
        with self.assertRaisesRegex(CollectionMismatch, "768-dim"):
            store.prepare_collection("small")
        for name in ("named", "multi"):
            with self.subTest(name), self.assertRaisesRegex(CollectionMismatch, "unnamed vector"):
                store.prepare_collection(name)

    def test_a_collection_another_request_created_first_is_used(self):
        store = make_store()

        def lost_the_race(collection_name, vectors_config):
            store.client.collections[collection_name] = vectors_config
            raise RuntimeError(f"Collection `{collection_name}` already exists!")

        store.client.create_collection = lost_the_race
        self.assertEqual(store.prepare_collection("new_pages", create=True), "new_pages")

    def test_a_create_that_failed_is_reported(self):
        store = make_store()
        store.client.create_collection = Mock(side_effect=RuntimeError("disk full"))
        with self.assertRaisesRegex(RuntimeError, "disk full"):
            store.prepare_collection("new_pages", create=True)

    def test_names_that_could_change_a_qdrant_request_are_refused(self):
        for name in ("website_pages", "docs-2024.v1", "_private", "x" * 255):
            with self.subTest(name=name):
                self.assertEqual(resolve_collection(name, "website_pages"), name)
        bad = ("", "a/b", "../x", "x?y", "a#b", "a b", "-flag", ".hidden", "x" * 256, "pagés", "x\n")
        for name in bad:
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve_collection(name, "website_pages")
        # QDRANT_COLLECTION is used as configured.
        self.assertEqual(resolve_collection(None, "odd name"), "odd name")
        self.assertEqual(resolve_collection("odd name", "odd name"), "odd name")

        store = make_store()
        with self.assertRaises(ValueError):
            store.start_additive_crawl("example.com", collection="a/b")
        with self.assertRaises(ValueError):
            store.delete_by_domain("example.com", "a/b")
        self.assertEqual(store.client.deleted_from, [])

    def test_the_list_says_which_collections_crawls_can_use(self):
        store = make_store(collections={
            "test_collection": VECTORS,
            "docs_pages": VECTORS,
            "small": VectorParams(size=768, distance=Distance.COSINE),
            "odd name": VECTORS,
        })
        listed = {c["name"]: c for c in store.list_collections()}

        self.assertEqual(list(listed), ["docs_pages", "odd name", "small", "test_collection"])
        self.assertEqual(
            [name for name, c in listed.items() if c["usable"]], ["docs_pages", "test_collection"]
        )
        self.assertEqual([name for name, c in listed.items() if c["default"]], ["test_collection"])
        self.assertIn("768-dim", listed["small"]["problem"])
        self.assertIn("name", listed["odd name"]["problem"])
        # Not looked up: its name would go into a REST path unescaped.
        self.assertIsNone(listed["odd name"]["points_count"])

    def test_reads_and_deletes_use_the_collection_they_name(self):
        store = make_store(collections={"test_collection": VECTORS, "docs_pages": VECTORS})

        store.get_domain_stats("docs_pages")
        self.assertEqual(store.client.scroll_calls[-1]["collection_name"], "docs_pages")
        self.assertEqual(store.get_collection_info("docs_pages")["name"], "docs_pages")
        self.assertEqual(store.delete_by_domain("example.com", "docs_pages"), 2)
        self.assertEqual(store.client.deleted_from, ["docs_pages"])

    def test_reads_and_deletes_in_a_missing_collection_are_not_found(self):
        store = make_store()
        calls = {
            "stats": lambda: store.get_domain_stats("nope"),
            "info": lambda: store.get_collection_info("nope"),
            "delete": lambda: store.delete_by_domain("example.com", "nope"),
        }
        for name, read_or_delete in calls.items():
            with self.subTest(name), self.assertRaises(CollectionNotFound):
                read_or_delete()
        self.assertEqual(store.client.deleted_from, [])


if __name__ == "__main__":
    unittest.main()
