"""
Unified Knowledge and Benchmark Retriever Module.

This module provides a unified interface for retrieving reference source
documents across three distinct corpus backends using the `corpus`
parameter:

1. 'Wikipedia' (Default):
   - Dynamic external search via the live Wikimedia Search REST API.
   - Transparently caches search queries and canonical retrieved passages
     to disk at `cache/wikipedia.json` using normalized query keys.
   - Always stores lossless passages containing canonical article titles
     to eliminate redundant network requests and insulate batch runs
     against upstream Wikimedia API throttling.
   - If `prepend_title` is False, titles are cleanly stripped in memory
     at retrieval time without corrupting the on-disk cache.
   - Emits structured audit log records via self.logger on every cache hit
     and miss.
   - Incorporates configurable rate limiting and exponential backoff to
     gracefully handle HTTP 429 throttling and transient network errors.

2. 'LFQA':
   - Static benchmark lookup over the 45 test instances in
     `data/LFQA/test.json` (managed via LAQuerDataset).
   - Maps questions and query IDs to candidate web passages.

3. 'ASQA':
   - Benchmark lookup over the 50 ASQA evaluation instances in
     `data/ASQA/test.json` (managed via LAQuerDataset).
   - Maps ambiguous questions to annotated gold Wikipedia reference
     passages (providing an oracle ground-truth baseline).
"""

import html
import json
import logging
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from bootstrap import LAQuerBootstrap
from dataset import LAQuerDataset


class LAQuerRetriever:
    """
    Unified evidence retriever across Wikipedia, LFQA, and ASQA corpora.
    Provides disk-backed caching with explicit audit trails and robust
    rate-limiting resilience against upstream API throttling.
    """

    CORPORA = ["WIKIPEDIA", "LFQA", "ASQA"]

    def __init__(
        self,
        top_k=3,
        prepend_title=True,
        data_dir=None,
        cache_dir=None,
        request_delay=0.8,
        max_retries=3,
    ):
        """
        Initialize retriever with ranking preferences and cache paths.

        Params:
            top_k (int): Number of passage chunks to return for dynamic
                search. Defaults to 3.
            prepend_title (bool): Whether to include '[Title: ...]' in
                returned passages. Defaults to True.
            data_dir (str, optional): Target data directory path. If None,
                auto-discovered via LAQuerBootstrap.
            cache_dir (str, optional): Target cache directory path. If None,
                auto-discovered as 'cache' under repo root.
            request_delay (float): Politeness sleep in seconds prior to API
                calls. Defaults to 0.8.
            max_retries (int): Maximum retry attempts for throttled HTTP
                requests. Defaults to 3.
        """
        self.top_k = top_k
        self.prepend_title = prepend_title
        self.request_delay = request_delay
        self.max_retries = max_retries

        # Instance-level logger
        self.logger = logging.getLogger(self.__class__.__name__)

        # Telemetry counters for cache and network audit trail
        self.cache_hits = 0
        self.cache_misses = 0
        self.live_requests = 0
        self.rate_limit_retries = 0

        self.root_dir = LAQuerBootstrap.get_repo_root()
        self.data_dir = data_dir or os.path.join(self.root_dir, "data")
        self.cache_dir = cache_dir or os.path.join(self.root_dir, "cache")
        self.dataset_manager = LAQuerDataset(data_dir=self.data_dir)

        self.wiki_cache_path = os.path.join(
            self.cache_dir, "wikipedia.json"
        )

        self._lfqa_cache = None
        self._asqa_cache = None
        self._wiki_disk_cache = self._load_wiki_cache()

    def _load_wiki_cache(self):
        """
        Load persisted Wikipedia search results from cache directory.

        Output:
            dict: Mapping from query key string to list of doc strings.
        """
        if os.path.exists(self.wiki_cache_path):
            try:
                with open(self.wiki_cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_wiki_cache(self):
        """
        Flush in-memory Wikipedia query cache to disk.
        """
        os.makedirs(self.cache_dir, exist_ok=True)
        try:
            with open(self.wiki_cache_path, "w", encoding="utf-8") as f:
                json.dump(self._wiki_disk_cache, f, indent=2)
        except Exception:
            pass

    def _load_lfqa_data(self):
        """
        Load and cache LFQA test instances indexed by question and ID.

        Output:
            dict: Mapping from normalized query or ID to list of doc texts.
        """
        if self._lfqa_cache is not None:
            return self._lfqa_cache

        records = self.dataset_manager.load_lfqa()
        cache = {}

        for rec in records:
            docs = []
            for doc in rec.get("docs", []):
                text = doc.get("text", "").strip()
                if text:
                    docs.append(text)

            query = rec.get("query", "").strip().lower()
            query_id = str(rec.get("query_id", "")).strip().lower()

            if query:
                cache[query] = docs
            if query_id:
                cache[query_id] = docs

        self._lfqa_cache = cache
        return self._lfqa_cache

    def _load_asqa_data(self):
        """
        Load and cache ASQA 50-sample gold instances.

        Output:
            dict: Mapping from question or ID to gold doc texts.
        """
        if self._asqa_cache is not None:
            return self._asqa_cache

        records = self.dataset_manager.load_asqa()
        cache = {}

        for rec in records:
            docs = []
            for doc in rec.get("gold_docs", []):
                text = doc.get("text", "").strip()
                if text:
                    docs.append(text)

            query = rec.get("question", "").strip().lower()
            sample_id = str(rec.get("sample_id", "")).strip().lower()

            if query:
                cache[query] = docs
            if sample_id:
                cache[sample_id] = docs

        self._asqa_cache = cache
        return self._asqa_cache

    def _format_passages(self, passages):
        """
        Format cached or retrieved passages based on prepend_title setting.
        Disk cache always preserves titles; this method strips them in
        memory if the caller explicitly requested naked text.

        Params:
            passages (list of str): Passages containing title headers.

        Output:
            list of str: Formatted passage strings.
        """
        formatted = []
        for p in passages:
            if self.prepend_title:
                formatted.append(p)
            else:
                clean_p = re.sub(r"^\[Title:\s*[^\]]+\]\s*", "", p)
                formatted.append(clean_p)
        return formatted

    def _search_wikipedia(self, query):
        """
        Query Wikimedia API with transparent disk caching, audit logging,
        politeness delays, and exponential backoff retry handling.

        Params:
            query (str): Search string or atomic claim.

        Output:
            list of str: Ranked paragraph passages.
        """
        clean_q = re.sub(r"[^\w\s]", " ", query).strip().lower()
        if not clean_q:
            return []

        # Check clean normalized query key (with fallback for legacy keys)
        cached_passages = None
        if clean_q in self._wiki_disk_cache:
            cached_passages = self._wiki_disk_cache[clean_q]
        elif f"{clean_q}__prep=True" in self._wiki_disk_cache:
            cached_passages = self._wiki_disk_cache[f"{clean_q}__prep=True"]
        elif f"{clean_q}__prep=False" in self._wiki_disk_cache:
            cached_passages = self._wiki_disk_cache[f"{clean_q}__prep=False"]

        if cached_passages is not None:
            self.cache_hits += 1
            self.logger.info(
                "[Retriever Cache HIT] Query: '%s' | Passages: %d | "
                "Total Hits: %d",
                clean_q,
                len(cached_passages),
                self.cache_hits,
            )
            selected = cached_passages[: self.top_k]
            return self._format_passages(selected)

        self.cache_misses += 1
        self.logger.debug(
            "[Retriever Cache MISS] Query: '%s' | Initiating live search.",
            clean_q,
        )

        encoded_q = urllib.parse.quote(clean_q)
        url = (
            f"https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={encoded_q}&format=json&srlimit={self.top_k}"
        )

        headers = {
            "User-Agent": (
                "Tellbrite-BriteIQ-LAQuerAudit/1.0 "
                "(engineering@tellbrite.com; Academic NLP Research)"
            )
        }

        data = None
        for attempt in range(self.max_retries):
            # Enforce politeness spacing before outbound HTTP call
            if self.request_delay > 0:
                time.sleep(self.request_delay)

            self.live_requests += 1
            req = urllib.request.Request(url, headers=headers)

            try:
                with urllib.request.urlopen(req, timeout=12) as resp:
                    raw_data = resp.read().decode("utf-8")
                    data = json.loads(raw_data)
                break

            except urllib.error.HTTPError as err:
                if err.code == 429:
                    self.rate_limit_retries += 1
                    retry_header = err.headers.get("Retry-After")
                    try:
                        retry_after = (
                            int(retry_header) if retry_header else 2
                        )
                    except (TypeError, ValueError):
                        retry_after = 2
                    sleep_time = retry_after + random.uniform(0.5, 1.5)
                    self.logger.warning(
                        "[Retriever 429 Throttled] Query: '%s' | Retrying in "
                        "%.2fs (Attempt %d/%d)...",
                        clean_q,
                        sleep_time,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(sleep_time)
                    continue

                if err.code in (500, 502, 503, 504):
                    if attempt < self.max_retries - 1:
                        sleep_time = (2 ** attempt) + random.uniform(
                            0.5, 1.0
                        )
                        self.logger.warning(
                            "[Retriever %d Server Error] Query: '%s' | "
                            "Backing off for %.2fs (Attempt %d/%d)...",
                            err.code,
                            clean_q,
                            sleep_time,
                            attempt + 1,
                            self.max_retries,
                        )
                        time.sleep(sleep_time)
                        continue

                self.logger.error(
                    "[Retriever HTTP Error] Code %d for query '%s': %s",
                    err.code,
                    clean_q,
                    err.reason,
                )
                return []

            except (urllib.error.URLError, TimeoutError, Exception) as err:
                if attempt < self.max_retries - 1:
                    sleep_time = (2 ** attempt) + random.uniform(0.5, 1.0)
                    self.logger.warning(
                        "[Retriever Network Error] %s for query '%s' | "
                        "Backing off for %.2fs (Attempt %d/%d)...",
                        str(err),
                        clean_q,
                        sleep_time,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(sleep_time)
                    continue

                self.logger.error(
                    "[Retriever Failed] Exceeded %d retries for query "
                    "'%s'. Final error: %s",
                    self.max_retries,
                    clean_q,
                    str(err),
                )
                return []

        if data is None:
            return []

        search_results = data.get("query", {}).get("search", [])
        canonical_passages = []

        for item in search_results:
            title = item.get("title", "").strip()
            snippet = item.get("snippet", "")
            clean_snippet = re.sub(r"<[^>]+>", "", snippet).strip()
            clean_snippet = html.unescape(clean_snippet)

            if clean_snippet:
                # Always persist canonical title losslessly to disk
                if title:
                    canonical_passages.append(
                        f"[Title: {title}] {clean_snippet}"
                    )
                else:
                    canonical_passages.append(clean_snippet)

        # Store lossless canonical records using clean query key
        self._wiki_disk_cache[clean_q] = canonical_passages
        self._save_wiki_cache()

        selected = canonical_passages[: self.top_k]
        return self._format_passages(selected)

    def retrieve(self, query, corpus="Wikipedia"):
        """
        Retrieve ground truth or candidate passages from specified corpus.

        Params:
            query (str): Question text, sample ID, or target claim.
            corpus (str): Target corpus ('Wikipedia', 'LFQA', or 'ASQA').
                Defaults to 'Wikipedia'.

        Output:
            list of str: List of candidate or reference document strings.

        Raises:
            ValueError: If corpus is not one of the supported values.
        """
        normalized_corpus = corpus.strip().upper()
        if normalized_corpus not in self.CORPORA:
            raise ValueError(
                f"Unsupported corpus '{corpus}'. Must be one of: "
                f"{self.CORPORA}"
            )

        if normalized_corpus == "WIKIPEDIA":
            return self._search_wikipedia(query)

        if normalized_corpus == "LFQA":
            cache = self._load_lfqa_data()
            norm_q = query.strip().lower()
            return cache.get(norm_q, [])

        if normalized_corpus == "ASQA":
            cache = self._load_asqa_data()
            norm_q = query.strip().lower()
            return cache.get(norm_q, [])

        return []

    def get_audit_summary(self):
        """
        Return a formatted dictionary summarizing retrieval and cache metrics.

        Output:
            dict: Summary metrics for audit reporting.
        """
        total = self.cache_hits + self.cache_misses
        hit_rate = (
            (self.cache_hits / total * 100.0) if total > 0 else 0.0
        )
        return {
            "total_queries": total,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate_pct": round(hit_rate, 2),
            "live_http_requests": self.live_requests,
            "rate_limit_retries": self.rate_limit_retries,
        }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    print("=== [Unit Test] LAQuerRetriever ===")

    # 1. Bootstrap environment via LAQuerBootstrap
    LAQuerBootstrap.bootstrap_environment()

    retriever = LAQuerRetriever(top_k=2, prepend_title=True)

    assert "CORPORA" in dir(LAQuerRetriever), "Must define CORPORA."
    print("Supported Corpora: " + str(LAQuerRetriever.CORPORA))

    # Test 1: Wikipedia dynamic retrieval and clean key disk caching
    test_claim = "Sean Giambrone played Adam Goldberg in The Goldbergs."
    clean_k = re.sub(r"[^\w\s]", " ", test_claim).strip().lower()
    print("\nTest 1: Wikipedia Dynamic Retrieval (default corpus)...")
    print("  Claim:     " + test_claim)
    print("  Cache Key: " + clean_k)
    wiki_docs = retriever.retrieve(test_claim)
    print("  Passages Retrieved: " + str(len(wiki_docs)))
    for i, d in enumerate(wiki_docs):
        print(f"    [{i + 1}] {d[:70]}...")

    assert len(wiki_docs) > 0, "Wikipedia retrieval failed."
    assert os.path.exists(
        retriever.wiki_cache_path
    ), "Cache file was not created on disk."
    assert clean_k in retriever._wiki_disk_cache, (
        "Clean query key missing from disk cache."
    )

    # Test 2: Clean key cache hit with audit logging
    print("\nTest 2: Wikipedia Disk Cache Hit with Audit Logging...")
    cached_docs = retriever.retrieve(test_claim)
    assert cached_docs == wiki_docs, "Cached docs do not match live query."
    print("  ✓ Cache hit confirmed; retrieved identical passages from disk.")

    summary = retriever.get_audit_summary()
    print("  ✓ Retriever Audit Summary: " + str(summary))
    assert summary["cache_hits"] >= 1, "Cache hit was not recorded."

    # Test 3: Formatting toggle check (prepend_title=False in memory)
    print("\nTest 3: Formatting Toggle Check (prepend_title=False)...")
    no_title_retriever = LAQuerRetriever(
        top_k=2,
        prepend_title=False,
        data_dir=retriever.data_dir,
        cache_dir=retriever.cache_dir,
    )
    clean_docs = no_title_retriever.retrieve(test_claim)
    assert not clean_docs[0].startswith("[Title:"), (
        "Passage should have title stripped in memory."
    )
    print("  ✓ Memory-level title stripping confirmed: " + clean_docs[0][:60])

    # Test 4: LFQA corpus retrieval
    print("\nTest 4: LFQA Benchmark Retrieval...")
    lfqa_cache = retriever._load_lfqa_data()
    sample_lfqa_key = next(iter(lfqa_cache.keys()))
    lfqa_docs = retriever.retrieve(sample_lfqa_key, corpus="LFQA")
    assert len(lfqa_docs) > 0, "LFQA lookup failed for valid key."
    print("  ✓ LFQA documents retrieved: " + str(len(lfqa_docs)))

    # Test 5: ASQA corpus retrieval
    print("\nTest 5: ASQA Benchmark Retrieval...")
    asqa_cache = retriever._load_asqa_data()
    sample_asqa_key = next(iter(asqa_cache.keys()))
    asqa_docs = retriever.retrieve(sample_asqa_key, corpus="ASQA")
    assert len(asqa_docs) > 0, "ASQA lookup failed for valid key."
    print("  ✓ ASQA documents retrieved: " + str(len(asqa_docs)))

    print("\n✓ Unit test passed for LAQuerRetriever!\n")