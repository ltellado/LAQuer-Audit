"""
Post-Hoc Attribution Extension Runner for Closed-Book Generation (ASQA).

This module drives the experimental extension evaluating LAQuer on
closed-book generations over the ASQA dataset:

1. Loads the 50 ASQA evaluation instances via LAQuerDataset.
2. For each query, generates an ungrounded response using parametric memory
   via LAQuerGenerator (closed-book setting).
3. Decomposes the ungrounded draft into atomic sub-claims.
4. Dynamically retrieves relevant Wikipedia passages for each claim via
   the resilient LAQuerRetriever.
5. Localizes exact supporting spans and verifies entailment using
   LAQuerVerifier with decoupled bracketed title framing.
6. Employs a multi-stage taxonomy classifier to categorize non-entailed
   claims into:
     - Retrieval Miss: Query keywords absent from retrieved passages.
     - Temporal Drift: Numerical or temporal tokens mismatch between claim
       and evidence.
     - Parametric Hallucination: Verifier predicts contradiction or
       unsupported assertion.
7. Logs comprehensive telemetry including cache hit rates and rate-limiting
   resilience metrics.
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from bootstrap import LAQuerBootstrap
from dataset import LAQuerDataset
from generator import LAQuerGenerator
from decomposer import LAQuerDecomposer
from localizer import LAQuerLocalizer
from verifier import LAQuerVerifier
from retriever import LAQuerRetriever
from pipeline import LAQuerPipeline


class LAQuerExtensionRunner:
    """
    Orchestrates the post-hoc attribution extension benchmark over ASQA.
    """

    def __init__(
        self,
        output_dir=None,
        data_dir=None,
        cache_dir=None,
        checkpoint_file=None,
        max_claims=10,
        request_delay=0.8,
        max_retries=3,
    ):
        """
        Initialize the extension benchmark runner.

        Params:
            output_dir (str, optional): Target output directory.
            data_dir (str, optional): Target data directory.
            cache_dir (str, optional): Target cache directory.
            checkpoint_file (str, optional): Filename for checkpoint JSONL.
            max_claims (int): Max atomic claims per query. Defaults to 10.
            request_delay (float): Delay in seconds between outbound API
                calls. Defaults to 0.8.
            max_retries (int): Maximum retry attempts for throttled HTTP
                requests. Defaults to 3.
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        self.root_dir = LAQuerBootstrap.get_repo_root()
        self.output_dir = output_dir or os.path.join(
            self.root_dir, "results"
        )
        self.data_dir = data_dir or os.path.join(self.root_dir, "data")
        self.cache_dir = cache_dir or os.path.join(self.root_dir, "cache")
        self.max_claims = max_claims

        os.makedirs(self.output_dir, exist_ok=True)
        self.checkpoint_path = os.path.join(
            self.output_dir,
            checkpoint_file or "asqa_extension.jsonl",
        )

        self.dataset_manager = LAQuerDataset(data_dir=self.data_dir)

        # Initialize modular pipeline components
        api_key = LAQuerBootstrap.get_openai_api_key()
        self.generator = LAQuerGenerator(api_key=api_key)
        self.decomposer = LAQuerDecomposer(api_key=api_key)
        self.localizer = LAQuerLocalizer(api_key=api_key)
        self.verifier = LAQuerVerifier()

        # Resilient retriever configured with disk caching and retry logic
        self.retriever = LAQuerRetriever(
            top_k=3,
            prepend_title=True,
            data_dir=self.data_dir,
            cache_dir=self.cache_dir,
            request_delay=request_delay,
            max_retries=max_retries,
        )

        self.pipeline = LAQuerPipeline(
            generator=self.generator,
            decomposer=self.decomposer,
            retriever=self.retriever,
            localizer=self.localizer,
            verifier=self.verifier,
            api_key=api_key,
        )

    def classify_failure_taxonomy(self, claim_data):
        """
        Classify non-entailed claims into failure taxonomy categories:
        1. Retrieval Miss: Claim keywords absent from retrieved texts.
        2. Temporal Drift: Date/year tokens conflict between claim and text.
        3. Parametric Hallucination: Verifier confirms contradiction.

        Params:
            claim_data (dict): Single audited claim dictionary.

        Output:
            str: Taxonomy category label.
        """
        if claim_data.get("is_entailed", False):
            return "SUPPORTED"

        target_claim = claim_data.get("target_claim", "")
        retrieved_sources = claim_data.get("retrieved_sources", [])
        predicted_label = claim_data.get("predicted_label", "neutral")

        # 1. Retrieval Miss Check
        combined_sources = " ".join(retrieved_sources).lower()
        if not combined_sources.strip():
            return "RETRIEVAL_MISS"

        words = re.findall(r"\b[A-Za-z0-9]{4,}\b", target_claim)
        content_words = [
            w.lower()
            for w in words
            if w.lower()
            not in {
                "that", "this", "with", "from", "were", "been", "have",
                "which", "also", "after", "before", "their", "there",
            }
        ]

        if content_words:
            matched = sum(1 for w in content_words if w in combined_sources)
            match_ratio = matched / len(content_words)
            if match_ratio < 0.30:
                return "RETRIEVAL_MISS"

        # 2. Temporal Drift Check
        claim_years = set(re.findall(r"\b(19\d\d|20\d\d)\b", target_claim))
        source_years = set(
            re.findall(r"\b(19\d\d|20\d\d)\b", combined_sources)
        )
        if claim_years and source_years:
            if not claim_years.intersection(source_years):
                return "TEMPORAL_DRIFT"

        # 3. Parametric Hallucination Check
        if predicted_label == "contradiction":
            return "PARAMETRIC_HALLUCINATION"

        return "PARAMETRIC_HALLUCINATION"

    def run_benchmark(self, limit=None, restart=False):
        """
        Execute the full ASQA post-hoc attribution extension benchmark.

        Params:
            limit (int, optional): Cap on number of instances to evaluate.
            restart (bool): If True, ignores existing checkpoints and runs
                all samples from scratch. Defaults to False.

        Output:
            dict: Summary metrics dictionary for the benchmark.
        """
        asqa_samples = self.dataset_manager.load_asqa()
        if limit:
            asqa_samples = asqa_samples[:limit]

        completed_sample_ids = set()
        if not restart and os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            completed_sample_ids.add(rec.get("sample_id"))
                self.logger.info(
                    "Resuming benchmark from checkpoint: %d already "
                    "completed.",
                    len(completed_sample_ids),
                )
            except Exception as e:
                self.logger.warning("Could not read checkpoint file: %s", e)
        elif restart and os.path.exists(self.checkpoint_path):
            self.logger.info(
                "Restart flag set. Truncating checkpoint file at %s",
                self.checkpoint_path,
            )
            with open(self.checkpoint_path, "w", encoding="utf-8"):
                pass

        total_samples = len(asqa_samples)
        self.logger.info(
            "Starting ASQA Extension Benchmark (%d total samples)...",
            total_samples,
        )

        all_audited_claims = []
        taxonomy_counts = {
            "SUPPORTED": 0,
            "RETRIEVAL_MISS": 0,
            "TEMPORAL_DRIFT": 0,
            "PARAMETRIC_HALLUCINATION": 0,
        }

        for idx, item in enumerate(asqa_samples, 1):
            sample_id = item.get("sample_id", f"asqa_{idx}")
            question = item.get("question", "")

            if sample_id in completed_sample_ids:
                continue

            self.logger.info(
                "[%d/%d] Evaluating Sample ID: %s | Question: '%s'",
                idx,
                total_samples,
                sample_id,
                question[:60],
            )

            start_t = time.time()
            result = self.pipeline.run_posthoc_pipeline(
                query=question,
                corpus="Wikipedia",
                max_claims=self.max_claims,
            )
            elapsed = time.time() - start_t

            # Augment claims with taxonomy categorization
            claims = result.get("claims", [])
            for c in claims:
                cat = self.classify_failure_taxonomy(c)
                c["taxonomy_category"] = cat
                taxonomy_counts[cat] = taxonomy_counts.get(cat, 0) + 1
                all_audited_claims.append(c)

            # Persist checkpoint line to disk immediately
            checkpoint_record = {
                "sample_id": sample_id,
                "question": question,
                "response": result.get("response", ""),
                "num_claims": len(claims),
                "entailment_rate": result.get("entailment_rate", 0.0),
                "claims": claims,
                "elapsed_seconds": round(elapsed, 2),
                "retriever_audit": result.get("retriever_audit", {}),
            }

            with open(self.checkpoint_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(checkpoint_record) + "\n")

            # Report live progress telemetry
            audit = self.retriever.get_audit_summary()
            self.logger.info(
                "Completed %s in %.2fs | Claims: %d | "
                "Entailment: %.1f%% | Cache Hits: %d/%d (%.1f%%)",
                sample_id,
                elapsed,
                len(claims),
                result.get("entailment_rate", 0.0),
                audit.get("cache_hits", 0),
                audit.get("total_queries", 0),
                audit.get("cache_hit_rate_pct", 0.0),
            )

        # Compute aggregate final metrics
        total_claims = len(all_audited_claims)
        supported_claims = taxonomy_counts.get("SUPPORTED", 0)
        overall_entailment = (
            (supported_claims / total_claims * 100.0)
            if total_claims > 0
            else 0.0
        )

        verbatim_claims = sum(
            1 for c in all_audited_claims if c.get("all_verbatim", False)
        )
        overall_verbatim = (
            (verbatim_claims / total_claims * 100.0)
            if total_claims > 0
            else 0.0
        )

        final_audit = self.retriever.get_audit_summary()

        summary_metrics = {
            "total_samples_evaluated": total_samples,
            "total_claims_audited": total_claims,
            "overall_entailment_rate": round(overall_entailment, 2),
            "overall_verbatim_rate": round(overall_verbatim, 2),
            "taxonomy_distribution": taxonomy_counts,
            "retriever_audit_summary": final_audit,
        }

        # Save benchmark summary JSON
        summary_path = os.path.join(
            self.output_dir, "asqa_extension_summary.json"
        )
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_metrics, f, indent=2)

        self._print_summary_banner(summary_metrics)
        return summary_metrics

    def _print_summary_banner(self, metrics):
        """
        Print formatted ASCII results banner to stdout.

        Params:
            metrics (dict): Final summary metrics.
        """
        print("\n" + "=" * 70)
        print("         ASQA POST-HOC ATTRIBUTION EXTENSION BENCHMARK")
        print("=" * 70)
        print(
            f" Total Samples Evaluated:      "
            f"{metrics['total_samples_evaluated']}"
        )
        print(
            f" Total Atomic Claims Audited:  "
            f"{metrics['total_claims_audited']}"
        )
        print(
            f" Overall Entailment Rate:      "
            f"{metrics['overall_entailment_rate']}%"
        )
        print(
            f" Overall Verbatim Match Rate:  "
            f"{metrics['overall_verbatim_rate']}%"
        )
        print("-" * 70)
        print(" Failure Taxonomy Distribution:")
        tax = metrics["taxonomy_distribution"]
        total = max(metrics["total_claims_audited"], 1)
        for cat, cnt in tax.items():
            pct = round((cnt / total) * 100, 2)
            print(f"   - {cat:<26}: {cnt:>4} ({pct:>5.1f}%)")
        print("-" * 70)
        print(" Retriever & Cache Audit Telemetry:")
        audit = metrics["retriever_audit_summary"]
        print(
            f"   - Total Queries Executed:   "
            f"{audit.get('total_queries', 0)}"
        )
        print(
            f"   - Disk Cache Hits:          "
            f"{audit.get('cache_hits', 0)}"
        )
        print(
            f"   - Live HTTP Searches:       "
            f"{audit.get('live_http_requests', 0)}"
        )
        print(
            f"   - Cache Hit Rate:           "
            f"{audit.get('cache_hit_rate_pct', 0.0)}%"
        )
        print(
            f"   - Rate-Limit 429 Retries:   "
            f"{audit.get('rate_limit_retries', 0)}"
        )
        print("=" * 70 + "\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run ASQA Post-Hoc Attribution Extension Benchmark."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of evaluation samples.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore existing checkpoints and restart benchmark from scratch.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.8,
        help="Politeness delay between Wikipedia API calls.",
    )

    args = parser.parse_args()

    # 1. Bootstrap environment
    LAQuerBootstrap.bootstrap_environment()

    # 2. Run benchmark
    runner = LAQuerExtensionRunner(
        request_delay=args.delay,
        checkpoint_file="asqa_extension.jsonl",
    )
    runner.run_benchmark(limit=args.limit, restart=args.restart)