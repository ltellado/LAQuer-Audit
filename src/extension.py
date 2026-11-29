"""
LAQuer Extension Experiment Orchestrator.

Encapsulates dataset iteration, checkpoint management, post-hoc closed-book
attribution auditing against live Wikipedia, and diagnostic three-way error
taxonomy classification across the 50 ASQA benchmark instances.
"""

import os
import sys
import time
import json
import logging
import argparse
import re

from bootstrap import LAQuerBootstrap
from dataset import LAQuerDataset
from generator import LAQuerGenerator
from decomposer import LAQuerDecomposer
from localizer import LAQuerLocalizer
from verifier import LAQuerVerifier
from retriever import LAQuerRetriever
from pipeline import LAQuerPipeline


class LAQuerExtension:
    """
    Manages batch execution and evaluation metrics for ASQA post-hoc audit.
    """

    TEMPORAL_PATTERNS = [
        r"\b(19\d\d|20\d\d)\b",
        r"\b(currently|presently|as of|now|recent|recently)\b",
        r"\b(former|formerly|past|prior|earlier)\b",
    ]

    def __init__(
        self,
        samples=None,
        output_dir="results",
        checkpoint_file="asqa_checkpoint.jsonl",
        summary_file="asqa_summary.json",
        force_restart=False,
    ):
        """
        Initialize extension experiment runner.

        Params:
            samples (int, optional): Number of samples to evaluate.
                If None, < 1, or exceeds available records, runs all.
            output_dir (str): Directory where evaluation artifacts are stored.
                Defaults to 'results'.
            checkpoint_file (str): Filename for incremental JSONL checkpoints.
                Defaults to 'asqa_checkpoint.jsonl'.
            summary_file (str): Filename for final aggregated JSON metrics.
                Defaults to 'asqa_summary.json'.
            force_restart (bool): If True, ignores existing checkpoints.
                Defaults to False.
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.INFO)

        # Ensure handler is attached even in Jupyter/Colab environments
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # Prevent duplicate log messages if root logger is ever configured
        self.logger.propagate = False

        self.samples = samples
        self.force_restart = force_restart

        repo_root = LAQuerBootstrap.get_repo_root()
        if not os.path.isabs(output_dir):
            self.output_dir = os.path.join(repo_root, output_dir)
        else:
            self.output_dir = output_dir

        self.checkpoint_path = os.path.join(self.output_dir, checkpoint_file)
        self.summary_path = os.path.join(self.output_dir, summary_file)

        LAQuerBootstrap.bootstrap_environment()
        self.device = LAQuerBootstrap.resolve_device()

        self.dataset_handler = LAQuerDataset()
        self.pipeline = LAQuerPipeline(
            generator=LAQuerGenerator(),
            decomposer=LAQuerDecomposer(),
            localizer=LAQuerLocalizer(),
            verifier=LAQuerVerifier(device=self.device),
            retriever=LAQuerRetriever(top_k=3, prepend_title=False),
        )

    def _load_completed_sample_ids(self):
        """
        Scan checkpoint file to resume interrupted runs safely.

        Output:
            set: Completed sample_id strings.
        """
        completed = set()
        if os.path.exists(self.checkpoint_path) and not self.force_restart:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rec = json.loads(line)
                            sid = rec.get("sample_id")
                            if sid:
                                completed.add(sid)
                        except Exception:
                            pass
        return completed

    def _has_temporal_marker(self, text):
        """
        Check if text contains temporal dates, years, or recency markers.

        Params:
            text (str): Candidate sentence or claim string.

        Output:
            bool: True if temporal patterns match, False otherwise.
        """
        if not text:
            return False
        lower_text = text.lower()
        for pat in self.TEMPORAL_PATTERNS:
            if re.search(pat, lower_text):
                return True
        return False

    def _classify_error(self, claim_text, gold_texts):
        """
        Classify unentailed claim into structured diagnostic error taxonomy.

        Category Definitions:
        1. 'retrieval_miss': Claim is entailed by annotated ASQA gold
           passages, but live Wikipedia search failed to surface supporting
           premise spans.
        2. 'temporal_drift': Claim or evidence exhibits temporal shift,
           version divergence, or frozen parametric cutoff dates.
        3. 'parametric_hallucination': Claim is unsupported by both retrieved
           sources and ground-truth reference evidence.

        Params:
            claim_text (str): Target atomic assertion string.
            gold_texts (list of str): Reference passages from ASQA benchmark.

        Output:
            str: Taxonomy failure label.
        """
        if gold_texts:
            gold_context = " ".join(gold_texts)
            loc_res = self.pipeline.localizer.localize(
                [gold_context], claim_text
            )
            premise = " ".join(loc_res.get("spans", []))

            if premise:
                ver_res = self.pipeline.verifier.verify(premise, claim_text)
                if ver_res.get("is_entailed"):
                    return "retrieval_miss"

        if self._has_temporal_marker(claim_text):
            return "temporal_drift"

        return "parametric_hallucination"

    def _compute_summary(self, records, total_time):
        """
        Aggregate macro and micro metrics including error taxonomy breakdown.

        Params:
            records (list of dict): List of evaluated instance dicts.
            total_time (float): Total elapsed seconds.

        Output:
            dict: Summary metrics.
        """
        total_inst = len(records)
        all_claims = []
        for r in records:
            all_claims.extend(r.get("claims", []))

        total_claims = len(all_claims)
        if total_claims == 0:
            return {
                "total_instances": total_inst,
                "total_claims": 0,
                "runtime_seconds": total_time,
            }

        micro_ent = sum(1 for c in all_claims if c.get("is_entailed"))
        micro_verb = sum(1 for c in all_claims if c.get("all_verbatim"))
        comp_ratios = [
            c.get("compression_ratio", 0.0)
            for c in all_claims
            if c.get("compression_ratio") is not None
        ]
        avg_comp = sum(comp_ratios) / len(comp_ratios) if comp_ratios else 0.0

        taxonomy_counts = {
            "attributed": micro_ent,
            "retrieval_miss": 0,
            "temporal_drift": 0,
            "parametric_hallucination": 0,
        }

        for c in all_claims:
            tax_label = c.get("taxonomy_label")
            if tax_label in taxonomy_counts and not c.get("is_entailed"):
                taxonomy_counts[tax_label] += 1

        unsupported_total = total_claims - micro_ent
        taxonomy_rates = {}
        for k, count in taxonomy_counts.items():
            if k == "attributed":
                taxonomy_rates[k] = round(count / total_claims, 4)
            else:
                taxonomy_rates[k] = (
                    round(count / unsupported_total, 4)
                    if unsupported_total > 0
                    else 0.0
                )

        macro_ent = sum(
            r.get("entailment_rate", 0.0) for r in records
        ) / total_inst

        return {
            "total_instances": total_inst,
            "total_claims": total_claims,
            "runtime_seconds": total_time,
            "micro_metrics": {
                "attribution_rate": round(micro_ent / total_claims, 4),
                "verbatim_rate": round(micro_verb / total_claims, 4),
                "avg_compression": round(avg_comp, 4),
            },
            "macro_metrics": {
                "mean_instance_attribution": round(macro_ent, 4),
            },
            "error_taxonomy": {
                "counts": taxonomy_counts,
                "proportions_of_unsupported": {
                    "retrieval_miss": taxonomy_rates["retrieval_miss"],
                    "temporal_drift": taxonomy_rates["temporal_drift"],
                    "parametric_hallucination": (
                        taxonomy_rates["parametric_hallucination"]
                    ),
                },
            },
        }

    def run(self):
        """
        Execute the post-hoc closed-book audit loop over the ASQA dataset.

        Output:
            dict: Aggregated summary metrics.
        """
        records = self.dataset_handler.prepare_asqa()
        total_available = len(records)

        if (
            self.samples is None
            or self.samples < 1
            or self.samples > total_available
        ):
            target_count = total_available
        else:
            target_count = self.samples

        records = records[:target_count]
        self.logger.info(
            "Evaluating %d of %d ASQA instances on device: %s.",
            len(records),
            total_available,
            self.device,
        )

        os.makedirs(self.output_dir, exist_ok=True)
        completed_ids = self._load_completed_sample_ids()

        completed_records = []
        if os.path.exists(self.checkpoint_path) and not self.force_restart:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        completed_records.append(json.loads(line))

        start_time = time.time()
        for idx, item in enumerate(records):
            sample_id = item.get("sample_id", f"asqa_dev_{idx}")
            if sample_id in completed_ids:
                continue

            q_text = item.get("question", "")
            gold_items = item.get("gold_docs", [])
            gold_texts = [
                d.get("text", "").strip()
                for d in gold_items
                if d.get("text", "").strip()
            ]

            self.logger.info(
                "Running [%d/%d] Sample ID: %s",
                idx + 1,
                len(records),
                sample_id,
            )
            inst_start = time.time()

            try:
                res = self.pipeline.run_posthoc_pipeline(
                    query=q_text,
                    corpus="Wikipedia",
                )
                res["sample_id"] = sample_id
                res["elapsed_seconds"] = round(time.time() - inst_start, 2)

                # Classify error taxonomy for each audited claim
                for c in res.get("claims", []):
                    if c.get("is_entailed"):
                        c["taxonomy_label"] = "attributed"
                    else:
                        c["taxonomy_label"] = self._classify_error(
                            c.get("target_claim", ""), gold_texts
                        )

                with open(self.checkpoint_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")

                completed_records.append(res)
                completed_ids.add(sample_id)

                self.logger.info(
                    "Completed %s (%d claims, attribution=%.1f%%) in %.2fs",
                    sample_id,
                    res["num_claims_evaluated"],
                    res["entailment_rate"],
                    res["elapsed_seconds"],
                )

            except Exception as e:
                self.logger.error(
                    "Failed on %s: %s", sample_id, str(e), exc_info=True
                )

        total_time = round(time.time() - start_time, 2)
        summary = self._compute_summary(completed_records, total_time)

        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        self.logger.info("Saved final summary to %s", self.summary_path)
        self.logger.info(
            "Attribution Rate: %.2f%% | Verbatim: %.2f%% | Compression: %.2f%%",
            summary["micro_metrics"]["attribution_rate"] * 100,
            summary["micro_metrics"]["verbatim_rate"] * 100,
            summary["micro_metrics"]["avg_compression"],
        )
        tax_counts = summary["error_taxonomy"]["counts"]
        self.logger.info(
            "Taxonomy Counts -> Attributed: %d | Miss: %d | Drift: %d | Halluc: %d",
            tax_counts["attributed"],
            tax_counts["retrieval_miss"],
            tax_counts["temporal_drift"],
            tax_counts["parametric_hallucination"],
        )

        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LAQuer ASQA Extension Runner"
    )
    parser.add_argument(
        "--samples",
        "-s",
        type=int,
        default=None,
        help="Number of samples to run (default: all available).",
    )
    parser.add_argument(
        "--force-restart",
        action="store_true",
        help="Ignore checkpoint and start from scratch.",
    )
    args = parser.parse_args()

    runner = LAQuerExtension(
        samples=args.samples,
        force_restart=args.force_restart,
    )
    runner.run()