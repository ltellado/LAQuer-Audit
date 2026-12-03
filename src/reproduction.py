"""
LAQuer Reproduction Experiment Runner for Content-Grounded Generation (LFQA).

This module drives the reproduction benchmark evaluating LAQuer on
content-grounded long-form question answering over the LFQA dataset:

1. Loads the 45 LFQA evaluation test instances via LAQuerDataset.
2. For each query, passes the question and candidate source passages
   to LAQuerPipeline in grounded reproduction mode.
3. Decomposes the grounded response into fine-grained atomic claims.
4. Localizes exact supporting spans from source passages and verifies
   NLI entailment using LAQuerVerifier.
5. Manages incremental JSONL checkpointing with support for graceful
   resumption or fresh restarts.
6. Computes and logs macro- and micro-level metrics for entailment,
   verbatim match fidelity, and character compression ratio.
"""

import argparse
import json
import logging
import os
import sys
import time
from bootstrap import LAQuerBootstrap
from dataset import LAQuerDataset
from generator import LAQuerGenerator
from decomposer import LAQuerDecomposer
from localizer import LAQuerLocalizer
from verifier import LAQuerVerifier
from pipeline import LAQuerPipeline


class LAQuerReproduction:
    """
    Manages batch execution and evaluation metrics for LFQA reproduction.
    """

    def __init__(
        self,
        output_dir=None,
        data_dir=None,
        checkpoint_file=None,
        summary_file=None,
        max_claims=10,
    ):
        """
        Initialize reproduction experiment runner.

        Params:
            output_dir (str, optional): Target output directory.
                Defaults to 'results'.
            data_dir (str, optional): Target data directory. If None,
                auto-discovered via LAQuerBootstrap.
            checkpoint_file (str, optional): Filename for incremental JSONL
                checkpoints. Defaults to 'lfqa_checkpoint.jsonl'.
            summary_file (str, optional): Filename for final aggregated
                JSON metrics. Defaults to 'lfqa_summary.json'.
            max_claims (int): Max atomic claims per query. Defaults to 10.
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        self.root_dir = LAQuerBootstrap.get_repo_root()
        self.output_dir = output_dir or os.path.join(
            self.root_dir, "results"
        )
        self.data_dir = data_dir or os.path.join(self.root_dir, "data")
        self.max_claims = max_claims

        os.makedirs(self.output_dir, exist_ok=True)
        self.checkpoint_path = os.path.join(
            self.output_dir,
            checkpoint_file or "lfqa_checkpoint.jsonl",
        )
        self.summary_path = os.path.join(
            self.output_dir,
            summary_file or "lfqa_summary.json",
        )

        LAQuerBootstrap.bootstrap_environment()
        self.device = LAQuerBootstrap().resolve_device()

        self.dataset_manager = LAQuerDataset(data_dir=self.data_dir)

        # Initialize modular pipeline components
        api_key = LAQuerBootstrap.get_openai_api_key()
        self.generator = LAQuerGenerator(api_key=api_key)
        self.decomposer = LAQuerDecomposer(api_key=api_key)
        self.localizer = LAQuerLocalizer(api_key=api_key)
        self.verifier = LAQuerVerifier(device=self.device)

        self.pipeline = LAQuerPipeline(
            generator=self.generator,
            decomposer=self.decomposer,
            localizer=self.localizer,
            verifier=self.verifier,
            api_key=api_key,
        )

    def _load_completed_query_ids(self):
        """
        Scan checkpoint file to resume interrupted runs safely.

        Output:
            set: Completed query_id strings.
        """
        completed = set()
        if os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rec = json.loads(line)
                            qid = rec.get("query_id")
                            if qid:
                                completed.add(qid)
            except Exception as e:
                self.logger.warning("Could not read checkpoint file: %s", e)
        return completed

    def _compute_summary(self, records, total_time):
        """
        Aggregate macro and micro metrics across all evaluated instances.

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
                "total_instances_evaluated": total_inst,
                "total_claims_audited": 0,
                "runtime_seconds": total_time,
                "micro_metrics": {
                    "entailment_accuracy": 0.0,
                    "verbatim_rate": 0.0,
                    "avg_compression": 0.0,
                },
                "macro_metrics": {
                    "mean_instance_entailment": 0.0,
                    "mean_instance_verbatim": 0.0,
                    "mean_instance_compression": 0.0,
                },
            }

        micro_ent = sum(1 for c in all_claims if c.get("is_entailed"))
        micro_verb = sum(1 for c in all_claims if c.get("all_verbatim"))
        comp_ratios = [
            c.get("compression_ratio", 0.0)
            for c in all_claims
            if c.get("compression_ratio") is not None
        ]
        avg_comp = (
            sum(comp_ratios) / len(comp_ratios) if comp_ratios else 0.0
        )

        macro_ent = (
            sum(r.get("entailment_rate", 0.0) for r in records) / total_inst
        )
        macro_verb = (
            sum(r.get("verbatim_match_rate", 0.0) for r in records)
            / total_inst
        )
        macro_comp = (
            sum(r.get("mean_compression_ratio", 0.0) for r in records)
            / total_inst
        )

        return {
            "total_instances_evaluated": total_inst,
            "total_claims_audited": total_claims,
            "runtime_seconds": total_time,
            "micro_metrics": {
                "entailment_accuracy": round(
                    (micro_ent / total_claims) * 100.0, 2
                ),
                "verbatim_rate": round(
                    (micro_verb / total_claims) * 100.0, 2
                ),
                "avg_compression": round(avg_comp, 2),
            },
            "macro_metrics": {
                "mean_instance_entailment": round(macro_ent, 2),
                "mean_instance_verbatim": round(macro_verb, 2),
                "mean_instance_compression": round(macro_comp, 2),
            },
        }

    def run_benchmark(self, limit=None, restart=False):
        """
        Execute the reproduction batch loop over the LFQA dataset.

        Params:
            limit (int, optional): Cap on number of instances to evaluate.
            restart (bool): If True, ignores existing checkpoints and runs
                all samples from scratch. Defaults to False.

        Output:
            dict: Aggregated summary metrics.
        """
        records = self.dataset_manager.prepare_lfqa()
        total_available = len(records)

        if limit and 1 <= limit <= total_available:
            records = records[:limit]

        completed_ids = set()
        if not restart and os.path.exists(self.checkpoint_path):
            completed_ids = self._load_completed_query_ids()
            self.logger.info(
                "Resuming benchmark from checkpoint: %d already completed.",
                len(completed_ids),
            )
        elif restart and os.path.exists(self.checkpoint_path):
            self.logger.info(
                "Restart flag set. Truncating checkpoint file at %s",
                self.checkpoint_path,
            )
            with open(self.checkpoint_path, "w", encoding="utf-8"):
                pass

        total_samples = len(records)
        self.logger.info(
            "Starting LFQA Grounded Benchmark (%d total samples) on "
            "device: %s...",
            total_samples,
            self.device,
        )

        completed_records = []
        if not restart and os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            completed_records.append(json.loads(line))
            except Exception as e:
                self.logger.warning("Could not read previous records: %s", e)

        start_time = time.time()
        for idx, item in enumerate(records, 1):
            query_id = item.get("query_id", f"lfqa_{idx}")
            if query_id in completed_ids:
                continue

            q_text = item.get("question") or item.get("query", "")
            doc_items = item.get("docs", [])
            source_texts = [
                d.get("text", "").strip()
                for d in doc_items
                if d.get("text", "").strip()
            ]

            self.logger.info(
                "[%d/%d] Evaluating Query ID: %s | Question: '%s'",
                idx,
                total_samples,
                query_id,
                q_text[:60],
            )
            inst_start = time.time()

            try:
                res = self.pipeline.run_grounded_pipeline(
                    query=q_text,
                    source_texts=source_texts,
                    max_claims=self.max_claims,
                )
                res["query_id"] = query_id
                res["elapsed_seconds"] = round(time.time() - inst_start, 2)

                with open(self.checkpoint_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")

                completed_records.append(res)
                completed_ids.add(query_id)

                self.logger.info(
                    "Completed %s (%d claims, entail=%.1f%%, "
                    "verbatim=%.1f%%, comp=%.1f%%) in %.2fs",
                    query_id,
                    res["num_claims_evaluated"],
                    res["entailment_rate"],
                    res["verbatim_match_rate"],
                    res["mean_compression_ratio"],
                    res["elapsed_seconds"],
                )

            except Exception as e:
                self.logger.error(
                    "Failed on %s: %s", query_id, str(e), exc_info=True
                )

        total_time = round(time.time() - start_time, 2)
        summary = self._compute_summary(completed_records, total_time)

        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        self._print_summary_banner(summary)
        return summary

    def _print_summary_banner(self, metrics):
        """
        Print formatted ASCII results banner to stdout.

        Params:
            metrics (dict): Final summary metrics.
        """
        micro = metrics.get("micro_metrics", {})
        macro = metrics.get("macro_metrics", {})

        print("\n" + "=" * 70)
        print("       LFQA GROUNDED ATTRIBUTION REPRODUCTION BENCHMARK")
        print("=" * 70)
        print(
            f" Total Samples Evaluated:      "
            f"{metrics.get('total_instances_evaluated', 0)}"
        )
        print(
            f" Total Atomic Claims Audited:  "
            f"{metrics.get('total_claims_audited', 0)}"
        )
        print(
            f" Total Runtime Seconds:        "
            f"{metrics.get('runtime_seconds', 0.0)}s"
        )
        print("-" * 70)
        print(" Micro Metrics (Claim-Level Aggregate):")
        print(
            f"   - Claim Entailment Accuracy: {micro.get('entailment_accuracy', 0.0)}%"
        )
        print(
            f"   - Claim Verbatim Match Rate: {micro.get('verbatim_rate', 0.0)}%"
        )
        print(
            f"   - Avg Compression Ratio:     {micro.get('avg_compression', 0.0)}%"
        )
        print("-" * 70)
        print(" Macro Metrics (Instance-Level Average):")
        print(
            f"   - Mean Instance Entailment:  {macro.get('mean_instance_entailment', 0.0)}%"
        )
        print(
            f"   - Mean Instance Verbatim:    {macro.get('mean_instance_verbatim', 0.0)}%"
        )
        print(
            f"   - Mean Instance Compression: {macro.get('mean_instance_compression', 0.0)}%"
        )
        print("=" * 70 + "\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run LFQA Content-Grounded Reproduction Benchmark."
    )
    parser.add_argument(
        "--limit",
        "-q",
        "--queries",
        type=int,
        default=None,
        help="Limit number of evaluation queries.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore existing checkpoints and restart benchmark from scratch.",
    )

    args = parser.parse_args()

    # 1. Bootstrap environment
    LAQuerBootstrap.bootstrap_environment()

    # 2. Run benchmark
    runner = LAQuerReproduction()
    runner.run_benchmark(limit=args.limit, restart=args.restart)