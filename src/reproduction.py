"""
LAQuer Reproduction Experiment Orchestrator.

Encapsulates dataset iteration, checkpoint management, and metric
aggregation across the LFQA benchmark instances.
"""

import os
import sys
import time
import json
import logging
import argparse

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
        queries=None,
        output_dir="results",
        checkpoint_file="lfqa_checkpoint.jsonl",
        summary_file="lfqa_summary.json",
        force_restart=False,
    ):
        """
        Initialize reproduction experiment runner.

        Params:
            queries (int, optional): Number of queries to evaluate.
                If None, < 1, or exceeds available records, runs all.
            output_dir (str): Directory where evaluation artifacts are stored.
                Defaults to 'results'.
            checkpoint_file (str): Filename for incremental JSONL checkpoints.
                Defaults to 'lfqa_checkpoint.jsonl'.
            summary_file (str): Filename for final aggregated JSON metrics.
                Defaults to 'lfqa_summary.json'.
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

        self.queries = queries
        self.force_restart = force_restart

        repo_root = LAQuerBootstrap.get_repo_root()
        if not os.path.isabs(output_dir):
            self.output_dir = os.path.join(repo_root, output_dir)
        else:
            self.output_dir = output_dir

        self.checkpoint_path = os.path.join(self.output_dir, checkpoint_file)
        self.summary_path = os.path.join(self.output_dir, summary_file)

        LAQuerBootstrap.bootstrap_environment()
        self.device = LAQuerBootstrap().resolve_device()

        self.dataset_handler = LAQuerDataset()
        self.pipeline = LAQuerPipeline(
            generator=LAQuerGenerator(),
            decomposer=LAQuerDecomposer(),
            localizer=LAQuerLocalizer(),
            verifier=LAQuerVerifier(device=self.device),
        )

    def _load_completed_query_ids(self):
        """
        Scan checkpoint file to resume interrupted runs safely.

        Output:
            set: Completed query_id strings.
        """
        completed = set()
        if os.path.exists(self.checkpoint_path) and not self.force_restart:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rec = json.loads(line)
                            qid = rec.get("query_id")
                            if qid:
                                completed.add(qid)
                        except Exception:
                            pass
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

        macro_ent = sum(
            r.get("entailment_rate", 0.0) for r in records
        ) / total_inst
        macro_verb = sum(
            r.get("verbatim_match_rate", 0.0) for r in records
        ) / total_inst

        return {
            "total_instances": total_inst,
            "total_claims": total_claims,
            "runtime_seconds": total_time,
            "micro_metrics": {
                "entailment_accuracy": round(micro_ent / total_claims, 4),
                "verbatim_rate": round(micro_verb / total_claims, 4),
                "avg_compression": round(avg_comp, 4),
            },
            "macro_metrics": {
                "mean_instance_entailment": round(macro_ent, 4),
                "mean_instance_verbatim": round(macro_verb, 4),
            },
        }

    def run(self):
        """
        Execute the reproduction batch loop over the LFQA dataset.

        Output:
            dict: Aggregated summary metrics.
        """
        records = self.dataset_handler.prepare_lfqa()
        total_available = len(records)

        if (
            self.queries is None
            or self.queries < 1
            or self.queries > total_available
        ):
            target_count = total_available
        else:
            target_count = self.queries

        records = records[:target_count]
        self.logger.info(
            "Evaluating %d of %d LFQA instances on device: %s.",
            len(records),
            total_available,
            self.device,
        )

        os.makedirs(self.output_dir, exist_ok=True)
        completed_ids = self._load_completed_query_ids()

        completed_records = []
        if os.path.exists(self.checkpoint_path) and not self.force_restart:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        completed_records.append(json.loads(line))

        start_time = time.time()
        for idx, item in enumerate(records):
            query_id = item.get("query_id", f"lfqa_{idx}")
            if query_id in completed_ids:
                continue

            q_text = item.get("question", "")
            doc_items = item.get("docs", [])
            source_texts = [
                d.get("text", "").strip()
                for d in doc_items
                if d.get("text", "").strip()
            ]

            self.logger.info(
                "Running [%d/%d] Query ID: %s",
                idx + 1,
                len(records),
                query_id,
            )
            inst_start = time.time()

            try:
                res = self.pipeline.run_grounded_pipeline(
                    query=q_text,
                    source_texts=source_texts,
                )
                res["query_id"] = query_id
                res["elapsed_seconds"] = round(time.time() - inst_start, 2)

                with open(self.checkpoint_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")

                completed_records.append(res)
                completed_ids.add(query_id)

                self.logger.info(
                    "Completed %s (%d claims, entail=%.1f%%, comp=%.1f%%) in %.2fs",
                    query_id,
                    res["num_claims_evaluated"],
                    res["entailment_rate"],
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

        self.logger.info("Saved final summary to %s", self.summary_path)
        self.logger.info(
            "Micro Entailment: %.2f%% | Verbatim: %.2f%% | Comp: %.2f%%",
            summary["micro_metrics"]["entailment_accuracy"] * 100,
            summary["micro_metrics"]["verbatim_rate"] * 100,
            summary["micro_metrics"]["avg_compression"],
        )

        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LAQuer LFQA Reproduction Runner"
    )
    parser.add_argument(
        "--queries",
        "-q",
        type=int,
        default=None,
        help="Number of queries to run (default: all available).",
    )
    parser.add_argument(
        "--force-restart",
        action="store_true",
        help="Ignore checkpoint and start from scratch.",
    )
    args = parser.parse_args()

    runner = LAQuerReproduction(
        queries=args.queries,
        force_restart=args.force_restart,
    )
    runner.run()