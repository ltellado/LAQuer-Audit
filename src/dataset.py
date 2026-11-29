"""
Benchmark Dataset Preparation and Management Module.

This module provides data management utilities through the LAQuerDataset
class for both experimental settings of the project:

1. LFQA Benchmark (Reproduction):
   - Reads the 45 evaluation document sets from `LAQuer/data/LFQA/test.json`.
   - Streams queries from Liu et al. (2023) annotations.
   - Enriches and materializes `data/LFQA/test.json`.

2. ASQA Benchmark (Extension):
   - Loads the 50-sample evaluation subset from the Hugging Face ASQA
     dataset ('din0s/asqa', Stelmakh et al., EMNLP 2022) or ALCE split.
   - Materializes `data/ASQA/test.json` with ambiguous questions,
     disambiguated annotations, and gold Wikipedia reference articles.
"""

import json
import os
import sys
import urllib.request
from bootstrap import LAQuerBootstrap


class LAQuerDataset:
    """
    Manages benchmark datasets, schema enrichment, and disk caching.
    """

    LFQA_URL = (
        "https://raw.githubusercontent.com/nelson-liu/"
        "evaluating-verifiability-in-generative-search-engines/main/"
        "human_evaluation_annotations.jsonl"
    )

    ASQA_URL = (
        "https://raw.githubusercontent.com/princeton-nlp/ALCE/main/"
        "data/eval_data/asqa_eval_bm25.json"
    )

    def __init__(self, data_dir=None):
        """
        Initialize dataset manager with root and target data directories.

        Params:
            data_dir (str, optional): Target data directory path. If None,
                resolves to 'data' under the project root.
        """
        self.root_dir = LAQuerBootstrap.get_repo_root()
        self.data_dir = data_dir or os.path.join(self.root_dir, "data")
        self.upstream_lfqa_path = os.path.join(
            self.root_dir, "LAQuer", "data", "LFQA", "test.json"
        )
        self.lfqa_path = os.path.join(self.data_dir, "LFQA", "test.json")
        self.asqa_path = os.path.join(self.data_dir, "ASQA", "test.json")

    def _fetch_liu_query_map(self, target_ids):
        """
        Stream Liu et al. (2023) annotations and extract matching queries.

        Params:
            target_ids (set of str): Normalized query IDs to extract.

        Output:
            dict: Mapping from query_id to natural language query text.
        """
        query_map = {}
        headers = {"User-Agent": "LAQuerAuditResearch/1.0 (Contact: local)"}
        req = urllib.request.Request(self.LFQA_URL, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    qid = str(
                        item.get("query_id")
                        or item.get("id")
                        or item.get("example_id")
                        or ""
                    ).strip().lower()
                    qtext = item.get("query", "").strip()

                    if qid and qid in target_ids and qtext:
                        query_map[qid] = qtext
                        if len(query_map) == len(target_ids):
                            break
        except Exception as e:
            print(f"Warning: Could not stream Liu annotations: {e}")

        return query_map

    def prepare_lfqa(self, force=False):
        """
        Materialize enriched `data/LFQA/test.json` with queries and docs.

        Params:
            force (bool): If True, regenerates file even if present.
                Defaults to False.

        Output:
            list of dict: List of 45 enriched LFQA evaluation records.

        Raises:
            FileNotFoundError: If upstream LAQuer submodule data is missing.
        """
        if os.path.exists(self.lfqa_path) and not force:
            with open(self.lfqa_path, "r", encoding="utf-8") as f:
                return json.load(f)

        if not os.path.exists(self.upstream_lfqa_path):
            raise FileNotFoundError(
                f"Upstream LAQuer data not found at {self.upstream_lfqa_path}. "
                "Ensure submodules are initialized."
            )

        with open(self.upstream_lfqa_path, "r", encoding="utf-8") as f:
            upstream_raw = json.load(f)

        docs_section = upstream_raw.get("documents", {})

        target_ids = set()
        for qid_key in docs_section.keys():
            target_ids.add(str(qid_key).strip().lower())

        query_map = self._fetch_liu_query_map(target_ids)

        enriched_records = []
        for qid_key, url_dict in docs_section.items():
            norm_qid = str(qid_key).strip().lower()
            resolved_query = query_map.get(norm_qid, "")

            docs = []
            if isinstance(url_dict, dict):
                for url, text in url_dict.items():
                    docs.append(
                        {
                            "url": url,
                            "text": str(text).strip(),
                        }
                    )

            enriched_records.append(
                {
                    "query_id": str(qid_key).strip(),
                    "query": resolved_query,
                    "docs": docs,
                }
            )

        os.makedirs(os.path.dirname(self.lfqa_path), exist_ok=True)
        with open(self.lfqa_path, "w", encoding="utf-8") as f:
            json.dump(enriched_records, f, indent=2)

        return enriched_records

    def prepare_asqa(self, force=False, sample_size=50):
        """
        Materialize ASQA evaluation slice with complete reference passages.

        Extracts rich knowledge passages from annotated Wikipedia evidence
        rather than truncated 'No context provided' short-answer strings,
        guaranteeing valid premise context for NLI verifier evaluation and
        error taxonomy classification.

        Params:
            force (bool): If True, regenerates file even if present.
                Defaults to False.
            sample_size (int): Number of sequential instances to materialize.
                Defaults to 50.

        Output:
            list of dict: List of ASQA evaluation records.
        """
        if os.path.exists(self.asqa_path) and not force:
            with open(self.asqa_path, "r", encoding="utf-8") as f:
                return json.load(f)

        raw_items = []

        # 1. Primary route: Hugging Face din0s/asqa dev split
        try:
            from datasets import load_dataset

            hf_ds = load_dataset("din0s/asqa", split="dev")
            for i, item in enumerate(hf_ds):
                if i >= sample_size:
                    break
                raw_items.append(item)
        except Exception:
            raw_items = []

        # 2. Fallback route: Princeton ALCE repository benchmark file
        if not raw_items:
            import urllib.request

            url = (
                "https://raw.githubusercontent.com/princeton-nlp/ALCE/"
                "main/data/eval_data/asqa_eval_bm25.json"
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                alce_data = json.loads(resp.read().decode("utf-8"))
            raw_items = alce_data[:sample_size]

        formatted_records = []
        for i, item in enumerate(raw_items):
            q_text = (
                item.get("ambiguous_question")
                or item.get("question")
                or ""
            ).strip()

            gold_docs = []
            seen_texts = set()

            # Priority 1: Extract full knowledge passages from annotations
            for ann in item.get("annotations", []):
                for kn in ann.get("knowledge", []):
                    content = kn.get("content", "").strip()
                    if content and content != "No context provided":
                        if content not in seen_texts:
                            seen_texts.add(content)
                            gold_docs.append({"text": content})

            # Priority 2: Extract reference passages from ALCE docs
            if not gold_docs and "docs" in item:
                for doc in item.get("docs", [])[:5]:
                    doc_text = doc.get("text", "").strip()
                    if doc_text and doc_text not in seen_texts:
                        seen_texts.add(doc_text)
                        gold_docs.append({"text": doc_text})

            # Priority 3: Extract substantive qa_pairs contexts
            if not gold_docs:
                for qa in item.get("qa_pairs", []):
                    ctx = qa.get("context", "").strip()
                    if ctx and ctx != "No context provided":
                        if ctx not in seen_texts:
                            seen_texts.add(ctx)
                            gold_docs.append({"text": ctx})

            formatted_records.append(
                {
                    "sample_id": f"asqa_dev_{i}",
                    "question": q_text,
                    "gold_docs": gold_docs,
                    "num_gold_docs": len(gold_docs),
                }
            )

        os.makedirs(os.path.dirname(self.asqa_path), exist_ok=True)
        with open(self.asqa_path, "w", encoding="utf-8") as f:
            json.dump(formatted_records, f, indent=2)

        return formatted_records

    def load_lfqa(self):
        """
        Load enriched LFQA test instances, generating file if missing.

        Output:
            list of dict: Enriched LFQA evaluation records.
        """
        return self.prepare_lfqa(force=False)

    def load_asqa(self):
        """
        Load ASQA evaluation records, generating file if missing.

        Output:
            list of dict: ASQA evaluation records.
        """
        return self.prepare_asqa(sample_size=50, force=False)

    def prepare_all(self):
        """
        Bootstrap method to prepare and verify all benchmark datasets.

        Output:
            dict: Summary of prepared dataset sample counts and paths.
        """
        lfqa_data = self.prepare_lfqa(force=False)
        asqa_data = self.prepare_asqa(force=False, sample_size=50)

        return {
            "lfqa_count": len(lfqa_data),
            "asqa_count": len(asqa_data),
            "lfqa_path": self.lfqa_path,
            "asqa_path": self.asqa_path,
        }


if __name__ == "__main__":
    print("=== [Unit Test] LAQuerDataset ===")

    # 1. Bootstrap environment via LAQuerBootstrap
    LAQuerBootstrap.bootstrap_environment()

    # 2. Initialize instance
    dataset = LAQuerDataset()

    print("Executing dataset.prepare_all()...")
    summary = dataset.prepare_all()
    print("Dataset Summary:")
    print("  LFQA Instances: " + str(summary["lfqa_count"]))
    print("  ASQA Instances: " + str(summary["asqa_count"]))
    print("  LFQA Path:      " + summary["lfqa_path"])
    print("  ASQA Path:      " + summary["asqa_path"])

    assert os.path.exists(
        summary["lfqa_path"]
    ), "Enriched LFQA file was not created."
    assert summary["lfqa_count"] > 0, "Enriched LFQA file is empty."
    assert os.path.exists(
        summary["asqa_path"]
    ), "ASQA test file was not created."

    print("\n✓ Unit test passed for LAQuerDataset!\n")