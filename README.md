# Reproducing and Extending LAQuer for Post-Hoc Attribution

## 1. Introduction
This repository contains the benchmark suite for reproducing and extending the paper *LAQuer: Localized Attribution Queries in Content-grounded Generation* (Hirsch et al., ACL 2025). Specifically, it reproduces the results of the __Vanilla Generation + LLM Prompt-Based Localization on Long-Form Question Answering (LFQA)__ pipeline discussed in the paper. It also extends LAQuer as a post-hoc citation and hallucination-detection tool for answers generated closed-book by an LLM.

---

## 2. Installation
Follow the steps below to configure your local environment and initialize project dependencies.

### 2.1. Cloning the Repository
Clone the repository from GitHub and navigate into the project root directory:
```bash
git clone https://github.com/ltellado/LAQuer-Audit.git
cd LAQuer-Audit
```

### 2.2. Defining the `OPENAI_API_KEY` Environment Variable
An OpenAI API key is required to query the generator, decomposer, and localizer models. Export the variable directly in your active environment (for example):
```bash
export OPENAI_API_KEY="sk-proj-..."
```

### 2.3. Installing Python Dependencies
Execute the automated setup shell script to set script permissions, and install all Python dependencies from `requirements.txt`:
```bash
chmod +x setup.sh
./setup.sh
```

Alternatively, you can install all the Python dependencies manually by running:
```bash
pip install -q -r requirements.txt
```

---

## 3. Running the Experiments
The benchmark suite provides two experimental workflows.

### 3.1. Reproduction Experiment (LFQA Grounded Attribution Reproduction Benchmark)
This experiment reproduces the results of the __Vanilla Generation + LLM Prompt-Based Localization on Long-Form Question Answering (LFQA)__ pipeline discussed in the paper, by evaluating fine-grained span attribution across 45 test instances from the LFQA dataset using content-grounded reference passages.

#### a. Test Run
Execute a quick smoke test on 2 instances to verify data ingestion, span localization, and verifier scoring within 60–90 seconds:
```bash
./run_laquer_reproduction.sh --restart --limit 2
```
or
```bash
python3 src/reproduction.py --restart --limit 2
```

#### b. Full Run
Execute the complete reproduction benchmark across all 45 LFQA evaluation instances:
```bash
./run_laquer_reproduction.sh --restart
```
or
```bash
python3 src/reproduction.py --restart
```
*Outputs will be saved to `results/lfqa_checkpoint.jsonl` and `results/lfqa_summary.json`.*

### 3.2. Extension Experiment (ASQA Post-Hoc Attribution Extension Benchmark)
This experiment extends LAQuer as a post-hoc citation and hallucination-detection tool, by questioning an LLM for closed-book answers to 50 ambiguous questions from the ASQA benchmark, retrieving candidate evidence from live Wikipedia, and evaluating attribution with bracketed title framing.

#### a. Test Run
Execute a quick smoke test on 2 instances to verify live Wikipedia querying, disk caching, and failure taxonomy assignment:
```bash
./run_laquer_extension.sh --restart --limit 2
```
or
```bash
python3 src/extension.py --restart --limit 2
```

#### b. Full Run
Execute the complete extension benchmark across all 50 ASQA evaluation instances:
```bash
./run_laquer_extension.sh --restart
```
or
```bash
python3 src/extension.py --restart
```
*Outputs will be saved to `results/asqa_checkpoint.jsonl` and `results/asqa_summary.json`.*
