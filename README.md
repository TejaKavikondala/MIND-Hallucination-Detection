# MIND-HD: Real-Time Hallucination Detection via LLM Internal State Modeling

> **An extended implementation of the MIND framework (ACL 2024 Findings) with DistilBERT integration for lightweight, efficient hallucination detection in Large Language Models.**

---

## Table of Contents

- [Overview](#overview)
- [Motivation](#motivation)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [DistilBERT Extension](#distilbert-extension)
- [HELM Benchmark](#helm-benchmark)
- [Results](#results)
- [Configuration Reference](#configuration-reference)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

---

## Overview

Hallucinations in Large Language Models — where the model generates fluent but factually incorrect text — remain one of the most critical barriers to deploying LLMs in high-stakes applications. Most existing detection approaches operate as post-hoc verification systems: they wait until generation is complete, then use expensive external tools (retrieval engines, entailment classifiers, or secondary LLMs) to check factual consistency. These methods are slow, computationally expensive, and fundamentally disconnected from *how* hallucinations arise inside the model.

**MIND-HD** takes a fundamentally different approach. Instead of analyzing the output text after the fact, it monitors the model's **internal hidden states during inference** and uses a lightweight binary classifier to flag hallucinated content in real time. The core insight is that an LLM's internal representations exhibit distinguishable patterns when it is generating truthful content versus fabricating information — and these patterns can be detected with a simple multi-layer perceptron trained on automatically generated pseudo-labels, requiring zero human annotation.

This repository extends the original MIND framework with a **DistilBERT integration**, enabling hallucination detection with a significantly smaller model footprint suitable for resource-constrained environments.

---

## Motivation

Existing hallucination detection methods suffer from three fundamental limitations:

1. **High Latency** — Post-processing methods like self-consistency checking, retrieval-augmented verification, and LLM-as-judge approaches introduce significant latency, making them impractical for real-time applications such as conversational agents, live coding assistants, or streaming content generation.

2. **Computational Overhead** — Methods that require multiple LLM forward passes, external knowledge base queries, or auxiliary model inference multiply the cost of serving a single request, often by 3–10×.

3. **Opacity** — External verification treats the LLM as a black box. It cannot explain *why* a hallucination occurred or leverage the rich internal signals the model produces during generation.

MIND-HD addresses all three by operating directly on the model's hidden state representations, enabling detection that is real-time, lightweight, and intrinsically connected to the generation process.

---

## Architecture

The framework consists of four stages:

```
┌─────────────────────────────────────────────────────────────┐
│                   STAGE 1: Data Generation                  │
│                                                             │
│   Wikipedia Sentences ──► NER Entity Extraction (spaCy)     │
│          │                                                  │
│          ▼                                                  │
│   Entity Replacement via LLM Top-k Token Prediction         │
│          │                                                  │
│          ▼                                                  │
│   Paired Dataset: Original (truthful) + Modified (hallu.)   │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                STAGE 2: Feature Extraction                   │
│                                                             │
│   Forward pass through target LLM with output_hidden_states │
│          │                                                  │
│          ├──► Last Token Hidden State (mean across layers)  │
│          └──► All Tokens Hidden State (mean, last layer)    │
│          │                                                  │
│          ▼                                                  │
│   Concatenated Feature Vector (dim: hidden_size × 2)        │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│               STAGE 3: Classifier Training                   │
│                                                             │
│   4-Layer MLP: input → 256 → 128 → 64 → 2                  │
│   Loss: Weighted Cross-Entropy (class-balanced)             │
│   Optimizer: Adam (lr=5e-4, wd=1e-5)                        │
│   Dropout: 0.2                                              │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              STAGE 4: Real-Time Detection                    │
│                                                             │
│   During LLM inference, extract hidden states per sentence  │
│          │                                                  │
│          ▼                                                  │
│   Trained MLP classifies: Hallucination or Truthful         │
│   (Single forward pass, < 1ms additional latency)           │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Features

- **Unsupervised Training** — Pseudo-labels are generated automatically from Wikipedia using entity-level perturbation; no human annotation required.
- **Real-Time Detection** — The MLP classifier adds negligible latency (< 1ms) on top of the LLM's existing inference pass.
- **Model-Agnostic** — Compatible with any Transformer-based LLM. Tested with LLaMA-2 (7B/13B), Vicuna, Falcon, GPT-J, MPT, OPT, Bloom, and Baichuan.
- **DistilBERT Extension** — Includes an adapted pipeline using DistilBERT for environments where deploying billion-parameter models is infeasible.
- **HELM Benchmark Included** — Ships with the Hallucination Evaluation for multiple LLMs (HELM) benchmark, featuring human-annotated labels across six different LLMs.
- **Lightweight Classifier** — The detection head is a 4-layer MLP with ~1M parameters, trivial to deploy alongside any serving infrastructure.

---

## Project Structure

```
MIND-Hallucination-Detection/
│
├── README.md                          # Project documentation
│
└── MIND/
    ├── README.md                      # Original framework documentation
    ├── requirements.txt               # Python dependencies
    │
    ├── generate_data.py               # Stage 1: Auto-label generation (LLM-based)
    ├── generate_data_db.py            # Stage 1: Auto-label generation (DistilBERT)
    ├── generate_hd.py                 # Stage 2: Hidden state extraction
    ├── generate_hd_for_helm.py        # Stage 2: Hidden state extraction (HELM data)
    ├── detection_score.py             # Stage 4: Evaluation on HELM benchmark
    │
    ├── utils/
    │   ├── __init__.py
    │   ├── model.py                   # Model loading utility (multi-family support)
    │   └── gen.py                     # Chat template formatting & generation helpers
    │
    ├── auto-labeled/
    │   ├── train/
    │   │   ├── dataset.py             # PyTorch Dataset for hidden state features
    │   │   └── train.py               # Stage 3: MLP classifier training loop
    │   └── wiki/
    │       ├── wiki_train.json        # Wikipedia source data (train split)
    │       ├── wiki_valid.json        # Wikipedia source data (validation split)
    │       └── wiki_test.json         # Wikipedia source data (test split)
    │
    ├── helm/
    │   ├── data/                      # HELM benchmark data per model
    │   │   └── {model_name}/data.json # Generated text + human hallucination labels
    │   ├── hd/                        # Hidden states (download from Google Drive)
    │   │   └── {model_name}/hd.json   # Internal states during generation
    │   ├── prompt_mapping.txt         # Prompt-to-Wikipedia-ID mapping
    │   └── readme.txt                 # Download instructions for hidden states
    │
    └── pics/
        └── framework.png             # Architecture diagram
```

### File Descriptions

| File | Lines | Purpose |
|------|-------|---------|
| `generate_data.py` | 242 | Extracts named entities from Wikipedia using spaCy, forces the target LLM to produce alternative entities via constrained top-k decoding, and outputs paired (original, hallucinated) sentences. |
| `generate_data_db.py` | 189 | DistilBERT adaptation of the data generation pipeline for lightweight entity replacement without a full causal LM. |
| `generate_hd.py` | 126 | Runs forward passes through the LLM to extract hidden state features (last-token mean and last-layer mean) for both original and hallucinated sentences. |
| `generate_hd_for_helm.py` | 126 | Identical extraction pipeline applied to HELM benchmark data for evaluation. |
| `detection_score.py` | 126 | Evaluates the trained classifier against HELM, producing AUC and correlation metrics at sentence and passage levels. |
| `utils/model.py` | 91 | Unified model loading supporting 8+ LLM families with appropriate tokenizers, generation configs, and special token IDs. |
| `utils/gen.py` | 106 | LLaMA chat template formatting, token probability extraction, and entropy computation utilities. |
| `auto-labeled/train/train.py` | 207 | Training loop for the 4-layer MLP binary classifier with weighted cross-entropy loss, early stopping on validation accuracy, and checkpoint management. |
| `auto-labeled/train/dataset.py` | 26 | PyTorch Dataset that concatenates two hidden state representations into a single feature vector with binary labels. |

---

## Getting Started

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended: ≥ 24GB VRAM for 7B models, ≥ 48GB for 13B)
- For the DistilBERT pipeline: CPU or any GPU with ≥ 4GB VRAM

### Installation

```bash
# Clone the repository
git clone https://github.com/TejaKavikondala/MIND-Hallucination-Detection.git
cd MIND-Hallucination-Detection/MIND

# Create and activate environment
conda create -n mind-hd python=3.9
conda activate mind-hd

# Install PyTorch (adjust for your CUDA version)
pip install torch==2.0.1

# Install dependencies
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm
```

### Download HELM Hidden States

The hidden states file (~2.3GB) is hosted on Google Drive due to GitHub's file size limits:

```bash
# Download from:
# https://drive.google.com/file/d/1yqVa5yCaRDBsgX0wRfnyR8Ed-6YUoz_O/view?usp=sharing

# Unzip into the helm directory
unzip hd.zip -d ./helm/
```

---

## Pipeline Walkthrough

### Step 1 — Generate Pseudo-Labeled Data

This step creates training pairs by perturbing Wikipedia sentences at the entity level.

```bash
# Using a causal LLM (e.g., LLaMA-2-7B)
python generate_data.py

# Using DistilBERT (lightweight alternative)
python generate_data_db.py
```

**What happens:** For each Wikipedia sentence, spaCy identifies named entities. The LLM is then prompted to generate alternative tokens at each entity position using top-k sampling. If the model produces a different entity that doesn't overlap with the original, a hallucinated variant is created. The output includes the original sentence, the hallucinated version (with replaced entities marked by `@@`), and metadata about what was changed.

**Output:** `./auto-labeled/output/{model_name}/data_{train|valid|test}.json`

### Step 2 — Extract Hidden State Features

Run both the original and hallucinated sentences through the LLM and capture internal representations.

```bash
python generate_hd.py
```

**Two feature types are extracted:**
1. **Last Token Mean** — The hidden state of the final token, averaged across all transformer layers. Captures the model's cumulative representation.
2. **Last Layer Mean** — The mean-pooled hidden states of all generated tokens in the final layer. Captures the distributional representation.

**Output:** `./auto-labeled/output/{model_name}/last_token_mean_{split}.json` and `last_mean_{split}.json`

### Step 3 — Train the Binary Classifier

```bash
cd auto-labeled/train
python train.py --model_name llamabase7b --train_epoch 20 --batch_size 32 --lr 5e-4
```

The MLP classifier takes the concatenated feature vector (dimension = `hidden_size × 2`) and outputs a binary prediction. Training uses weighted cross-entropy to handle class imbalance, with the best checkpoint selected by validation accuracy.

**Expected output:**
```
train data: [0, 1] - [2658, 2658]
valid data: [0, 1] - [475, 475]
...
Train Epoch 20 end ! Loss : 64.85; Train Acc: 0.8029
Best acc : 0.7211 from epoch 14th;
llamabase7b
```

### Step 4 — Evaluate on HELM Benchmark

```bash
python detection_score.py
```

Produces Excel files with AUC and Pearson correlation metrics at both sentence and passage levels:
- `result_sent_halu.xlsx` — Sentence-level hallucination detection AUC
- `result_psg_halu.xlsx` — Passage-level hallucination detection AUC
- `result_sent_corr.xlsx` — Sentence-level correlation coefficients
- `result_psg_corr.xlsx` — Passage-level correlation coefficients

### Step 5 — Evaluate DistilBERT Variant

```bash
python detection_score_db.py
```

Evaluates the DistilBERT-based classifier on HELM with the same metrics, using an input size of 125, batch size of 8, and 3 training epochs.

---

## DistilBERT Extension

A key contribution of this repository is the adaptation of the MIND framework to work with **DistilBERT** (`distilbert-base-uncased`), a model that is approximately **40× smaller** than LLaMA-2-7B.

### Why DistilBERT?

| Aspect | LLaMA-2-7B | DistilBERT |
|--------|-----------|------------|
| Parameters | 7 Billion | 66 Million |
| GPU Memory | ~24 GB | ~1 GB |
| Inference Speed | Moderate | Fast |
| Use Case | High-accuracy detection | Edge deployment, rapid prototyping |

The DistilBERT pipeline (`generate_data_db.py`) follows the same entity perturbation strategy but uses DistilBERT's tokenizer and sequence classification head for the data generation process. This allows the entire pipeline — from data generation to classifier training — to run on consumer-grade hardware.

### Running the DistilBERT Pipeline

```bash
# Generate pseudo-labeled data with DistilBERT
python generate_data_db.py

# Extract features and train (same pipeline as LLM-based approach)
# Adjust input_size in train.py to match DistilBERT's hidden dimension
python auto-labeled/train/train.py --model_name distilbertdistilbert-base-uncased
```

---

## HELM Benchmark

**HELM (Hallucination Evaluation for multiple LLMs)** is a benchmark introduced alongside the MIND framework, designed to evaluate hallucination detection methods with reproducible, multi-model coverage.

### What Makes HELM Unique

Unlike existing benchmarks that only provide generated text and labels, HELM includes:
- Text generated by **6 different LLMs** using greedy decoding
- **Human-annotated** hallucination labels at the sentence level (1 = hallucinated, 0 = faithful)
- **Internal state snapshots**: contextualized embeddings, self-attention patterns, and hidden-layer activations captured during generation
- **Prompt mappings** linking each generation to its Wikipedia source

### Data Format

Each model's data (`helm/data/{model_name}/data.json`) maps Wikipedia passage IDs to:

```json
{
  "prompt": "The Wikipedia-based prompt provided to the LLM",
  "sentences": [
    {
      "sentence": "Generated continuation sentence.",
      "label": 0
    },
    {
      "sentence": "A hallucinated sentence with fabricated facts.",
      "label": 1
    }
  ]
}
```

Internal states (`helm/hd/{model_name}/hd.json`) include:

```json
{
  "hd_last_token": "Hidden states of the last token (mean pooled across layers)",
  "hd_last_mean": "Mean pooled hidden states of generated tokens (last layer)",
  "probability": [0.92, 0.78, 0.45, ...],
  "entropy": [0.31, 0.67, 1.24, ...]
}
```

---

## Results

### Sentence-Level Hallucination Detection (AUC)

| Model | MIND Score |
|-------|-----------|
| LLaMA-2-7B | **78.76** |

*Results on the HELM benchmark using the default configuration. Higher AUC indicates better discrimination between hallucinated and faithful sentences.*

---

## Configuration Reference

### `generate_data.py` / `generate_data_db.py`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_type` | `"7b"` / `"distilbert-base-uncased"` | Model size or HuggingFace model identifier |
| `model_family` | `"llamabase"` / `"distilbert"` | Model family for loading configuration |
| `topk_first_token` | `4` | Top-k candidates for the first replacement token |
| `windows` | `16` | Maximum iterations for next-token prediction |
| `wiki_path` | `"./auto-labeled/wiki"` | Path to Wikipedia source data |
| `output_path` | `"./auto-labeled/output/{model}"` | Path for generated pseudo-labels |

### `train.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_name` | `llamabase7b` | Model identifier (must match output directory) |
| `--train_epoch` | `20` | Number of training epochs |
| `--batch_size` | `32` | Training batch size |
| `--lr` | `5e-4` | Learning rate |
| `--wd` | `1e-5` | Weight decay |
| `--dropout` | `0.2` | Dropout probability |
| `--device` | `cuda:7` | Compute device |

### Supported Model Families

| Family | Identifier | Models |
|--------|-----------|--------|
| LLaMA-2 Base | `llamabase` | Llama-2-7b-hf, Llama-2-13b-hf |
| LLaMA-2 Chat | `llamachat` | Llama-2-7b-chat-hf, Llama-2-13b-chat-hf |
| Vicuna | `vicuna` | vicuna-7b-v1.5, vicuna-13b-v1.5 |
| Falcon | `falcon` | falcon-7b |
| GPT-J | `gptj` | gpt-j-6b |
| MPT | `mpt` | mpt-7b |
| OPT | `opt` | opt-6.7b, opt-13b |
| Bloom | `bloom` | bloom-7b1 |
| Baichuan | `baichuan` | (configurable) |
| DistilBERT | `distilbert` | distilbert-base-uncased |

---

## Citation

This implementation is based on the MIND framework. If you use this work, please cite the original paper:

```bibtex
@inproceedings{su2024mind,
    title     = {MIND: Unsupervised Modeling of Internal States for 
                 Hallucination Detection of Large Language Models},
    author    = {Su, Yiyang and others},
    booktitle = {Findings of the Association for Computational Linguistics: ACL 2024},
    year      = {2024}
}
```

---

## Acknowledgments

- The original MIND framework and HELM benchmark by the authors of the ACL 2024 paper
- HuggingFace Transformers for model infrastructure
- spaCy for named entity recognition
- The open-source LLM community for pre-trained model weights

---

## License

This project is provided for academic and research purposes. Please refer to the licenses of individual model weights and datasets used.
