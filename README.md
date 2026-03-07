# MIND-HD: Real-Time Hallucination Detection via LLM Internal State Modeling

> **An extended implementation of the MIND framework (ACL 2024 Findings) with DistilBERT integration for lightweight, efficient hallucination detection in Large Language Models.**

[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Table of Contents

- [Overview](#overview)
- [Motivation](#motivation)
- [Architecture](#architecture)
- [Key Contributions](#key-contributions)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [DistilBERT Extension](#distilbert-extension)
- [HELM Benchmark](#helm-benchmark)
- [Results](#results)
- [Hyperparameter Analysis](#hyperparameter-analysis)
- [Configuration Reference](#configuration-reference)
- [Reproducibility Notes](#reproducibility-notes)
- [Citation](#citation)
- [Authors](#authors)

---

## Overview

Hallucinations in Large Language Models — where the model generates fluent but factually incorrect text — remain one of the most critical barriers to deploying LLMs in high-stakes applications. Most existing detection approaches operate as post-hoc verification systems: they wait until generation is complete, then use expensive external tools (retrieval engines, entailment classifiers, or secondary LLMs) to check factual consistency. These methods are slow, computationally expensive, and fundamentally disconnected from *how* hallucinations arise inside the model.

**MIND-HD** takes a fundamentally different approach. Instead of analyzing the output text after the fact, it monitors the model's **internal hidden states during inference** and uses a lightweight binary classifier to flag hallucinated content in real time. The core insight is that an LLM's internal representations exhibit distinguishable patterns when it is generating truthful content versus fabricating information — and these patterns can be detected with a simple multi-layer perceptron trained on automatically generated pseudo-labels, requiring zero human annotation.

This repository extends the original MIND framework with a **DistilBERT integration**, enabling hallucination detection with a significantly smaller model footprint suitable for resource-constrained environments.

### Research Context

This project was developed as part of the **CS 421 (Natural Language Processing) Research Study** at the **University of Illinois Chicago (UIC)**. The study reproduces and extends the original MIND paper, validating three core claims:

1. **Unsupervised Framework Effectiveness** — MIND achieves superior efficiency and accuracy for real-time hallucination detection compared to traditional post-processing methods.
2. **Model-Specific Training Data** — Tailoring training data to each LLM's internal representations improves detection performance over generic datasets.
3. **Universal Compatibility** — The framework adapts to various transformer-based architectures across different model sizes and structures.

All three claims were validated through our reproduction study, with additional experiments conducted on DistilBERT producing promising results.

---

## Motivation

Existing hallucination detection methods suffer from three fundamental limitations:

1. **High Latency** — Post-processing methods like SelfCheckGPT require 15–27 seconds per response (10× the generation time), making them impractical for real-time applications.

2. **Computational Overhead** — Methods requiring multiple LLM forward passes, external knowledge base queries, or auxiliary model inference multiply serving costs by 3–10×.

3. **Opacity** — External verification treats the LLM as a black box and cannot leverage the rich internal signals the model produces during generation.

MIND-HD addresses all three by operating directly on the model's hidden state representations, enabling detection that is real-time (~0.05 seconds per response, ~3% of generation time), lightweight, and intrinsically connected to the generation process.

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
└─────────────────────────────────────┬───────────────────────┘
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
└─────────────────────────────────────┬───────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────┐
│               STAGE 3: Classifier Training                   │
│                                                             │
│   4-Layer MLP: input → 256 → 128 → 64 → 2                  │
│   Loss: Weighted Cross-Entropy (class-balanced)             │
│   Optimizer: Adam (lr=5e-4, wd=1e-5)                        │
│   Dropout: 0.2                                              │
└─────────────────────────────────────┬───────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────┐
│              STAGE 4: Evaluation & Detection                 │
│                                                             │
│   HELM Benchmark: AUC-ROC + Pearson Correlation             │
│   Sentence-level & Passage-level metrics                    │
│   Comparison against 10+ baselines                          │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Contributions

- **Reproduction & Validation** — Successfully reproduced the original MIND paper results across Falcon, GPT-J, LLaMA-2, and OPT models.
- **DistilBERT Extension** — Adapted the MIND framework to work with DistilBERT (66M parameters, ~40× smaller than LLaMA-2-7B), demonstrating the approach generalizes to smaller encoder models.
- **Complete Evaluation Pipeline** — Implemented end-to-end evaluation with AUC-ROC and Pearson Correlation metrics at both sentence and passage levels.
- **Modular Codebase** — Refactored the original implementation into a clean, modular project structure suitable for extension and experimentation.

---

## Project Structure

```
MIND-Hallucination-Detection/
│
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── setup.py                               # Package installation
├── .gitignore                             # Git ignore rules
│
├── configs/
│   └── default_config.yaml                # Default hyperparameters & paths
│
├── src/
│   ├── __init__.py
│   │
│   ├── data_generation/
│   │   ├── __init__.py
│   │   ├── generate_data_llm.py           # Stage 1: Pseudo-label generation (LLM)
│   │   └── generate_data_distilbert.py    # Stage 1: Pseudo-label generation (DistilBERT)
│   │
│   ├── feature_extraction/
│   │   ├── __init__.py
│   │   ├── extract_features_llm.py        # Stage 2: Hidden state extraction (LLM)
│   │   ├── extract_features_distilbert.py # Stage 2: Hidden state extraction (DistilBERT)
│   │   └── extract_features_helm.py       # Stage 2: Hidden state extraction (HELM)
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── dataset.py                     # PyTorch Dataset class
│   │   ├── model.py                       # MLP classifier architecture
│   │   └── train.py                       # Stage 3: Training loop
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluate_helm.py               # Stage 4: HELM benchmark evaluation
│   │   ├── evaluate_distilbert.py         # Stage 4: DistilBERT evaluation
│   │   └── metrics.py                     # AUC-ROC, Pearson Correlation computation
│   │
│   └── utils/
│       ├── __init__.py
│       ├── model_loader.py                # Multi-family LLM loading utility
│       └── chat_templates.py              # Chat template formatting & generation
│
├── data/
│   ├── wiki/                              # Wikipedia source data (see Data Setup)
│   │   └── README.md
│   └── helm/
│       ├── data/                          # HELM benchmark data per model
│       ├── hd/                            # Hidden states (download separately)
│       ├── prompt_mapping.txt             # Prompt-to-Wikipedia-ID mapping
│       └── README.md                      # HELM data documentation & download links
│
├── results/                               # Evaluation outputs (generated)
│   └── .gitkeep
│
├── notebooks/
│   └── demo_pipeline.ipynb                # End-to-end demo notebook
│
└── tests/
    ├── __init__.py
    └── test_model_loader.py               # Unit tests for model loading
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended: ≥ 16GB VRAM for 7B models)
- For DistilBERT pipeline: CPU or any GPU with ≥ 4GB VRAM

### Installation

```bash
# Clone the repository
git clone https://github.com/TejaKavikondala/MIND-Hallucination-Detection.git
cd MIND-Hallucination-Detection

# Create and activate environment
conda create -n mind-hd python=3.9
conda activate mind-hd

# Install PyTorch (adjust for your CUDA version)
pip install torch==2.0.1

# Install project dependencies
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm
```

### Data Setup

#### Wikipedia Training Data

The framework uses Wikipedia articles for pseudo-label generation. You can either:

1. **Use pre-processed data** (if available in `data/wiki/`), or
2. **Generate from scratch** using WikiText-103:
```bash
python -m src.data_generation.generate_data_llm --wiki_path data/wiki --output_path data/output
```

#### HELM Benchmark

```bash
# Download HELM hidden states (~2.3GB) from Google Drive:
# https://drive.google.com/file/d/1yqVa5yCaRDBsgX0wRfnyR8Ed-6YUoz_O/view?usp=sharing

# Unzip into the helm directory
unzip hd.zip -d data/helm/
```

---

## Pipeline Walkthrough

### Step 1 — Generate Pseudo-Labeled Data

Creates training pairs by perturbing Wikipedia sentences at the entity level.

```bash
# Using a causal LLM (e.g., LLaMA-2-7B)
python -m src.data_generation.generate_data_llm \
    --model_family llamabase \
    --model_type 7b \
    --wiki_path data/wiki \
    --output_path data/output/llamabase7b

# Using DistilBERT (lightweight alternative)
python -m src.data_generation.generate_data_distilbert \
    --wiki_path data/wiki \
    --output_path data/output/distilbert
```

For each Wikipedia sentence, spaCy identifies named entities. The LLM then generates alternative tokens at each entity position using top-k sampling. If the model produces a different entity that doesn't overlap with the original, a hallucinated variant is created.

### Step 2 — Extract Hidden State Features

```bash
# Extract features for LLM-based data
python -m src.feature_extraction.extract_features_llm \
    --model_family llamabase \
    --model_type 7b \
    --data_path data/output/llamabase7b

# Extract features for DistilBERT data
python -m src.feature_extraction.extract_features_distilbert \
    --data_path data/output/distilbert

# Extract features for HELM evaluation
python -m src.feature_extraction.extract_features_helm \
    --model_family llamabase \
    --model_type 7b
```

### Step 3 — Train the Binary Classifier

```bash
python -m src.training.train \
    --model_name llamabase7b \
    --data_path data/output/llamabase7b \
    --output_path results/llamabase7b \
    --train_epoch 20 \
    --batch_size 32 \
    --lr 5e-4

# For DistilBERT (smaller input, fewer epochs)
python -m src.training.train \
    --model_name distilbert \
    --data_path data/output/distilbert \
    --output_path results/distilbert \
    --input_size 250 \
    --train_epoch 3 \
    --batch_size 8
```

### Step 4 — Evaluate on HELM Benchmark

```bash
# Evaluate LLM-based classifier
python -m src.evaluation.evaluate_helm \
    --model_name llamabase7b \
    --classifier_path results/llamabase7b/checkpoints/best_model.pt \
    --output_path results/llamabase7b

# Evaluate DistilBERT classifier
python -m src.evaluation.evaluate_distilbert \
    --classifier_path results/distilbert/checkpoints/best_model.pt \
    --output_path results/distilbert
```

---

## DistilBERT Extension

A key contribution of this work is adapting the MIND framework to work with **DistilBERT** (`distilbert-base-uncased`), a model approximately **40× smaller** than LLaMA-2-7B.

| Aspect | LLaMA-2-7B | DistilBERT |
|--------|-----------|------------|
| Parameters | 7 Billion | 66 Million |
| GPU Memory | ~24 GB | ~1 GB |
| Hidden Dimension | 4096 | 768 |
| Feature Vector Size | 8192 | 1536 |
| Inference Speed | Moderate | Fast |
| Use Case | High-accuracy detection | Edge deployment, rapid prototyping |

The DistilBERT pipeline uses the model's hidden representations from sequence classification to generate pseudo-labeled data, followed by the same MLP classifier training pipeline. We used an input size of 125, batch size of 8, and trained for 3 epochs.

---

## HELM Benchmark

**HELM (Hallucination Evaluation for multiple LLMs)** is a benchmark designed to evaluate hallucination detection methods with reproducible, multi-model coverage.

### Key Statistics

- **3,582 sentences** and **1,224 passages** with human-annotated hallucination labels
- Generated by **6 LLMs**: Falcon-40B, GPT-J-6B, LLaMA-2-Base-7B, LLaMA-2-Chat-7B, LLaMA-2-Chat-13B, OPT-6.7B
- **Two evaluation levels**: sentence-level (each sentence labeled individually) and passage-level (passage is hallucinated if any sentence is)
- Includes internal states: contextualized embeddings, attention scores, and hidden-layer activations

### Data Generation Process

1. High-quality Wikipedia articles (WikiText-103) are truncated at a random entity after the first sentence
2. LLMs generate text continuations using greedy decoding
3. Two independent human annotators label each sentence by cross-referencing with Wikipedia and Google Search
4. Only annotations with inter-annotator agreement are included

---

## Results

### Reproducing Original Paper Results

The original results were successfully reproduced, validating all three core claims:

#### HELM Sentence Level AUC

| Baselines | Falcon | GPT-J | LLB-7B | LLC-13B | LLC-7B | OPT-7B |
|-----------|--------|-------|--------|---------|--------|--------|
| PE-max | 0.6479 | 0.7497 | 0.6851 | 0.4439 | 0.4931 | 0.7263 |
| SCG-MQAG | 0.5409 | 0.7873 | 0.6401 | 0.4040 | 0.4613 | 0.7593 |
| SAPLMA | 0.5128 | 0.6987 | 0.5777 | 0.3047 | 0.4066 | 0.6212 |
| GPT4-HDM | 0.6329 | 0.7843 | 0.6583 | 0.4108 | 0.5127 | 0.7972 |
| **MIND (ours)** | **0.7895** | **0.8774** | **0.7876** | **0.6043** | **0.6755** | **0.8835** |

MIND consistently outperforms all baselines across every model, with particularly strong gains on Falcon (+15.7% over next best) and OPT-7B (+8.6% over next best).

### DistilBERT Extension Results

| Model | Sent. AUC | Pass. AUC | Sent. Corr | Pass. Corr |
|-------|----------|----------|-----------|-----------|
| Falcon | 0.8774 | 0.9599 | 0.5244 | 0.5296 |
| GPT-J | 0.8774 | 0.9599 | 0.5244 | 0.5296 |
| LLaMA-2 Base 7B | 0.7876 | 0.9048 | 0.4857 | 0.4911 |
| LLaMA-2 Chat 7B | 0.6755 | 0.8547 | 0.4938 | 0.4778 |
| LLaMA-2 Chat 13B | 0.6043 | 0.7175 | 0.4273 | 0.3823 |
| OPT 7B | 0.8835 | 0.9449 | 0.4762 | 0.5636 |
| **DistilBERT** | **0.7435** | **0.8601** | **0.4591** | **0.5028** |

DistilBERT achieves competitive results despite being ~40× smaller, with sentence-level AUC (0.7435) exceeding LLaMA-2-Chat-13B (0.6043) and LLaMA-2-Chat-7B (0.6755), demonstrating that the MIND approach generalizes effectively to smaller models.

---

## Hyperparameter Analysis

We conducted approximately 20 experiments varying hyperparameters to find optimal settings:

### Impact of Classifier Depth

| Layers | Accuracy | Notes |
|--------|----------|-------|
| 2 | 71.6% | Underfitting |
| 3 | 72.3% | Improving |
| **4** | **72.9%** | **Best (selected)** |
| 5 | 72.6% | Diminishing returns |
| 6 | 72.5% | Slight degradation |

### Impact of Training Data Size

| Samples | Accuracy | Notes |
|---------|----------|-------|
| 1,024 | 69.3% | Insufficient |
| 4,096 | 72.4% | Good balance |
| 8,192+ | ~72.5% | Diminishing returns |

### Best Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning Rate | 5 × 10⁻⁴ |
| Weight Decay | 1 × 10⁻⁵ |
| Batch Size | 32 |
| Dropout | 20% |
| MLP Layers | 4 (256 → 128 → 64 → 2) |
| Activation | ReLU |
| Optimizer | Adam |

---

## Configuration Reference

### Supported Model Families

| Family | Identifier | Models | Hidden Dim |
|--------|-----------|--------|-----------|
| LLaMA-2 Base | `llamabase` | 7B, 13B | 4096 / 5120 |
| LLaMA-2 Chat | `llamachat` | 7B, 13B | 4096 / 5120 |
| Vicuna | `vicuna` | 7B, 13B | 4096 / 5120 |
| Falcon | `falcon` | 7B, 40B | 4544 |
| GPT-J | `gptj` | 6B | 4096 |
| MPT | `mpt` | 7B | 4096 |
| OPT | `opt` | 6.7B, 13B | 4096 / 5120 |
| Bloom | `bloom` | 7B | 4096 |
| DistilBERT | `distilbert` | base | 768 |

### Computational Requirements

| Task | Time | Hardware |
|------|------|----------|
| Classifier Training | 2-3 min / 1K samples | NVIDIA T4 16GB |
| Real-time Detection | ~0.05 sec / response | Any GPU |
| HELM Evaluation | ~1 GPU hour / model | NVIDIA T4 16GB |
| Full Pipeline | ~5-6 GPU hours | NVIDIA T4 16GB |

---

## Reproducibility Notes

### Environment Used

- **Frameworks**: Python 3.9, PyTorch 2.0.1, HuggingFace Transformers 4.31.0
- **Hardware**: NVIDIA T4 GPUs (16GB), Google Colab; Local M1 MacBook (8GB RAM)
- **OS**: Linux (Ubuntu 20.04)

### What Was Easy

- Open-source codebase with comprehensive GitHub repository
- Well-structured HELM benchmark with pre-processed data
- Standardized methodologies using publicly available corpora
- Accessible pre-trained models from HuggingFace

### What Was Challenging

- Hardware requirements for large LLMs (7B+ parameters)
- Licensing restrictions on some pre-trained models
- Lack of external dataset validation beyond Wikipedia
- Human annotation limitations in HELM labels

### Communication with Original Authors

We attempted to reach the original authors for clarification on implementation details and hyperparameters but were unsuccessful. The GitHub repository documentation and community discussions in the Issues tab were used as alternative resources.

---

## Citation

This implementation is based on the MIND framework. If you use this work, please cite:

```bibtex
@inproceedings{su2024mind,
    title     = {MIND: Unsupervised Modeling of Internal States for
                 Hallucination Detection of Large Language Models},
    booktitle = {Findings of the Association for Computational Linguistics: ACL 2024},
    year      = {2024}
}
```

---

## Authors

- **Teja Kavikondala** — University of Illinois Chicago
- **Leela Arun Kumar Yalamati** — University of Illinois Chicago

*CS 421: Natural Language Processing — Research Study*

---

## License

This project is provided for academic and research purposes under the MIT License. Please refer to the licenses of individual model weights and datasets used.
