# FusionGuard: Unified Vision-Language Adversarial Detection via Cross-Modal Query Provenance Fusion

**Course Project — COSC 739, Khalifa University**
**Authors:** Shahad Albastaki, Rawdha Alhammadi

---

## Overview

FusionGuard extends Query Provenance Analysis (QPA) — originally an image-only stateful defense — to detect adversarial attacks across **both image and text modalities** using a unified cross-modal provenance graph. The project is organized in three phases:

- **Phase 1 — Reproduction.** We reproduce QPA's MNIST results on six non-adaptive attacks (Square, NESScore, HSJA, Boundary, QEBA, SurFree) across two independent software environments.
- **Phase 2 — LLM Extension.** We extend the provenance-graph paradigm to LLM jailbreak detection using SimHash and Sentence-BERT (SBERT) on the WildJailbreak dataset.
- **Phase 3 — JMPR (Novel Contribution).** We introduce **Joint Multimodal Provenance Reasoning (JMPR)**: a single graph that fuses image and text provenance through *AND-gated* cross-modal edges, reaching **0.959 recall** at 9.38% FPR — substantially outperforming both unimodal baselines, and fully resolving the PromptFuzz detection failure that defeats single-modality detectors.

This work builds on the original QPA paper:
> Li et al., *"Query Provenance Analysis: Efficient and Robust Defense against Query-based Black-box Attacks"*, IEEE S&P 2025.

---

## Repository Structure

| Folder | Phase | Description |
|---|---|---|
| `non-adaptive/` | 1 | QPA reproduction pipeline; SDMs (BlackLight, PIHA, QPA, QPABL) and the non-adaptive evaluator |
| `adaptive/` | 1 | Adaptive-attack evaluation harness (HSJA, Square, QEBA, NESScore, SurFree, Boundary) and stateful-defense wrappers |
| `graph/` | 1 | Graph model training pipeline (sample selection, graph generation, GCN training) |
| `llm/` | 2 | LLM jailbreak detection: `PromptGraph.py` (SimHash) and `SBERTPromptGraph.py` (SBERT) |
| `fusion/` | 3 | **Novel contribution.** `MultimodalGraph.py` (ImageGraph, TextGraph, MultimodalGraph), `JMPRGCN.py`, and `evaluate_jmpr.py` |
| `data/` | shared | Pre-generated attack query sequences |
| `MNIST/` | shared | MNIST dataset |
| `*.tex` | reports | LaTeX source for our paper and per-phase reports |

---

## Setup

```bash
conda env create -f environment.yml -n qpa
conda activate qpa
```

---

## Reproducing Our Results

### Phase 1 — QPA Reproduction (MNIST)

```bash
cd non-adaptive
python evaluation.py --config configs/mnist/{attack}/config.json --instance 10
```
Where `{attack}` is one of: `square`, `nesscore`, `hsja`, `boundary`, `qeba`, `surfree`.

### Phase 2 — LLM Jailbreak Detection

```bash
cd llm
# SimHash variant
python main.py --attack {PrivAgent,PromptFuzz,QROA} --hash simhash
# SBERT variant
python main.py --attack {PrivAgent,PromptFuzz,QROA} --hash sbert --threshold 0.90
```

### Phase 3 — JMPR Multimodal Fusion

```bash
cd fusion
python evaluate_jmpr.py
```
This runs all 9 (image attack × text attack) combinations across 3 victim LLMs and produces the macro-averaged image-only / text-only / multimodal results reported in the paper.

---

## Key Results

### Phase 1 — Reproduction (MNIST, 10 instances per attack)
| Attack    | Precision (Ours / Paper) | Recall (Ours / Paper) | TTD (Ours / Paper) |
|-----------|--------------------------|----------------------|--------------------|
| Square    | 1.000 / 1.000            | 1.000 / 1.000        | 17.9 / 18.5        |
| NESScore  | 0.980 / 0.950            | 1.000 / 1.000        | 20.0 / 20.3        |
| HSJA      | 0.964 / 0.970            | 1.000 / 1.000        | 20.2 / 21.2        |

### Phase 2 — SimHash on Llama-3.1-8B-Instruct (1% anomaly rate)
| Attack      | Precision | Recall | FPR     | TTD |
|-------------|-----------|--------|---------|-----|
| PrivAgent   | 0.973     | 0.960  | 0.026%  | 1   |
| PromptFuzz  | 0.922     | 0.330  | 0.028%  | 79  |
| QROA        | 0.941     | 0.971  | 0.061%  | 11  |

### Phase 3 — JMPR (macro-average over 9 attack combinations)
| Configuration         | Precision | Recall | FPR    | TTD  |
|-----------------------|-----------|--------|--------|------|
| Image-only            | 0.146     | 0.356  | 10.26% | 32.6 |
| Text-only (SimHash)   | 0.815     | 0.578  | 0.00%  | 20.2 |
| **Multimodal (AND)**  | **0.414** | **0.959** | **9.38%** | **14.0** |

The AND gate simultaneously improves precision (+17.5 pp), recall (+22.4 pp), FPR (–2.2 pp), and TTD (–9.1 queries) over the OR-gate baseline — a result driven by improved GCN training-signal quality, not stricter filtering.

---

## Citation

If you use this code, please cite both the original QPA paper and our extension:

```bibtex
@inproceedings{li2025qpa,
  title={Query Provenance Analysis: Efficient and Robust Defense against Query-based Black-box Attacks},
  author={Li, Shaofei and others},
  booktitle={IEEE Symposium on Security and Privacy},
  year={2025}
}
```

---

## License & Acknowledgements

This project is a course assignment for COSC 739 at Khalifa University. It builds directly on the open-source QPA codebase by Li et al. We thank the QPA authors for releasing their code, pretrained models, and attack query sequences.
