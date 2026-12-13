# SurfPLM-EGNN: Ultra-Lightweight E(3)-Invariant Protein Interface Prediction Without MSAs

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![E(3)-Invariant](https://img.shields.io/badge/Symmetry-Exact%20E(3)-00897b.svg)](#overview)
[![Checkpoint 0.77 MB](https://img.shields.io/badge/5--Fold%20Checkpoint-0.77%20MB-blueviolet.svg)](#quickstart-single-command-inference)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official reproducible implementation and pre-trained 5-fold deployment checkpoint for:

> **SurfPLM-EGNN: Ultra-Lightweight E(3)-Invariant Protein Interface Prediction Without Multiple Sequence Alignments**  
> Mohammad Hasannezhad Soufyani — Department of Computer Science, University of Tabriz, Tabriz, Iran  
> Contact: `Mohammadhasannejad810@gmail.com`

---

## Overview

**SurfPLM-EGNN-Compact+** predicts calibrated residue-level protein–protein interaction (PPI) binding probabilities from isolated monomeric 3D structures (experimental PDB/mmCIF or AlphaFold2/ESMFold models) with **zero target-specific MSAs, PSSMs, or sequence database searches**:

1. **Leak-Free Multi-Scale Dual-Calibrated Semantic Bottleneck:** Frozen **ESM-2 (650M)** per-residue embeddings are pooled across four 3D spatial Gaussian scales ($0, 9, 16, 24\,\text{\AA}$) plus a cross-scale joint view ($[0, 16]\,\text{\AA}$) and distilled through strictly nested inner-fold dual-calibrated Ridge regressions (exact float64 sufficient-statistics eigendecomposition) into a compact **55D semantic–geometric node matrix** ($\mathbf{X}_{\text{sem}} \in \mathbb{R}^{L \times 28}$ + $\mathbf{X}_{\text{geo}} \in \mathbb{R}^{L \times 27}$).
2. **Ultra-Lightweight 4-Head Jumping-Knowledge E(3)-MPNN:** A 3-layer, 4-head factorized gated message-passing network with Jumping Knowledge, chain-relative readout, and a direct linear skip containing only **20,172 trainable geometric parameters** operating on whole-protein $k=20$ spatial graphs with 21 strictly $\mathrm{E}(3)$-invariant edge descriptors.
3. **Exact E(3) Invariance & Fast CPU Execution:** Verified numerically under improper $\mathrm{O}(3)$ reflections ($\det Q = -1$) and $93\,\text{\AA}$ translations ($|\Delta z| < 3 \times 10^{-7}$). Geometric inference executes in **11.1 ms/protein on CPU** (~6.0 s end-to-end including frozen ESM-2 650M encoding).

*(Note on terminology: SurfPLM-EGNN-Compact+ is strictly **MSA-free**—eliminating alignment searches and >100 GB local databases—while leveraging implicit evolutionary priors learned by the frozen pretrained ESM-2 encoder.)*

---

## Headline Benchmark Results (Trained Strictly on `Train_335`)

### 1. Official GraphPPIS Benchmarks (406 Independent Test Proteins)

| Method | MSA | Trainable Geo. Params | `Test_60` AUROC / AUPRC | `UBtest_31` AUROC / AUPRC (MCC) | `Test_315` AUROC / AUPRC (MCC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MaSIF-site | No | Heavy | 77.5% / 43.9% | — | — / 37.2% (0.304) |
| GraphPPIS | Yes | — | 78.6% / 42.9% | — | — / 42.3% (0.336) |
| EquiPPIS | No | Heavy | 80.5% / 46.7% | — | — |
| ProB-Site | Yes | — | — | — | — / 44.6% (0.351) |
| AGAT-PPIS | Yes | Heavy | 86.7% / 57.4% | — | — |
| GTE-PPIS (2025) | Yes | Heavy | 87.3% / 61.1% | — | — |
| **SurfPLM-EGNN-Compact+ (150M)** | **No** | **20,172** | 85.26% / 55.12% | 83.76% / 45.03% (0.400) | — |
| **SurfPLM-EGNN-Compact+ (650M)** | **No** | **20,172** | **86.56% / 57.39%** | **86.86% / 50.96% (0.452)** | **85.33% / 52.38% (0.432)** |
| **SurfPLM-EGNN-Compact+ Ens (650M)** | **No** | **51,272** | **86.71% / 57.47%** | **86.90% / 50.85% (0.449)** | **85.31% / 52.24% (0.431)** |

### 2. Generalization, Homology, Calibration & AlphaFold2 Audits

- **3D Edge Geometry Value ($N=406$):** $+3.53\%$ mean paired per-protein AUROC over the iso-parameter No-3D-Geo ablation (**293/406 wins, $72.2\%$, two-sided Wilcoxon $p < 10^{-4}$**).
- **Matched 31-Protein Bound vs. Apo Stability:** `Bound_31` 88.44% vs. `UBtest_31` 86.86% (paired $\Delta = -1.84\%$ $[-4.65\%, +0.39\%]$, Wilcoxon $p = 0.8696$; aligned residue $r = 0.918$, $|\Delta \hat{p}| = 0.0339$).
- **Sequence-, Domain-, and Fold-Level Homology (`Bound_375`):**
  - Global sequence identity $<25\%$ ($367/375$ chains): **85.54% AUROC / 52.99% AUPRC** ($\rho = -0.001, p = 0.983$); zero-homolog $<18\%$ ($n=41$): **86.85% / 72.15%**.
  - Unseen **CATH Folds** ($n=54$): **85.09% / 54.59%** ($p = 0.516$ vs. shared); Unseen **CATH Superfamilies** ($n=105$): **86.39% / 57.12%** ($p = 0.712$); Unseen **Pfam Families** ($n=238$): **85.32% / 51.84%** ($p = 0.351$).
  - Local **BLOSUM62 Smith–Waterman**: $\rho = -0.045$ ($p = 0.386$); Remote domains with no $\ge 30$aa local hit ($n=113$): **85.56% / 61.96%**.
- **Zero-Shot AlphaFold2 Benchmark (59/60 `Test_60` chains, median $C_\alpha$-RMSD $0.98\,\text{\AA}$):** **85.29% AUROC / 53.86% AUPRC** ($r = 0.961$ vs. experimental PDB; zero drop at $\text{RMSD} < 1.0\,\text{\AA}$: **87.32% vs. 87.29%**; $+9.79\%$ AUROC over 1D ESM-2).
- **Probability Calibration (`Bound_375`, 78,475 residues, no post-hoc scaling):** $\text{ECE}_{10} = \text{ECE}_{15} = \mathbf{0.0087}$ [95% cluster CI: $0.0048, 0.0139$], Brier $\mathbf{0.0919}$ ($\text{BSS} = 0.261$), NLL $\mathbf{0.2997}$, logistic calibration slope $\mathbf{0.997}$.

---

## Quickstart: Single-Command Inference

### 1. Installation
```bash
git clone https://github.com/MohammadHasannezhad/SurfPLM-EGNN.git
cd SurfPLM-EGNN
pip install -r requirements.txt
```

### 2. Predict Interface Sites on Any Monomer PDB / mmCIF / AlphaFold2 Model
The repository ships with the self-contained **0.77 MB 5-fold deployment checkpoint** (`checkpoints/surfplm_egnn_650m_compact_plus_5fold.pt`) containing all five folded dual-Ridge projectors and all five trained 20,172-parameter GNN fold weights.

```bash
# Experimental PDB / mmCIF monomer (CPU or GPU auto-detected)
python predict.py --pdb pymol/case1_bound_2ehbA_pred.pdb --chain A --out outputs/ --verify-e3

# AlphaFold2 predicted structure (adds pLDDT confidence warnings for flexible pLDDT < 70 loops)
python predict.py --pdb path/to/AF-P12345-F1.pdb --chain A --out outputs/ --is-alphafold
```

This generates:
- `outputs/<name>_chain<X>_predictions.csv` — calibrated residue probabilities and binary site calls ($\tau^* = 0.28$)
- `outputs/<name>_chain<X>_surfplm.pdb` — B-factor-encoded PDB ready for PyMOL (`spectrum b, blue_white_red, minimum=5, maximum=75`)

---

## Repository Structure

```text
SurfPLM-EGNN/
├── predict.py                                      # Standalone zero-MSA CLI predictor (PDB / mmCIF / AlphaFold2)
├── checkpoints/
│   └── surfplm_egnn_650m_compact_plus_5fold.pt     # Portable 0.77 MB 5-fold deployment checkpoint (Ridge + 5x 20K GNN)
├── scripts/
│   ├── step6_build_graphppis_benchmark.py          # Official GraphPPIS FASTA/PDB builder + ESM-2 150M
│   ├── step7_train_eval_graphppis.py               # ESM-2 150M baseline & end-to-end scaling (Table S2)
│   ├── step8_surfplm_compact_plus.py               # ESM-2 150M Compact+ 4H-JK benchmark (Table 2, Table S2)
│   ├── step9a_build_esm650m_on_D.py                # Full 741-chain ESM-2 650M dataset builder (Table 1)
│   ├── step9b_train_eval_esm650m.py                # Exact sufficient-stats cross-fitting + 650M training (Tables 2-3, 7)
│   ├── step10_generate_paper_figures.py            # Generates Figures 2-5 & PyMOL B-factor PDBs
│   ├── step11_reviewer_audit.py                    # Paired Bound-Apo 31, Seq-ID, Calibration & Multi-Scale audits (Tables 4, 6, S6-S7)
│   ├── step12a_domain_homology_audit.py            # EBI SIFTS CATH/Pfam & Local BLOSUM62 SW homology audit (Table 5A, S8)
│   └── step12b_alphafold2_benchmark_and_ckpt.py    # Portable checkpoint export + zero-shot AlphaFold2 benchmark (Table 5B, S9)
├── results/                                        # Archived raw JSON benchmark & statistical audit outputs
├── pymol/                                          # B-factor-encoded PDBs (2ehbA, 1shuX, 3cqcA) + render_cases.pml
├── figures/                                        # Curated publication figures & TOC graphic
├── docs/REPRODUCIBILITY.md                         # Complete table-by-table reproduction guide
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for step-by-step instructions to reproduce every table and figure from scratch.

---

## Citation

If you find **SurfPLM-EGNN-Compact+** useful in your research, please cite:

```bibtex
@article{hasannezhad2026surfplm,
  title   = {SurfPLM-EGNN: Ultra-Lightweight E(3)-Invariant Protein Interface Prediction Without Multiple Sequence Alignments},
  author  = {Hasannezhad Soufyani, Mohammad},
  journal = {Journal of Chemical Information and Modeling (Submitted)},
  year    = {2026}
}
```
