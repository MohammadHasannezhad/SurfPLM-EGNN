# Reproducibility Guide — SurfPLM-EGNN-Compact+

This guide maps every script in `scripts/` to the exact tables and figures reported in the manuscript and Supporting Information.

## 1. Fast Verification Using Pre-Trained Checkpoint (~6 s/protein on CPU)

You do **not** need to re-extract embeddings for all 741 proteins to test SurfPLM-EGNN-Compact+. Use the bundled 0.77 MB 5-fold checkpoint directly:

```bash
python predict.py --pdb pymol/case1_bound_2ehbA_pred.pdb --chain A --out outputs/ --verify-e3
```

## 2. Full Pipeline Reproduction (Manuscript Tables & Figures)

| Script | Purpose | Manuscript Artifacts | Approx. CPU Time |
| :--- | :--- | :--- | :--- |
| `scripts/step6_build_graphppis_benchmark.py` | Downloads official GraphPPIS splits & PDBs; extracts ESM-2 150M embeddings | Table 1, Table S2 | ~12 min |
| `scripts/step7_train_eval_graphppis.py` | Trains 1D linear, MLP, Compact (7.5K) & end-to-end Full (86K) on ESM-2 150M | Fig. 3C, Table S2 | ~35 min |
| `scripts/step8_surfplm_compact_plus.py` | Trains 4H-JK Compact+ (20K) & Subspace (+PCA24) on ESM-2 150M | Table 2, Fig. 2, Table S2 | ~75 min |
| `scripts/step9a_build_esm650m_on_D.py` | Extracts frozen ESM-2 650M embeddings across all 741 chains (`Train_335`, `Test_60`, `UBtest_31`, `Test_315`) | Table 1, Table 7 | ~72 min (CPU) / ~2 min (GPU) |
| `scripts/step9b_train_eval_esm650m.py` | Exact float64 sufficient-stats cross-fitting + 5-fold training of Linear, No-3D, `d=28` (20K), `d=36` (31K), Ensemble (51K) | Tables 2, 3, 7; Tables S3–S5 | ~90 min (all 4 models; ~25 min flagship only) |
| `scripts/step10_generate_paper_figures.py` | Generates ROC/PR, SOTA/Scaling, Paired Ablation, Stratification/Calibration plots & PyMOL case-study PDBs | Figs. 2–5, PyMOL files | ~20 s |
| `scripts/step11_reviewer_audit.py` | Exact matched 31-protein Bound–Apo test, global sequence-identity audit, calibration suite, & multi-scale Ridge ablation | Tables 4, 6; Tables S6–S7 | ~2.7 min |
| `scripts/step12a_domain_homology_audit.py` | EBI PDBe SIFTS CATH/Pfam fold & domain homology audit + Local BLOSUM62 Smith–Waterman audit | Table 5A, Table S8 | ~1–4 min |
| `scripts/step12b_alphafold2_benchmark_and_ckpt.py` | Exports portable 0.77 MB 5-fold checkpoint + zero-shot AlphaFold2 DB benchmark (`RMSD`/`pLDDT` stratification) | Table 5B, Table 6, Table S9 | ~28 min (first run) / ~30 s (cached) |

## 3. Archived Raw Audit Outputs

All raw JSON outputs from our manuscript runs are archived in `results/` so reviewers can verify every reported metric, $p$-value, bootstrap confidence interval, and stratification stratum directly without retraining.

## 4. PyMOL 3D Surface Rendering (Figure 6)

Open PyMOL in the `pymol/` directory and run:

```text
@render_cases.pml
```

This loads `2ehbA` (`Test_60` bound showcase), `1shuX` (`UBtest_31` unbound apo showcase), and `3cqcA` (`Test_60` challenging multi-patch case) with continuous blue–white–red predicted surfaces (`spectrum b, blue_white_red, minimum=5, maximum=75`) paired with experimental ground-truth interfaces (forest green on gray).
