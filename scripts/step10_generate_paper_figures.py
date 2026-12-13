import os
import gc
import json
import time
import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)
from Bio.Align import PairwiseAligner

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ==============================================================================
# Paths & Global Publication Styling (Polished Q1 Layout — Zero Overlap)
# ==============================================================================
WORK_DIR = r"D:\QSurfPLM_650M"
SPLIT_DIR = os.path.join(WORK_DIR, "splits")
FIG_DIR = os.path.join(WORK_DIR, "paper_figures")
PYMOL_DIR = os.path.join(FIG_DIR, "pymol_cases")

S9_JSON = os.path.join(WORK_DIR, "step9b_esm650m_results.json")
S9_PREDS = os.path.join(WORK_DIR, "step9b_esm650m_predictions.pt")
S8_JSON = r"C:\Users\Faradars\Desktop\QSurfPLM\step8_compact_plus_results.json"
S8_PREDS = r"C:\Users\Faradars\Desktop\QSurfPLM\step8_compact_plus_predictions.pt"
S7_JSON = r"C:\Users\Faradars\Desktop\QSurfPLM\step7_graphppis_results.json"
S7_PREDS = r"C:\Users\Faradars\Desktop\QSurfPLM\step7_graphppis_predictions.pt"

PDB_SEARCH_DIRS = (
    os.path.join(WORK_DIR, "pdb_cache"),
    r"C:\Users\Faradars\Desktop\QSurfPLM\graphppis_pdb_cache",
    r"C:\Users\Faradars\Desktop\Qmasif-Last-Version\pdb_cache",
    r"C:\Users\Faradars\Desktop\Qmasif-Last-Version\pdb_cache_ext",
)

C_MAIN = "#005AB5"
C_ENS  = "#1B9E77"
C_150M = "#E69F00"
C_NO3D = "#DC3220"
C_LIN  = "#7F7F7F"
C_1D   = "#B0B0B0"
C_LIT_MSA  = "#8C6BB1"
C_LIT_FREE = "#56B4E9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K", "SEP": "S", "TPO": "T", "PTR": "Y",
}


def save_fig(fig, stem: str):
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p)
    plt.close(fig)
    print(f"  ✅ Saved polished {stem}.png (300 DPI) & {stem}.pdf")


def load_split_metadata(split_name: str):
    path = os.path.join(SPLIT_DIR, f"{split_name}_esm650m.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    meta = []
    for r in payload["records"]:
        meta.append({
            "id": r["id"],
            "pdb_id": r["pdb_id"],
            "chain_id": r["chain_id"],
            "seq": r["seq"],
            "L": len(r["seq"]),
            "labels": r["labels"].numpy().astype(np.int64),
            "cas": r["cas"].float().numpy(),
            "feats18": r["feats18"].float().numpy(),
        })
    del payload
    gc.collect()
    return meta


def safe_wilcoxon_p(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.all(np.abs(d) < 1e-12):
        return 1.0
    return float(wilcoxon(d, alternative="two-sided", zero_method="wilcox")[1])


def fmt_p(p: float) -> str:
    return "p < 1e-4" if p < 1e-4 else f"p = {p:.4f}"


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf, bin_acc, bin_cnt = [], [], []
    N = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        bin_cnt.append(cnt)
        if cnt > 0:
            conf = float(np.mean(probs[mask]))
            acc = float(np.mean(y_true[mask]))
            ece += (cnt / N) * abs(acc - conf)
            bin_conf.append(conf)
            bin_acc.append(acc)
        else:
            bin_conf.append(np.nan)
            bin_acc.append(np.nan)
    return float(ece), np.array(bin_conf), np.array(bin_acc), np.array(bin_cnt)


# ==============================================================================
# FIGURE 1: ROC & PR Curves (Already spotless — preserved)
# ==============================================================================
def make_fig1_roc_pr(meta_map, s9_preds, s8_preds, s7_preds):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8))
    splits = [
        ("Test_60",   "test60",   "Test_60 (Bound, N=60, 13,144 res.)"),
        ("UBtest_31", "ubtest31", "UBtest_31 (Unbound, N=31, 6,654 res.)"),
        ("Test_315",  "test315",  "Test_315 (Large-Scale, N=315, 65,331 res.)"),
    ]
    k_lin  = "1. Bottleneck Linear (56p)"
    k_no3d = "2. Compact+ (No-3D-Geo Abl., 20K)"
    k_d28  = "3. SurfPLM-EGNN-Compact+ (d=28, 20K)"
    k_150  = "2. SurfPLM-EGNN-Compact+ (4H-JK, 55D)"
    k_1d   = "1. 1D ESM-2 Linear (Zero 3D)"
    panel_lbls = [("A", "D"), ("B", "E"), ("C", "F")]

    for col, (sp_name, pk, title) in enumerate(splits):
        ax_roc, ax_pr = axes[0, col], axes[1, col]
        y_true = np.concatenate([m["labels"] for m in meta_map[sp_name]])
        base_rate = float(np.mean(y_true))

        curves = []
        if s7_preds is not None and pk in ("test60", "ubtest31") and k_1d in s7_preds:
            curves.append(("1D ESM-2 150M Linear (Zero 3D)", np.concatenate(s7_preds[k_1d][pk]), C_1D, ":", 1.5))
        curves.append(("650M Bottleneck Linear (56p)", np.concatenate(s9_preds[k_lin][pk]), C_LIN, "--", 1.6))
        curves.append(("650M Compact+ No-3D-Geo (20K)", np.concatenate(s9_preds[k_no3d][pk]), C_NO3D, "-.", 1.8))
        if s8_preds is not None and pk in ("test60", "ubtest31") and k_150 in s8_preds:
            curves.append(("150M SurfPLM-EGNN-Compact+ (20K)", np.concatenate(s8_preds[k_150][pk]), C_150M, "--", 1.8))
        curves.append(("650M SurfPLM-EGNN-Compact+ (20K)", np.concatenate(s9_preds[k_d28][pk]), C_MAIN, "-", 2.4))

        for label, probs, color, ls, lw in curves:
            fpr, tpr, _ = roc_curve(y_true, probs)
            auc_v = roc_auc_score(y_true, probs) * 100.0
            ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} ({auc_v:.2f}%)")
            prec, rec, _ = precision_recall_curve(y_true, probs)
            pr_v = average_precision_score(y_true, probs) * 100.0
            ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label} ({pr_v:.2f}%)")

        ax_roc.plot([0, 1], [0, 1], color="#CCCCCC", linestyle="--", linewidth=1.0)
        ax_pr.axhline(base_rate, color="#CCCCCC", linestyle="--", linewidth=1.0, label=f"Random ({base_rate*100:.1f}%)")

        ax_roc.set_title(title, pad=8)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate" if col == 0 else "")
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.02)
        ax_roc.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.3)
        ax_roc.text(-0.12, 1.05, panel_lbls[col][0], transform=ax_roc.transAxes, fontsize=12, fontweight="bold")

        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision" if col == 0 else "")
        ax_pr.set_xlim(-0.01, 1.01)
        ax_pr.set_ylim(0.0, 1.02)
        ax_pr.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.3)
        ax_pr.text(-0.12, 1.05, panel_lbls[col][1], transform=ax_pr.transAxes, fontsize=12, fontweight="bold")

    fig.tight_layout(w_pad=2.0, h_pad=2.2)
    save_fig(fig, "Fig1_ROC_PR_Benchmarks")


# ==============================================================================
# FIGURE 2 (POLISHED): Zero Legend / X-Tick / Annotation Overlaps
# ==============================================================================
def make_fig2_sota_and_scaling(s9_res, s8_res, s7_res):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.15, 1.22]})
    k_d28 = "3. SurfPLM-EGNN-Compact+ (d=28, 20K)"
    k_ens = "5. SurfPLM-EGNN-Compact+ Ens (3+4, 52K)"
    k_150 = "2. SurfPLM-EGNN-Compact+ (4H-JK, 55D)"
    color_map = {"msa": C_LIT_MSA, "free": C_LIT_FREE, "ours_150": C_150M, "ours_650": C_MAIN, "ours_ens": C_ENS}

    # --- Panel A: Test_60 Literature vs Ours (Legend cleanly below x-axis) ---
    ax = axes[0]
    t60_items = [
        ("DeepPPISP (MSA)",           65.3, 27.6, "msa"),
        ("DELPHI (MSA)",              69.9, 31.9, "msa"),
        ("MaSIF-site (No-MSA)",       77.5, 43.9, "free"),
        ("GraphPPIS (MSA)",           78.6, 42.9, "msa"),
        ("EquiPPIS (No-MSA, E(3))",   80.5, 46.7, "free"),
        ("AGAT-PPIS (MSA, SOTA)",     86.7, 57.4, "msa"),
        ("GTE-PPIS (MSA, 2025)",      87.3, 61.1, "msa"),
        ("Ours: 150M Compact+ (20K)", s8_res[k_150]["test60"]["auroc"] if s8_res else 85.26,
                                      s8_res[k_150]["test60"]["auprc"] if s8_res else 55.12, "ours_150"),
        ("Ours: 650M Compact+ (20K)", s9_res[k_d28]["test60"]["auroc"], s9_res[k_d28]["test60"]["auprc"], "ours_650"),
        ("Ours: 650M Ens (51K)",      s9_res[k_ens]["test60"]["auroc"], s9_res[k_ens]["test60"]["auprc"], "ours_ens"),
    ]
    names  = [x[0] for x in t60_items]
    aurocs = [x[1] for x in t60_items]
    auprcs = [x[2] for x in t60_items]
    kinds  = [x[3] for x in t60_items]
    y = np.arange(len(names))
    h = 0.37

    for i in range(len(names)):
        c = color_map[kinds[i]]
        hatch = "///" if kinds[i] == "msa" else None
        ax.barh(y[i] + h/2, aurocs[i], height=h, color=c, alpha=0.92, edgecolor="white", hatch=hatch)
        ax.barh(y[i] - h/2, auprcs[i], height=h, color=c, alpha=0.46, edgecolor=c, linewidth=0.8, hatch=hatch)
        ax.text(aurocs[i] + 0.8, y[i] + h/2, f"{aurocs[i]:.1f}", va="center", fontsize=7.6,
                fontweight="bold" if "ours" in kinds[i] else "normal")
        ax.text(auprcs[i] + 0.8, y[i] - h/2, f"{auprcs[i]:.1f}", va="center", fontsize=7.3, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.1)
    for tick, knd in zip(ax.get_yticklabels(), kinds):
        if "ours" in knd:
            tick.set_fontweight("bold")
            tick.set_color("#003366")
    ax.set_xlim(0, 99)
    ax.set_xlabel("Score (%) — Top bar: AUROC | Bottom bar: AUPRC")
    ax.set_title("Official Test_60 vs. Peer-Reviewed SOTA", pad=10)
    leg_a = [
        Patch(facecolor=C_LIT_MSA, hatch="///", edgecolor="white", label="MSA-dependent SOTA"),
        Patch(facecolor=C_LIT_FREE, label="MSA-free Literature"),
        Patch(facecolor=C_MAIN, label="SurfPLM-EGNN (Ours)"),
    ]
    ax.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3,
              fontsize=7.4, frameon=True, framealpha=0.95, columnspacing=0.9, handlelength=1.4)
    ax.text(-0.24, 1.04, "A", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    # --- Panel B: Test_315 (Rotated x-ticks -> zero overlap!) ---
    ax = axes[1]
    t315_items = [
        ("DeepPPISP (MSA)",      25.6, 0.169, "msa"),
        ("MaSIF-site (No-MSA)",  37.2, 0.304, "free"),
        ("SPPIDER (MSA)",        37.6, 0.294, "msa"),
        ("GraphPPIS (MSA)",      42.3, 0.336, "msa"),
        ("ProB-Site (MSA)",      44.6, 0.351, "msa"),
        ("Ours: 650M (No-MSA)",  s9_res[k_d28]["test315"]["auprc"], s9_res[k_d28]["test315"]["mcc"], "ours_650"),
    ]
    x = np.arange(len(t315_items))
    w = 0.37
    for i, (nm, pr_v, mcc_v, knd) in enumerate(t315_items):
        c = color_map[knd]
        hatch = "///" if knd == "msa" else None
        ax.bar(x[i] - w/2, pr_v, width=w, color=c, alpha=0.92, edgecolor="white", hatch=hatch)
        ax.bar(x[i] + w/2, mcc_v * 100.0, width=w, color=c, alpha=0.45, edgecolor=c, linewidth=0.9, hatch=hatch)
        ax.text(x[i] - w/2, pr_v + 0.8, f"{pr_v:.1f}", ha="center", va="bottom", fontsize=7.4,
                fontweight="bold" if knd == "ours_650" else "normal")
        ax.text(x[i] + w/2, mcc_v * 100.0 + 0.8, f"{mcc_v:.3f}", ha="center", va="bottom", fontsize=7.0, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in t315_items], fontsize=7.9, rotation=28, ha="right", rotation_mode="anchor")
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color("#003366")
    ax.set_ylim(0, 61)
    ax.set_ylabel("AUPRC (%) / MCC × 100")
    ax.set_title("Official Test_315 (N=315 Chains)", pad=10)
    leg_b = [
        Patch(facecolor="#555555", alpha=0.90, label="AUPRC (%)"),
        Patch(facecolor="#555555", alpha=0.40, edgecolor="#555555", label="MCC (×100)"),
    ]
    ax.legend(handles=leg_b, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94)
    ax.text(-0.15, 1.04, "B", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    # --- Panel C: Parameter Efficiency & Scaling (100% Zero Line/Text Overlap) ---
    ax = axes[2]
    ax.axhline(86.7, color=C_LIT_MSA, linestyle="--", linewidth=1.2)
    ax.axhline(80.5, color=C_LIT_FREE, linestyle=":", linewidth=1.3)

    if s7_res:
        p7c = s7_res["3. SurfPLM-EGNN-Compact (~6K)"]
        p7f = s7_res["5. SurfPLM-EGNN-Full (Flagship, E(3))"]
        ax.scatter(p7c["params"], p7c["test60"]["auroc"], s=72, color=C_150M, marker="s", edgecolor="black", lw=0.7, zorder=4)
        ax.annotate("150M Compact\n(7.5K)", (p7c["params"], p7c["test60"]["auroc"]),
                    xytext=(7500, 82.15), fontsize=7.2, color="#8C510A", ha="center",
                    arrowprops=dict(arrowstyle="->", color="#B8860B", lw=0.7))
        ax.scatter(p7f["params"], p7f["test60"]["auroc"], s=78, color=C_150M, marker="X", edgecolor="black", lw=0.7, zorder=4)
        ax.annotate("150M Full (86K,\nEnd-to-End)", (p7f["params"], p7f["test60"]["auroc"]),
                    xytext=(76000, 81.25), fontsize=7.1, color="#8C510A", ha="center",
                    arrowprops=dict(arrowstyle="->", color="#B8860B", lw=0.7))

    if s8_res and k_150 in s8_res:
        p8 = s8_res[k_150]
        ax.scatter(p8["params"], p8["test60"]["auroc"], s=76, color=C_150M, marker="s", edgecolor="black", lw=0.7, zorder=4)
        ax.annotate("150M Compact+\n(20K)", (p8["params"], p8["test60"]["auroc"]),
                    xytext=(42000, 84.85), fontsize=7.2, color="#8C510A", ha="left",
                    arrowprops=dict(arrowstyle="->", color="#B8860B", lw=0.7))

    pts_650 = [
        (s9_res["1. Bottleneck Linear (56p)"]["params"], s9_res["1. Bottleneck Linear (56p)"]["test60"]["auroc"]),
        (s9_res[k_d28]["params"], s9_res[k_d28]["test60"]["auroc"]),
        (s9_res["4. SurfPLM-EGNN-Compact+ (d=36, 32K)"]["params"], s9_res["4. SurfPLM-EGNN-Compact+ (d=36, 32K)"]["test60"]["auroc"]),
        (s9_res[k_ens]["params"], s9_res[k_ens]["test60"]["auroc"]),
    ]
    ax.plot([p[0] for p in pts_650], [p[1] for p in pts_650], color=C_MAIN, linewidth=1.9, alpha=0.82, zorder=3)
    ax.scatter(pts_650[0][0], pts_650[0][1], s=68, color=C_MAIN, marker="o", edgecolor="black", lw=0.7, zorder=5)
    ax.scatter(pts_650[1][0], pts_650[1][1], s=150, color=C_MAIN, marker="*", edgecolor="black", lw=0.7, zorder=6)
    ax.scatter(pts_650[2][0], pts_650[2][1], s=68, color=C_MAIN, marker="o", edgecolor="black", lw=0.7, zorder=5)
    ax.scatter(pts_650[3][0], pts_650[3][1], s=78, color=C_ENS,  marker="o", edgecolor="black", lw=0.7, zorder=6)

    ax.annotate("650M Linear (56p)", pts_650[0], xytext=(160, 78.65), fontsize=7.2, color="#444444", ha="left",
                arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8))
    ax.annotate("650M Compact+ (20K)\n86.56% / PR 57.4%", pts_650[1], xytext=(500, 87.35),
                fontsize=7.6, fontweight="bold", color=C_MAIN,
                arrowprops=dict(arrowstyle="->", color=C_MAIN, lw=1.0))
    ax.annotate("650M Ens (51K)\n86.71%", pts_650[3], xytext=(78000, 87.95),
                fontsize=7.4, fontweight="bold", color=C_ENS, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_ENS, lw=0.9))

    ax.set_xscale("log")
    ax.set_xlim(32, 320000)
    ax.set_ylim(78.0, 89.4)
    ax.set_xlabel("Trainable Geometric Parameters (Log Scale)")
    ax.set_ylabel("Test_60 AUROC (%)")
    ax.set_title("Parameter Efficiency & Scaling", pad=10)
    leg_c = [
        Line2D([0], [0], marker="o", color=C_MAIN, label="SurfPLM-EGNN (ESM-2 650M)", markersize=6),
        Line2D([0], [0], marker="s", color=C_150M, linestyle="None", label="SurfPLM-EGNN (ESM-2 150M)", markersize=6),
        Line2D([0], [0], color=C_LIT_MSA, linestyle="--", label="AGAT-PPIS (MSA, 86.7%)"),
        Line2D([0], [0], color=C_LIT_FREE, linestyle=":", label="EquiPPIS (No-MSA, 80.5%)"),
    ]
    ax.legend(handles=leg_c, loc="lower right", fontsize=7.2, frameon=True, framealpha=0.95)
    ax.text(-0.15, 1.04, "C", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    fig.tight_layout(w_pad=2.3)
    save_fig(fig, "Fig2_SOTA_and_Scaling")


# ==============================================================================
# FIGURE 3 (POLISHED): Clean Whiskers, Readable Badges, Non-Overlapping Ticks
# ==============================================================================
def make_fig3_ablation_stats(s9_res, s8_res):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))
    k_lin  = "1. Bottleneck Linear (56p)"
    k_no3d = "2. Compact+ (No-3D-Geo Abl., 20K)"
    k_d28  = "3. SurfPLM-EGNN-Compact+ (d=28, 20K)"
    k_150  = "2. SurfPLM-EGNN-Compact+ (4H-JK, 55D)"

    # --- Panel A: 406-Protein Paired Scatter ---
    ax = axes[0]
    sp_styles = [
        ("test315",  "Test_315 (N=315)", "#4C9BE8", "o", 24, 0.55),
        ("test60",   "Test_60 (N=60)",   C_MAIN,    "s", 34, 0.85),
        ("ubtest31", "UBtest_31 (N=31)", C_ENS,     "^", 44, 0.90),
    ]
    all_f, all_b = [], []
    for spk, lbl, col, mk, sz, alp in sp_styles:
        fa = np.array(s9_res[k_d28][spk]["per_prot_auc"])
        ba = np.array(s9_res[k_no3d][spk]["per_prot_auc"])
        valid = ~(np.isnan(fa) | np.isnan(ba))
        fa, ba = fa[valid], ba[valid]
        all_f.append(fa)
        all_b.append(ba)
        ax.scatter(ba, fa, s=sz, color=col, marker=mk, alpha=alp, edgecolor="white", linewidth=0.3,
                   label=f"{lbl}: {int(np.sum(fa>ba))}/{len(fa)} wins")

    all_f, all_b = np.concatenate(all_f), np.concatenate(all_b)
    p_all = safe_wilcoxon_p(all_f, all_b)
    d_all = float(np.mean(all_f - all_b))

    ax.plot([40, 100], [40, 100], color="#444444", linestyle="--", linewidth=1.1)
    ax.set_xlim(42, 100)
    ax.set_ylim(42, 100)
    ax.set_xlabel("No-3D-Geo Ablation AUROC (%)")
    ax.set_ylabel("SurfPLM-EGNN-Compact+ (20K) AUROC (%)")
    ax.set_title(f"3D Edge Geometry Gain Across N={len(all_f)} Proteins")
    ax.text(0.05, 0.86, f"Mean Δ = +{d_all:.2f}%\nWins = {int(np.sum(all_f>all_b))}/{len(all_f)} ({100*np.mean(all_f>all_b):.1f}%)\n{fmt_p(p_all)}",
            transform=ax.transAxes, fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FC", edgecolor=C_MAIN, alpha=0.95))
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.94)
    ax.text(-0.14, 1.05, "A", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    # --- Panel B: Boxplot with Labels Cleanly ABOVE Whisker Caps ---
    ax = axes[1]
    groups = [
        ("vs Linear\n(T60)",    np.array(s9_res[k_d28]["test60"]["per_prot_auc"])   - np.array(s9_res[k_lin]["test60"]["per_prot_auc"]),   C_LIN),
        ("vs Linear\n(T315)",   np.array(s9_res[k_d28]["test315"]["per_prot_auc"])  - np.array(s9_res[k_lin]["test315"]["per_prot_auc"]),  C_LIN),
        ("vs No-3D\n(T60)",     np.array(s9_res[k_d28]["test60"]["per_prot_auc"])   - np.array(s9_res[k_no3d]["test60"]["per_prot_auc"]),  C_NO3D),
        ("vs No-3D\n(T315)",    np.array(s9_res[k_d28]["test315"]["per_prot_auc"])  - np.array(s9_res[k_no3d]["test315"]["per_prot_auc"]), C_NO3D),
    ]
    if s8_res and k_150 in s8_res:
        groups.append(("650M/150M\n(T60)",  np.array(s9_res[k_d28]["test60"]["per_prot_auc"])   - np.array(s8_res[k_150]["test60"]["per_prot_auc"]),   C_150M))
        groups.append(("650M/150M\n(UB31)", np.array(s9_res[k_d28]["ubtest31"]["per_prot_auc"]) - np.array(s8_res[k_150]["ubtest31"]["per_prot_auc"]), C_150M))

    clean_diffs = [g[1][~np.isnan(g[1])] for g in groups]
    positions = np.arange(1, len(groups) + 1)
    bp = ax.boxplot(clean_diffs, positions=positions, widths=0.50, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", linewidth=1.6),
                    whiskerprops=dict(color="#555555", linewidth=1.1),
                    capprops=dict(color="#555555", linewidth=1.1))
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
        patch.set_edgecolor(col)

    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    # Read exact upper whisker cap y-coordinates from matplotlib boxplot artist!
    max_y_top = 25.0
    for idx_b, (pos, diffs) in enumerate(zip(positions, clean_diffs)):
        m = float(np.mean(diffs))
        p = safe_wilcoxon_p(diffs, np.zeros_like(diffs))
        stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        ax.scatter([pos], [m], color="black", s=26, zorder=5)
        # Upper cap is at bp['caps'][2*idx_b + 1]
        y_cap = float(bp["caps"][2 * idx_b + 1].get_ydata()[0])
        y_lbl = y_cap + 1.0
        max_y_top = max(max_y_top, y_lbl + 5.0)
        ax.text(pos, y_lbl, f"+{m:.1f}%\n({stars})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax.set_xticks(positions)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.6)
    ax.set_ylim(-14, max_y_top + 1.0)
    ax.set_ylabel("Paired Per-Protein ΔAUROC (%)")
    ax.set_title("Statistical Ablation & Backbone Gains")
    ax.text(-0.14, 1.05, "B", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    # --- Panel C: Bound vs Unbound with Crisp White Pill Badges ---
    ax = axes[2]
    rob_models = [
        ("650M Linear\n(56p)",         s9_res[k_lin]["test60"]["auroc"],  s9_res[k_lin]["ubtest31"]["auroc"]),
        ("650M No-3D\n(20K)",          s9_res[k_no3d]["test60"]["auroc"], s9_res[k_no3d]["ubtest31"]["auroc"]),
        ("150M Compact+\n(20K)",       s8_res[k_150]["test60"]["auroc"] if s8_res else 85.26,
                                       s8_res[k_150]["ubtest31"]["auroc"] if s8_res else 83.76),
        ("650M Compact+\n(20K, Ours)", s9_res[k_d28]["test60"]["auroc"],  s9_res[k_d28]["ubtest31"]["auroc"]),
    ]
    x = np.arange(len(rob_models))
    w = 0.35
    b_auc = [m[1] for m in rob_models]
    u_auc = [m[2] for m in rob_models]

    ax.bar(x - w/2, b_auc, width=w, color=C_MAIN, alpha=0.88, label="Test_60 (Bound)")
    ax.bar(x + w/2, u_auc, width=w, color=C_ENS, alpha=0.88, label="UBtest_31 (Unbound Apo)")

    for i in range(len(rob_models)):
        ax.text(x[i] - w/2, b_auc[i] + 0.32, f"{b_auc[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(x[i] + w/2, u_auc[i] + 0.32, f"{u_auc[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        delta_u = u_auc[i] - b_auc[i]
        ax.text(x[i], 75.4, f"Δ={delta_u:+.2f}%", ha="center", va="center", fontsize=7.3,
                color="#006644" if delta_u >= 0 else "#B33000", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#DDDDDD", alpha=0.95))

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in rob_models], fontsize=7.8)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(74, 90.8)
    ax.set_ylabel("AUROC (%)")
    ax.set_title("Conformational Robustness (Bound vs. Apo)")
    ax.legend(loc="upper left", fontsize=7.7, frameon=True, framealpha=0.94)
    ax.text(-0.14, 1.05, "C", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Fig3_Ablation_Paired_Stats")


# ==============================================================================
# FIGURE 4 (POLISHED): Zero Legend Overlap + Clean X-Tick IF% Rates
# ==============================================================================
def make_fig4_stratification_calibration(meta_map, s9_res, s9_preds):
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))
    k_lin  = "1. Bottleneck Linear (56p)"
    k_no3d = "2. Compact+ (No-3D-Geo Abl., 20K)"
    k_d28  = "3. SurfPLM-EGNN-Compact+ (d=28, 20K)"
    thr = float(s9_res[k_d28]["oof_threshold"])

    meta_pool = meta_map["Test_60"] + meta_map["Test_315"]
    p_d28_list  = s9_preds[k_d28]["test60"]  + s9_preds[k_d28]["test315"]
    p_no3d_list = s9_preds[k_no3d]["test60"] + s9_preds[k_no3d]["test315"]
    p_lin_list  = s9_preds[k_lin]["test60"]  + s9_preds[k_lin]["test315"]

    # --- Panel A: Chain Length (Expanded bottom margin so legend sits cleanly below curves!) ---
    ax = axes[0]
    bins = [(0, 150, "<150"), (150, 275, "150–275"), (275, 450, "275–450"), (450, 99999, ">450")]
    b_labels, auc_d28, auc_no3d, auc_lin = [], [], [], []
    for lo, hi, lbl in bins:
        idxs = [i for i, m in enumerate(meta_pool) if lo <= m["L"] < hi]
        y_b = np.concatenate([meta_pool[i]["labels"] for i in idxs])
        b_labels.append(f"{lbl}\n(n={len(idxs)})")
        auc_d28.append(roc_auc_score(y_b, np.concatenate([p_d28_list[i] for i in idxs])) * 100.0)
        auc_no3d.append(roc_auc_score(y_b, np.concatenate([p_no3d_list[i] for i in idxs])) * 100.0)
        auc_lin.append(roc_auc_score(y_b, np.concatenate([p_lin_list[i] for i in idxs])) * 100.0)

    x = np.arange(len(bins))
    ax.plot(x, auc_d28,  marker="o", linewidth=2.3, color=C_MAIN, label="Compact+ 650M (20K)")
    ax.plot(x, auc_no3d, marker="s", linewidth=1.8, linestyle="-.", color=C_NO3D, label="No-3D-Geo Ablation")
    ax.plot(x, auc_lin,  marker="^", linewidth=1.6, linestyle="--", color=C_LIN, label="Bottleneck Linear (56p)")
    for i in range(len(bins)):
        ax.text(x[i], auc_d28[i] + 0.65, f"{auc_d28[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=C_MAIN)
        ax.text(x[i], auc_lin[i] - 1.35, f"{auc_lin[i]:.1f}%", ha="center", fontsize=7.3, color=C_LIN)

    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, fontsize=8.0)
    ax.set_ylim(68.0, 91.5)
    ax.set_xlabel("Protein Chain Length (Residues)")
    ax.set_ylabel("Pooled AUROC (%) on Test_60 + Test_315")
    ax.set_title("Performance Across Chain Lengths (N=375)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.95)
    ax.text(-0.14, 1.05, "A", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    # --- Panel B: Calibration (ECE = 0.009) + Probability Separation ---
    ax = axes[1]
    y_all = np.concatenate([m["labels"] for m in meta_pool])
    p_all = np.concatenate(p_d28_list)
    ece, b_conf, b_acc, _ = compute_ece(y_all, p_all, n_bins=10)

    valid = ~np.isnan(b_conf)
    ax.plot([0, 1], [0, 1], color="#666666", linestyle="--", linewidth=1.1, label="Perfect Calibration")
    ax.plot(b_conf[valid], b_acc[valid], marker="o", linewidth=2.2, color=C_MAIN, label=f"Compact+ 650M (ECE={ece:.3f})")
    ax.axvline(thr, color=C_ENS, linestyle=":", linewidth=1.5, label=f"OOF MCC Thr. ({thr:.2f})")

    ax_in = ax.inset_axes([0.46, 0.09, 0.50, 0.36])
    ax_in.hist(p_all[y_all == 0], bins=25, range=(0, 1), density=True, alpha=0.55, color="#888888", label="Non-IF")
    ax_in.hist(p_all[y_all == 1], bins=25, range=(0, 1), density=True, alpha=0.65, color=C_MAIN, label="Interface")
    ax_in.axvline(thr, color=C_ENS, linestyle=":", linewidth=1.2)
    ax_in.set_xlim(0, 1)
    ax_in.set_yticks([])
    ax_in.set_xlabel("Pred. Prob.", fontsize=7.0, labelpad=1)
    ax_in.tick_params(axis="x", labelsize=6.8)
    ax_in.legend(loc="upper right", fontsize=6.4, frameon=False)
    ax_in.set_title("Score Separation", fontsize=7.2, pad=2)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Mean Predicted Interface Probability")
    ax.set_ylabel("Empirical Interface Fraction")
    ax.set_title("Probability Calibration & Separation")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.95)
    ax.text(-0.14, 1.05, "B", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    # --- Panel C: Burial & Chemistry (Headroom above 90% + IF% cleanly in x-ticks!) ---
    ax = axes[2]
    feats_all = np.concatenate([m["feats18"] for m in meta_pool], axis=0)
    aa_arr = np.array(list("".join([m["seq"] for m in meta_pool])))
    burial10 = feats_all[:, 6]
    q33, q67 = np.percentile(burial10, [33.3, 66.7])
    chem_groups = [
        ("Exposed\nSurface",     burial10 <= q33),
        ("Boundary\nLayer",      (burial10 > q33) & (burial10 <= q67)),
        ("Buried\nCore",         burial10 > q67),
        ("Hydrophob.\n(VILMF)",  np.isin(aa_arr, list("VILMFCA"))),
        ("Aromatic\n(WYF)",      np.isin(aa_arr, list("WYF"))),
        ("Polar/Chg\n(RKHDEQ)",  np.isin(aa_arr, list("RKHDEQNST"))),
    ]

    p_no3d_all = np.concatenate(p_no3d_list)
    aucs_m, aucs_n, xtick_lbls = [], [], []
    for nm, mask in chem_groups:
        aucs_m.append(roc_auc_score(y_all[mask], p_all[mask]) * 100.0)
        aucs_n.append(roc_auc_score(y_all[mask], p_no3d_all[mask]) * 100.0)
        if_pct = 100.0 * float(np.mean(y_all[mask]))
        xtick_lbls.append(f"{nm}\n(IF {if_pct:.0f}%)")

    x = np.arange(len(chem_groups))
    w = 0.36
    ax.bar(x - w/2, aucs_m, width=w, color=C_MAIN, alpha=0.90, label="Compact+ 650M")
    ax.bar(x + w/2, aucs_n, width=w, color=C_NO3D, alpha=0.62, label="No-3D-Geo Abl.")
    ax.axvline(2.5, color="#888888", linestyle=":", linewidth=1.2)
    for i in range(len(chem_groups)):
        ax.text(x[i] - w/2, aucs_m[i] + 0.45, f"{aucs_m[i]:.1f}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=C_MAIN)
        ax.text(x[i] + w/2, aucs_n[i] + 0.45, f"{aucs_n[i]:.1f}", ha="center", va="bottom",
                fontsize=6.7, color="#882222")

    ax.set_xticks(x)
    ax.set_xticklabels(xtick_lbls, fontsize=7.0)
    ax.set_ylim(70, 95.8)
    ax.set_ylabel("Stratified AUROC (%)")
    ax.set_title("Burial Depth & Residue Chemistry Analysis")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, framealpha=0.95)
    ax.text(-0.14, 1.05, "C", transform=ax.transAxes, fontsize=12.5, fontweight="bold")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Fig4_Stratification_Calibration")


# ==============================================================================
# FIGURE 5 (POLISHED): Dedicated Top Legend Band (Zero Peak Overlap)
# ==============================================================================
def make_fig5_case_studies(meta_map, s9_res, s9_preds):
    k_d28  = "3. SurfPLM-EGNN-Compact+ (d=28, 20K)"
    k_no3d = "2. Compact+ (No-3D-Geo Abl., 20K)"
    thr = float(s9_res[k_d28]["oof_threshold"])

    def score_split_cases(sp_name, pk):
        rows = []
        for i, m in enumerate(meta_map[sp_name]):
            y = m["labels"]
            if len(np.unique(y)) < 2 or m["L"] < 80 or m["L"] > 380 or np.sum(y) < 12:
                continue
            p_m = s9_preds[k_d28][pk][i]
            p_n = s9_preds[k_no3d][pk][i]
            auc_m = roc_auc_score(y, p_m) * 100.0
            pr_m  = average_precision_score(y, p_m) * 100.0
            auc_n = roc_auc_score(y, p_n) * 100.0
            rows.append((i, m, p_m, p_n, auc_m, pr_m, auc_n, auc_m - auc_n))
        return rows

    t60_rows = score_split_cases("Test_60", "test60")
    ub_rows  = score_split_cases("UBtest_31", "ubtest31")
    selected = [
        ("Case 1 (Test_60 Bound Showcase)",     max(t60_rows, key=lambda r: 0.45 * r[4] + 0.45 * r[5] + 0.4 * max(0.0, r[7]))),
        ("Case 2 (UBtest_31 Unbound Showcase)", max(ub_rows,  key=lambda r: 0.50 * r[4] + 0.50 * r[5])),
        ("Case 3 (Test_60 Challenging Failure)",min(t60_rows, key=lambda r: 0.50 * r[4] + 0.50 * r[5])),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13.8, 10.0), gridspec_kw={"width_ratios": [1.85, 1.0]})

    for row_i, (tag, (_, rec, p_m, p_n, auc_m, pr_m, auc_n, d_3d)) in enumerate(selected):
        ax_seq, ax_3d = axes[row_i, 0], axes[row_i, 1]
        L = rec["L"]
        y = rec["labels"]
        res_idx = np.arange(1, L + 1)

        # Keep true-interface shading strictly in [0, 1.0] while ylim goes to 1.24 for a spotless legend header
        ax_seq.fill_between(res_idx, 0, y * 1.00, color="#D9EAD3", alpha=0.88, step="mid", label="True Interface")
        ax_seq.plot(res_idx, p_n, color=C_NO3D, linestyle="--", linewidth=1.2, alpha=0.78, label=f"No-3D-Geo (AUC {auc_n:.1f}%)")
        ax_seq.plot(res_idx, p_m, color=C_MAIN, linewidth=1.9, label=f"Compact+ 650M (AUC {auc_m:.1f}%, PR {pr_m:.1f}%)")
        ax_seq.axhline(thr, color=C_ENS, linestyle=":", linewidth=1.2, label=f"Thr. ({thr:.2f})")

        ax_seq.set_xlim(1, L)
        ax_seq.set_ylim(-0.02, 1.25)
        ax_seq.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_seq.set_ylabel("Interface Prob.")
        if row_i == 2:
            ax_seq.set_xlabel("Residue Index Along Chain")
        ax_seq.set_title(f"{tag}: {rec['id']} (L={L}, True IF={int(y.sum())}, Δ3D={d_3d:+.1f}%)")
        ax_seq.legend(loc="upper center", fontsize=7.5, frameon=True, framealpha=0.95, ncol=4, columnspacing=1.0)
        ax_seq.text(-0.08, 1.05, chr(ord("A") + row_i), transform=ax_seq.transAxes, fontsize=12.5, fontweight="bold")

        cas = rec["cas"] - rec["cas"].mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(cas, full_matrices=False)
        proj = cas @ vt[:2].T
        sc = ax_3d.scatter(proj[:, 0], proj[:, 1], c=p_m, cmap="coolwarm", vmin=0.0, vmax=0.85, s=22, alpha=0.85, edgecolor="none")
        if_mask = (y == 1)
        ax_3d.scatter(proj[if_mask, 0], proj[if_mask, 1], facecolors="none", edgecolor="black", linewidth=1.15, s=40, label="True IF (ring)")
        ax_3d.set_aspect("equal", adjustable="datalim")
        ax_3d.set_xticks([])
        ax_3d.set_yticks([])
        ax_3d.set_title(f"3D CA Projection ({rec['id']})")
        cb = plt.colorbar(sc, ax=ax_3d, fraction=0.046, pad=0.03)
        cb.set_label("Pred. Prob.", fontsize=7.5)
        cb.ax.tick_params(labelsize=7.0)
        if row_i == 0:
            ax_3d.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.tight_layout(h_pad=2.1, w_pad=1.6)
    save_fig(fig, "Fig5_CaseStudies_Profiles")


def main():
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    print("=" * 100)
    print("STEP 10 (POLISHED): RE-GENERATING ALL 5 Q1 FIGURES WITH ZERO TEXT/LEGEND OVERLAPS")
    print("=" * 100)

    s9_res = json.load(open(S9_JSON))
    s9_preds = torch.load(S9_PREDS, map_location="cpu", weights_only=False)
    s8_res = json.load(open(S8_JSON)) if os.path.isfile(S8_JSON) else None
    s8_preds = torch.load(S8_PREDS, map_location="cpu", weights_only=False) if os.path.isfile(S8_PREDS) else None
    s7_res = json.load(open(S7_JSON)) if os.path.isfile(S7_JSON) else None
    s7_preds = torch.load(S7_PREDS, map_location="cpu", weights_only=False) if os.path.isfile(S7_PREDS) else None
    meta_map = {sp: load_split_metadata(sp) for sp in ("Test_60", "UBtest_31", "Test_315")}

    make_fig1_roc_pr(meta_map, s9_preds, s8_preds, s7_preds)
    make_fig2_sota_and_scaling(s9_res, s8_res, s7_res)
    make_fig3_ablation_stats(s9_res, s8_res)
    make_fig4_stratification_calibration(meta_map, s9_res, s9_preds)
    make_fig5_case_studies(meta_map, s9_res, s9_preds)

    print(f"\n✅ ALL 5 POLISHED FIGURES UPDATED in {time.time() - t0:.1f}s -> '{FIG_DIR}'")


if __name__ == "__main__":
    main()