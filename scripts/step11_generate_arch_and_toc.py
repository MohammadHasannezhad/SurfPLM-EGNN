import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = r"D:\QSurfPLM_650M\paper_figures"

# Consistent Okabe-Ito publication palette matching Figs 1-5
C_MAIN = "#005AB5"
C_MAIN_LT = "#E8F1FA"
C_ENS  = "#1B9E77"
C_ENS_LT  = "#E6F5F0"
C_150M = "#E69F00"
C_150M_LT = "#FEF6E4"
C_PURP = "#6A3D9A"
C_PURP_LT = "#F3EDF8"
C_DARK = "#1F2937"
C_GRAY = "#4B5563"
C_BG   = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def add_box(ax, x, y, w, h, title, body, fc, ec, title_fs=8.5, body_fs=7.0,
            lw=1.3, pad=0.015, title_color=None):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    tcol = title_color if title_color else ec
    if body:
        ax.text(x + w / 2, y + h * 0.77, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tcol, zorder=3)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                fontsize=body_fs, color=C_DARK, linespacing=1.28, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tcol, zorder=3)


def add_arrow(ax, x0, y0, x1, y1, color=C_GRAY, lw=1.4, style="-|>", rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=11,
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


# ==============================================================================
# 1. JCIM Mandatory TOC Graphic (Exact ACS Spec: 3.25 in x 1.75 in @ 300 DPI)
# ==============================================================================
def make_jcim_toc_graphic():
    fig, ax = plt.subplots(figsize=(3.25, 1.75), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # Top title strip
    ax.text(0.50, 0.93, "SurfPLM-EGNN: Zero-MSA E(3)-Invariant Interface Prediction",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_DARK)

    # 4 compact workflow cards
    add_box(ax, 0.02, 0.36, 0.20, 0.45, "Monomer Input",
            "3D Structure\n+ Sequence\n(Zero MSA)",
            C_150M_LT, C_150M, title_fs=5.6, body_fs=4.9, lw=1.0, pad=0.01)

    add_box(ax, 0.27, 0.36, 0.22, 0.45, "PLM Bottleneck",
            "ESM-2 650M\n4-Scale Dual\nRidge (55D)",
            C_PURP_LT, C_PURP, title_fs=5.6, body_fs=4.9, lw=1.0, pad=0.01)

    add_box(ax, 0.54, 0.36, 0.22, 0.45, "4H-JK E(3)-MPNN",
            "k=20 3D Graph\n3 Layers, 4 Heads\n20.2K Params",
            C_MAIN_LT, C_MAIN, title_fs=5.6, body_fs=4.9, lw=1.2, pad=0.01)

    add_box(ax, 0.80, 0.36, 0.18, 0.45, "Binding Site",
            "Calibrated\nProbabilities\nECE = 0.009",
            C_ENS_LT, C_ENS, title_fs=5.6, body_fs=4.9, lw=1.0, pad=0.01)

    add_arrow(ax, 0.23, 0.585, 0.262, 0.585, lw=1.0)
    add_arrow(ax, 0.50, 0.585, 0.532, 0.585, lw=1.0)
    add_arrow(ax, 0.77, 0.585, 0.792, 0.585, lw=1.0)

    # Bottom metrics banner
    banner = FancyBboxPatch(
        (0.02, 0.05), 0.96, 0.22,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#F3F6FA", edgecolor="#CBD5E1", linewidth=0.9, zorder=2
    )
    ax.add_patch(banner)
    ax.text(0.50, 0.16,
            "Test_60: 86.6% AUROC / 57.4% AUPRC  |  UBtest_31 (Apo): 86.9%  |  Test_315: 52.4% PR  |  11 ms/prot CPU",
            ha="center", va="center", fontsize=4.85, fontweight="bold", color=C_MAIN, zorder=3)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    png_p = os.path.join(FIG_DIR, "TOC_Graphic_JCIM.png")
    pdf_p = os.path.join(FIG_DIR, "TOC_Graphic_JCIM.pdf")
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p)
    plt.close(fig)
    print(f"  ✅ Saved JCIM TOC Graphic (3.25x1.75 in, 300 DPI) -> '{png_p}'")


# ==============================================================================
# 2. Full-Width Architecture & Pipeline Schematic (Fig 1 in Manuscript: 7.0 x 3.5 in)
# ==============================================================================
def make_architecture_figure():
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # Header
    ax.text(0.50, 0.955, "SurfPLM-EGNN-Compact+ Architecture & Leak-Free Multi-Scale Pipeline",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_DARK)

    # Stage 1: Input Monomer (left column)
    add_box(ax, 0.02, 0.54, 0.18, 0.33, "1A. Sequence",
            "Single-chain FASTA\nFrozen ESM-2 650M\n(1280D per residue)\nZero MSA / PSSM",
            C_150M_LT, C_150M, title_fs=7.6, body_fs=6.2, lw=1.2)

    add_box(ax, 0.02, 0.12, 0.18, 0.35, "1B. Monomer 3D",
            "CA, Side-chain Ctr,\nNormals & CB–CA vec\n18D Geo + 8D Rel.\n+ Resolved (27D)",
            C_150M_LT, C_150M, title_fs=7.6, body_fs=6.2, lw=1.2)

    # Stage 2: Leak-Free Bottleneck (top middle) & E(3) Edges (bottom middle)
    add_box(ax, 0.255, 0.51, 0.255, 0.36, "2. Leak-Free Semantic Bottleneck",
            "4-Scale Gaussian Pooling (0/9/16/24 Å)\n+ Joint [0,16 Å] (2560D)\nInner-Fold Exact Dual Ridge (Bal + Unw)\n+ Monomer Rank & Patch Contrasts (28D)",
            C_PURP_LT, C_PURP, title_fs=7.5, body_fs=6.0, lw=1.3)

    add_box(ax, 0.255, 0.12, 0.255, 0.32, "3. Strictly E(3)-Invariant Edges (21D)",
            "k = 20 Spatial Nearest Neighbors\n12D RBF Distances (CA & Side-chain)\n5D Normal / CB–CA Orientation Dots\n2D Seq. Separation + 2D ESM Cosine/L2",
            "#EDF2F7", "#475569", title_fs=7.4, body_fs=6.0, lw=1.2)

    # Stage 3: Compact+ 4H-JK E(3)-MPNN (right-middle)
    add_box(ax, 0.565, 0.22, 0.235, 0.65, "4. Compact+ E(3)-MPNN",
            "Concatenated Node Input\nx ∈ R^(L × 55) (28D + 27D)\n────────────────────\n3 × 4-Head Factorized\nGated E(3) Layers (d = 28)\nEdge Dropout (0.15)\n────────────────────\nJumping Knowledge [h1‖h2‖h3]\n+ Chain-Relative Pool (h3 − h̄)\n+ Direct 55D Linear Skip\n(Total: 20,172 Params)",
            C_MAIN_LT, C_MAIN, title_fs=7.6, body_fs=6.0, lw=1.5)

    # Stage 4: Output & Key Guarantees (far right)
    add_box(ax, 0.845, 0.48, 0.138, 0.39, "5. Prediction",
            "Residue Binding\nProbability\np_i ∈ (0, 1)\n\n5-Fold Ensemble\nECE = 0.009",
            C_ENS_LT, C_ENS, title_fs=7.4, body_fs=6.0, lw=1.3)

    add_box(ax, 0.845, 0.12, 0.138, 0.30, "Guarantees",
            "Exact E(3) Inv.\n|Δlogit| < 3e-7\n\nCPU Inference:\n11.1 ms / prot",
            "#F8FAFC", C_MAIN, title_fs=7.2, body_fs=5.9, lw=1.1)

    # Arrows connecting stages
    add_arrow(ax, 0.215, 0.705, 0.242, 0.705, color=C_PURP, lw=1.4)
    add_arrow(ax, 0.215, 0.295, 0.242, 0.295, color="#475569", lw=1.4)
    # 3D coords also feed Gaussian pooling radii
    add_arrow(ax, 0.210, 0.42, 0.245, 0.56, color=C_GRAY, lw=1.1, rad=-0.12)
    # Bottleneck 28D + Geo 27D -> Node input
    add_arrow(ax, 0.525, 0.69, 0.552, 0.69, color=C_MAIN, lw=1.5)
    add_arrow(ax, 0.525, 0.28, 0.552, 0.38, color="#475569", lw=1.4)
    # Geo 27D bypass directly into node input
    add_arrow(ax, 0.20, 0.11, 0.565, 0.17, color=C_150M, lw=1.1, rad=0.14)
    ax.text(0.38, 0.055, "27D Monomer Biophysical & Geometric Features", ha="center", va="center",
            fontsize=6.1, style="italic", color="#9A6700")
    # MPNN -> Prediction & Guarantees
    add_arrow(ax, 0.815, 0.65, 0.833, 0.65, color=C_ENS, lw=1.5)
    add_arrow(ax, 0.815, 0.30, 0.833, 0.28, color=C_MAIN, lw=1.2)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    png_p = os.path.join(FIG_DIR, "Fig0_Architecture_Pipeline.png")
    pdf_p = os.path.join(FIG_DIR, "Fig0_Architecture_Pipeline.pdf")
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p)
    plt.close(fig)
    print(f"  ✅ Saved Architecture Pipeline Figure (7.2x3.6 in, 300 DPI) -> '{png_p}'")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    make_jcim_toc_graphic()
    make_architecture_figure()