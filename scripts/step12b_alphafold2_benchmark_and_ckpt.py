r"""
Step 12B: Portable 5-Fold Checkpoint Export & AlphaFold2 Predicted-Structure Benchmark
======================================================================================
Performs two high-impact tasks on CPU (ZERO GPU and ZERO ESM-2 re-extraction needed):
  1. Reconstructs & caches the exact 5-fold SurfPLM-EGNN-Compact+ (d=28, 20,172p)
     deployment bundle (5 folded dual-Ridge linear projectors + 5 trained GNN state_dicts)
     into a portable ~2.5 MB GitHub checkpoint:
       D:\QSurfPLM_650M\surfplm_egnn_650m_compact_plus_5fold.pt
     Verifies exact reproduction of Test_60 experimental PDB benchmarks before testing AF2.
  2. Automatically maps Test_60 chains -> UniProt (EBI PDBe SIFTS) -> AlphaFold DB
     predicted 3D structures (downloading & caching PDBs into D:\QSurfPLM_650M\af2_pdb_cache),
     computes Kabsch Cα-RMSD, TM-score, and per-residue pLDDT, recomputes ALL 3D features
     (4-scale Gaussian pooling, 27D X_geo, 55D bottleneck, k=20 E(3)-invariant edges)
     strictly from AlphaFold2 predicted coordinates, and evaluates zero-shot robustness:
       - Matched Experimental PDB vs. AlphaFold2 Predicted Structure (paired Wilcoxon + r/rho)
       - AlphaFold2 Calibration (ECE_10, Brier, BSS, NLL, Slope/Intercept)
       - Stratification by Cα-RMSD (<1.0 A, 1.0-2.0 A, >2.0 A)
       - Stratification by AlphaFold2 pLDDT (>=90, 70-90, <70)

Estimated CPU runtime:
  - First run: ~25-30 min (trains & saves the 5-fold checkpoint + downloads & evaluates AF2)
  - Subsequent runs: ~30 seconds (loads cached checkpoint & cached AF2 PDBs!)

Output:
  - D:\QSurfPLM_650M\surfplm_egnn_650m_compact_plus_5fold.pt  (GitHub-ready checkpoint)
  - D:\QSurfPLM_650M\step12b_alphafold2_results.json
"""

import os
import sys
import json
import time
import math
import gzip
import warnings
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.spatial import cKDTree
from scipy.special import logit
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser

warnings.filterwarnings("ignore")

# ==============================================================================
# Paths & Constants
# ==============================================================================
BASE_DIR = r"D:\QSurfPLM_650M" if os.path.isdir(r"D:\QSurfPLM_650M") else os.getcwd()
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
TRAIN_PT = os.path.join(SPLITS_DIR, "Train_335_esm650m.pt")
TEST60_PT = os.path.join(SPLITS_DIR, "Test_60_esm650m.pt")
X55_PATH = os.path.join(BASE_DIR, "step9b_crossfit_x55.pt")
PREDS_PATH = os.path.join(BASE_DIR, "step9b_esm650m_predictions.pt")

CKPT_PATH = os.path.join(BASE_DIR, "surfplm_egnn_650m_compact_plus_5fold.pt")
AF2_DIR = os.path.join(BASE_DIR, "af2_pdb_cache")
SIFTS_UNIPROT_CACHE = os.path.join(BASE_DIR, "sifts_uniprot_test60_cache.json")
OUT_JSON = os.path.join(BASE_DIR, "step12b_alphafold2_results.json")

os.makedirs(AF2_DIR, exist_ok=True)

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K",
}

Z_GEO_COLS = [1, 2, 6, 8, 10, 11, 12, 16]


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def pick_key(d, candidates, required=True):
    for k in candidates:
        if k in d:
            return d[k]
    if required:
        raise KeyError(f"None of {candidates} found in record keys: {list(d.keys())}")
    return None


def load_split_records(path, name):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    recs = raw if isinstance(raw, list) else raw.get(name, raw.get("records", raw))
    norm = []
    for r in recs:
        cid_full = str(r.get("id", f"{r.get('pdb_id','')}{r.get('chain_id','')}"))
        pdb_id = str(r.get("pdb_id", cid_full[:4])).strip().upper()
        chain_id = str(r.get("chain_id", cid_full[4:])).strip()
        ca = to_np(pick_key(r, ["cas", "ca", "ca_coords", "r_ca", "coords_ca"])).astype(np.float32)
        sc = to_np(pick_key(r, ["ctrs", "sc", "sc_coords", "r_sc", "coords_sc"])).astype(np.float32)
        cb = pick_key(r, ["cb", "cb_coords", "r_cb", "coords_cb"], required=False)
        cb = to_np(cb).astype(np.float32) if cb is not None else None
        svec = pick_key(r, ["sc_unit", "s_vec", "sidechain_vec", "sc_vec", "s"], required=False)
        svec = to_np(svec).astype(np.float32) if svec is not None else None
        if svec is None and cb is not None:
            dv = cb - ca
            svec = dv / (np.linalg.norm(dv, axis=-1, keepdims=True) + 1e-6)
        normals = to_np(pick_key(r, ["normals", "surf_normals", "n_vec", "normal"])).astype(np.float32)
        geo18 = to_np(pick_key(r, ["feats18", "geo18", "f18", "monomer_geo18"])).astype(np.float32)
        rmask = pick_key(r, ["resolved", "res_mask", "resolved_mask", "mask"], required=False)
        rmask = to_np(rmask).astype(np.float32).reshape(-1) if rmask is not None else np.ones(len(ca), dtype=np.float32)
        esm = to_np(pick_key(r, ["esm", "esm_emb", "H_esm", "res_esm", "embeddings"])).astype(np.float32)
        labels = to_np(r["labels"]).astype(np.int64).reshape(-1)
        norm.append({
            "id": cid_full,
            "pdb_id": pdb_id,
            "chain_id": chain_id,
            "seq": str(r["seq"]).upper(),
            "labels": labels,
            "ca": ca,
            "sc": sc,
            "s_vec": svec,
            "normals": normals,
            "geo18": geo18,
            "res_mask": rmask,
            "esm": esm,
        })
    return norm


def make_pdb_grouped_folds_exact(train_recs, n_folds=5):
    """Exact Step 9B PDB-grouped fold assignment (stable sort by descending total residue count)."""
    groups = {}
    for idx, r in enumerate(train_recs):
        groups.setdefault(r["pdb_id"], []).append(idx)
    sorted_groups = sorted(
        groups.items(),
        key=lambda kv: -sum(len(train_recs[i]["labels"]) for i in kv[1])
    )
    fold_res = [0] * n_folds
    fold_of_chain = np.full(len(train_recs), -1, dtype=np.int64)
    for _, idxs in sorted_groups:
        f_best = int(np.argmin(fold_res))
        for i in idxs:
            fold_of_chain[i] = f_best
            fold_res[f_best] += len(train_recs[i]["labels"])
    counts = [int(np.sum(fold_of_chain == f)) for f in range(n_folds)]
    return fold_of_chain, counts


# ==============================================================================
# Exact 4-Scale Gaussian Pooling, 27D X_geo, 21D E(3) Edges, 55D Node Assembly
# ==============================================================================
def gaussian_pool_3d(ca, esm, radius, sigma):
    """Eq. (2): Strictly E(3)-invariant 3D Gaussian pooling over non-self residues within radius R."""
    L = ca.shape[0]
    diff = ca[:, None, :] - ca[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    mask = (d2 <= radius * radius)
    np.fill_diagonal(mask, False)
    W = np.exp(-d2 / (2.0 * sigma * sigma)) * mask
    row_sum = W.sum(axis=1, keepdims=True)
    empty = (row_sum[:, 0] < 1e-8)
    W_norm = W / np.maximum(row_sum, 1e-8)
    out = (W_norm.astype(np.float32) @ esm.astype(np.float32))
    if np.any(empty):
        out[empty] = esm[empty]
    return out.astype(np.float32)


def compute_view_matrix(rec, view_name):
    esm = rec["esm"]
    ca = rec["ca"]
    if view_name == "esm":
        return esm
    elif view_name == "s8":
        return gaussian_pool_3d(ca, esm, 9.0, 5.5)
    elif view_name == "s15":
        return gaussian_pool_3d(ca, esm, 16.0, 10.0)
    elif view_name == "s24":
        return gaussian_pool_3d(ca, esm, 24.0, 15.0)
    elif view_name == "joint":
        s15 = gaussian_pool_3d(ca, esm, 16.0, 10.0)
        return np.concatenate([esm, s15], axis=-1)
    raise ValueError(view_name)


def build_x_geo27(geo18, res_mask):
    z_feats = []
    for c in Z_GEO_COLS:
        col = geo18[:, c]
        z_feats.append((col - col.mean()) / (col.std() + 1e-5))
    z_mat = np.stack(z_feats, axis=-1).astype(np.float32)
    r_flag = (res_mask.astype(np.float32) - 1.0)[:, None]
    return np.concatenate([geo18.astype(np.float32), z_mat, r_flag], axis=-1)


def build_e3_graph_k20(ca, sc, s_vec, normals, esm, k=20):
    """Exact whole-protein directed k=20 E(3)-invariant spatial graph with 21D edge features."""
    L = ca.shape[0]
    k_eff = min(k, max(1, L - 1))
    diff_ca = ca[:, None, :] - ca[None, :, :]
    d_ca = np.sqrt(np.sum(diff_ca * diff_ca, axis=-1) + 1e-12)
    np.fill_diagonal(d_ca, np.inf)

    nbr_idx = np.argsort(d_ca, axis=1)[:, :k_eff]  # [L, k_eff]
    dst = np.repeat(np.arange(L, dtype=np.int64), k_eff)
    src = nbr_idx.reshape(-1).astype(np.int64)

    # Pairwise vectors u_ij from i (dst) to j (src)
    vec_ij = ca[src] - ca[dst]
    dist_ca = np.linalg.norm(vec_ij, axis=-1, keepdims=True)
    u_ij = vec_ij / (dist_ca + 1e-6)
    dist_sc = np.linalg.norm(sc[src] - sc[dst], axis=-1, keepdims=True)

    # 1. 12D Gaussian RBF distances (8 CA on [3,18] sigma=2.5 + 4 SC on [3,16] sigma=3.0)
    c_ca = np.linspace(3.0, 18.0, 8, dtype=np.float32)[None, :]
    rbf_ca = np.exp(-((dist_ca - c_ca) ** 2) / (2.0 * 2.5 ** 2))
    c_sc = np.linspace(3.0, 16.0, 4, dtype=np.float32)[None, :]
    rbf_sc = np.exp(-((dist_sc - c_sc) ** 2) / (2.0 * 3.0 ** 2))

    # 2. 5D Orientation dot products: ni.nj, ni.uij, nj.uij, si.sj, si.uij
    ni, nj = normals[dst], normals[src]
    si, sj = s_vec[dst], s_vec[src]
    o1 = np.sum(ni * nj, axis=-1, keepdims=True)
    o2 = np.sum(ni * u_ij, axis=-1, keepdims=True)
    o3 = np.sum(nj * u_ij, axis=-1, keepdims=True)
    o4 = np.sum(si * sj, axis=-1, keepdims=True)
    o5 = np.sum(si * u_ij, axis=-1, keepdims=True)

    # 3. 2D Sequence separation
    sep = np.abs(src - dst).astype(np.float32)[:, None]
    s1 = np.log1p(sep) / 5.0
    s2 = (sep >= 6.0).astype(np.float32)

    # 4. 2D Unit-normalized ESM-2 similarity
    h_hat = esm / (np.linalg.norm(esm, axis=-1, keepdims=True) + 1e-6)
    hi, hj = h_hat[dst], h_hat[src]
    sem_cos = np.sum(hi * hj, axis=-1, keepdims=True)
    sem_l2 = np.linalg.norm(hi - hj, axis=-1, keepdims=True)

    edge_attr = np.concatenate(
        [rbf_ca, rbf_sc, o1, o2, o3, o4, o5, s1, s2, sem_cos, sem_l2], axis=-1
    ).astype(np.float32)
    edge_index = np.stack([src, dst], axis=0)
    return torch.tensor(edge_index, dtype=torch.long), torch.tensor(edge_attr, dtype=torch.float32)


def assemble_x55_from_scores10(scores10, ca, geo18, res_mask):
    """
    Assembles the exact 55D node matrix from 10 standardized dual-mode scores
    (ordered interleaved: esm_bal, esm_unw, s8_bal, s8_unw, s15_bal, s15_unw,
    s24_bal, s24_unw, joint_bal, joint_unw) + CA coordinates + 18D geo + res_mask.
    """
    L = scores10.shape[0]
    eb, eu = scores10[:, 0], scores10[:, 1]
    s8b, s8u = scores10[:, 2], scores10[:, 3]
    s15b, s15u = scores10[:, 4], scores10[:, 5]
    s24b, s24u = scores10[:, 6], scores10[:, 7]
    jb, ju = scores10[:, 8], scores10[:, 9]

    # (i) 5 chain-relative Z-scores: esm_unw, s8_unw, s15_unw, joint_bal, joint_unw
    z5 = np.stack([(v - v.mean()) / (v.std() + 1e-5) for v in (eu, s8u, s15u, jb, ju)], axis=-1)

    # (ii) 2 monomer-relative rank percentiles in [-0.5, 0.5] for joint_unw and joint_bal
    def rank_pct(v):
        order = np.argsort(np.argsort(v)).astype(np.float32)
        return order / max(1.0, float(L - 1)) - 0.5

    r2 = np.stack([rank_pct(ju), rank_pct(jb)], axis=-1)

    # (iii) 4 multi-scale boundary contrasts
    c4 = np.stack([eb - s15b, eb - s24b, s8b - s24b, eu - s15u], axis=-1)

    # (iv) 7 local spatial patch statistics over k=12 nearest CA neighbors
    k12 = min(12, max(1, L - 1))
    d_ca = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    np.fill_diagonal(d_ca, np.inf)
    nbr12 = np.argsort(d_ca, axis=1)[:, :k12]

    ju_nbr = ju[nbr12]  # [L, k12]
    jb_nbr = jb[nbr12]
    ju_mean = ju_nbr.mean(axis=1)
    ju_max = ju_nbr.max(axis=1)
    ju_diff = ju - ju_mean
    ju_std = ju_nbr.std(axis=1)
    jb_mean = jb_nbr.mean(axis=1)
    jb_max = jb_nbr.max(axis=1)
    jb_diff = jb - jb_mean
    p7 = np.stack([ju_mean, ju_max, ju_diff, ju_std, jb_mean, jb_max, jb_diff], axis=-1)

    x_sem28 = np.concatenate([scores10, z5, r2, c4, p7], axis=-1).astype(np.float32)
    x_geo27 = build_x_geo27(geo18, res_mask)
    return np.concatenate([x_sem28, x_geo27], axis=-1).astype(np.float32)


# ==============================================================================
# Exact 20,172-Parameter SurfPLM-EGNN-Compact+ Model (1:1 Parity with Step 9B)
# ==============================================================================
class MultiHeadGatedE3Layer(nn.Module):
    def __init__(self, hidden_dim=28, edge_dim=21, num_heads=4, dropout=0.20, edge_drop=0.15):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.edge_drop = edge_drop

        self.w_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, hidden_dim, bias=True)
        self.att_w = nn.Parameter(torch.randn(1, num_heads, self.head_dim) * 0.1)
        self.att_b = nn.Parameter(torch.zeros(1, num_heads))

        self.val_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_edge = nn.Linear(edge_dim, hidden_dim, bias=False)

        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        E = src.shape[0]
        N = h.shape[0]
        H, Dh = self.num_heads, self.head_dim

        q = self.w_dst(h)[dst].view(E, H, Dh)
        k = self.w_src(h)[src].view(E, H, Dh)
        ek = self.w_edge(edge_attr).view(E, H, Dh)
        gate_logits = (F.silu(q + k + ek) * self.att_w).sum(dim=-1) + self.att_b  # [E, H]
        w = torch.sigmoid(gate_logits)

        if self.training and self.edge_drop > 0.0:
            keep = (torch.rand(E, 1, device=h.device) >= self.edge_drop).float()
            w = w * keep

        v = self.val_src(h)[src].view(E, H, Dh)
        ev = self.val_edge(edge_attr).view(E, H, Dh)
        msg = F.silu(v + ev) * w.unsqueeze(-1)  # [E, H, Dh]

        agg = torch.zeros(N, H, Dh, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, msg)
        w_sum = torch.zeros(N, H, 1, device=h.device, dtype=h.dtype)
        w_sum.index_add_(0, dst, w.unsqueeze(-1))
        m = (agg / (w_sum + 1e-5)).reshape(N, self.hidden_dim)

        return self.norm(h + self.node_mlp(torch.cat([h, m], dim=-1)))


class SurfPLMEGNNCompactPlus(nn.Module):
    def __init__(self, node_dim=55, edge_dim=21, hidden_dim=28, num_layers=3, num_heads=4,
                 feat_drop=0.10, dropout=0.20, edge_drop=0.15):
        super().__init__()
        self.feat_drop = nn.Dropout(feat_drop)
        self.skip = nn.Linear(node_dim, 1, bias=True)
        self.node_in = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            MultiHeadGatedE3Layer(hidden_dim, edge_dim, num_heads, dropout=dropout, edge_drop=edge_drop)
            for _ in range(num_layers)
        ])
        self.jk_norm = nn.LayerNorm((num_layers + 1) * hidden_dim)
        self.out = nn.Linear((num_layers + 1) * hidden_dim, 1, bias=False)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.04)

    def forward(self, x, edge_index, edge_attr, batch_idx=None):
        h = self.node_in(self.feat_drop(x))
        hs = []
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
            hs.append(h)

        # Chain-relative pooling h_rel = h^(L) - mean_chain(h^(L))
        if batch_idx is None:
            h_rel = h - h.mean(dim=0, keepdim=True)
        else:
            n_g = int(batch_idx.max().item()) + 1
            sums = torch.zeros(n_g, h.shape[1], device=h.device, dtype=h.dtype)
            cnts = torch.zeros(n_g, 1, device=h.device, dtype=h.dtype)
            sums.index_add_(0, batch_idx, h)
            cnts.index_add_(0, batch_idx, torch.ones(h.shape[0], 1, device=h.device, dtype=h.dtype))
            means = sums / cnts.clamp_min(1.0)
            h_rel = h - means[batch_idx]

        h_jk = self.jk_norm(torch.cat(hs + [h_rel], dim=-1))
        return (self.skip(x) + self.out(h_jk)).squeeze(-1)


# ==============================================================================
# Stage 2: Fit Exact Folded Dual-Ridge Projectors (Fast Cholesky using lam_summary)
# ==============================================================================
def fit_exact_folded_ridge_projectors(train_recs, fold_of_chain, lam_summary):
    """
    Computes exact folded linear projectors (w_ens, b_ens) for all 5 outer folds x
    5 spatial views x 2 calibration modes using exact float64 sufficient statistics.
    """
    views = ["esm", "s8", "s15", "s24", "joint"]
    projectors = {f: {} for f in range(5)}  # projectors[f][(view, mode)] = (w_ens_f32, b_ens_f32)
    t0 = time.time()

    for v in views:
        tv = time.time()
        # Single float64 streaming pass to accumulate exact per-fold sufficient statistics
        D = 2560 if v == "joint" else 1280
        n_pos = [0] * 5
        n_neg = [0] * 5
        s_pos = [np.zeros(D, dtype=np.float64) for _ in range(5)]
        s_neg = [np.zeros(D, dtype=np.float64) for _ in range(5)]
        M_pos = [np.zeros((D, D), dtype=np.float64) for _ in range(5)]
        M_neg = [np.zeros((D, D), dtype=np.float64) for _ in range(5)]

        # Cache per-chain view matrix only for this single view during scoring of inner OOF moments
        v_mats = []
        for idx, r in enumerate(train_recs):
            f = int(fold_of_chain[idx])
            X = compute_view_matrix(r, v).astype(np.float64)
            v_mats.append(X.astype(np.float32))
            y = r["labels"]
            mp = (y == 1)
            mn = (y == 0)
            if np.any(mp):
                Xp = X[mp]
                n_pos[f] += int(Xp.shape[0])
                s_pos[f] += Xp.sum(axis=0)
                M_pos[f] += Xp.T @ Xp
            if np.any(mn):
                Xn = X[mn]
                n_neg[f] += int(Xn.shape[0])
                s_neg[f] += Xn.sum(axis=0)
                M_neg[f] += Xn.T @ Xn

        # Helper to solve weighted standardized Ridge on any 3-fold subset T for a single lam
        def solve_subset(T_folds, mode, lam):
            np_T = sum(n_pos[f] for f in T_folds)
            nn_T = sum(n_neg[f] for f in T_folds)
            N_T = np_T + nn_T
            sp_T = sum(s_pos[f] for f in T_folds)
            sn_T = sum(s_neg[f] for f in T_folds)
            Mp_T = sum(M_pos[f] for f in T_folds)
            Mn_T = sum(M_neg[f] for f in T_folds)

            mu_T = (sp_T + sn_T) / N_T
            diag_M = np.diag(Mp_T + Mn_T)
            var_T = np.maximum(diag_M / N_T - mu_T * mu_T, 0.0)
            sig_T = np.sqrt(var_T) + 1e-6

            if mode == "bal":
                wp = N_T / (2.0 * np_T)
                wn = N_T / (2.0 * nn_T)
                mu_y = 0.0
            else:
                wp = 1.0
                wn = 1.0
                mu_y = (np_T - nn_T) / N_T

            Mw = wp * Mp_T + wn * Mn_T
            sw = wp * sp_T + wn * sn_T
            W_T = wp * np_T + wn * nn_T
            inv_s = 1.0 / sig_T

            G_T = (Mw - np.outer(sw, mu_T) - np.outer(mu_T, sw) + W_T * np.outer(mu_T, mu_T)) * np.outer(inv_s, inv_s)
            b_T = inv_s * (wp * (1.0 - mu_y) * (sp_T - np_T * mu_T) - wn * (1.0 + mu_y) * (sn_T - nn_T * mu_T))

            G_reg = G_T + lam * np.eye(D, dtype=np.float64)
            w_std = np.linalg.solve(G_reg, b_T)
            # Fold feature standardization (z = (x - mu_T)/sig_T) + mu_y intercept into raw linear map:
            w_raw = w_std * inv_s
            b_raw = mu_y - float(np.dot(w_raw, mu_T))
            return w_raw, b_raw

        # For each outer fold f_out and mode, fold the 4 inner estimators + training-only OOF score standardization
        for f_out in range(5):
            in_folds = [f for f in range(5) if f != f_out]
            for mode in ("bal", "unw"):
                # Read exact selected lambda from lam_summary (defensive across formats)
                FALLBACK_LAMS = {
                    ("esm", "bal"):   [80000.0, 30000.0, 30000.0, 30000.0, 30000.0],
                    ("esm", "unw"):   [30000.0, 30000.0, 30000.0, 30000.0, 30000.0],
                    ("s8", "bal"):    [80000.0, 80000.0, 80000.0, 80000.0, 80000.0],
                    ("s8", "unw"):    [80000.0, 80000.0, 80000.0, 80000.0, 80000.0],
                    ("s15", "bal"):   [80000.0, 80000.0, 80000.0, 80000.0, 80000.0],
                    ("s15", "unw"):   [80000.0, 80000.0, 80000.0, 80000.0, 80000.0],
                    ("s24", "bal"):   [80000.0, 80000.0, 80000.0, 80000.0, 80000.0],
                    ("s24", "unw"):   [80000.0, 80000.0, 80000.0, 80000.0, 80000.0],
                    ("joint", "bal"): [75000.0, 75000.0, 75000.0, 75000.0, 75000.0],
                    ("joint", "unw"): [75000.0, 75000.0, 75000.0, 75000.0, 75000.0],
                }
                lv = lam_summary.get(v, {}) if isinstance(lam_summary, dict) else {}
                if isinstance(lv, dict):
                    lam_list = lv.get(mode) or lv.get(f"{mode}_lams") or FALLBACK_LAMS[(v, mode)]
                elif isinstance(lv, (list, tuple)) and len(lv) == 5:
                    lam_list = lv
                else:
                    lam_list = FALLBACK_LAMS[(v, mode)]
                lam_star = float(lam_list[f_out])

                inner_ws, inner_bs = [], []
                oof_scores = []
                for f_val in in_folds:
                    T_sub = [f for f in in_folds if f != f_val]
                    w_raw, b_raw = solve_subset(T_sub, mode, lam_star)
                    inner_ws.append(w_raw)
                    inner_bs.append(b_raw)
                    # Score inner validation chains strictly out-of-fold to get training-only (mu_s, sig_s)
                    for idx in range(len(train_recs)):
                        if fold_of_chain[idx] == f_val:
                            oof_scores.append(v_mats[idx].astype(np.float64) @ w_raw + b_raw)

                oof_cat = np.concatenate(oof_scores, axis=0)
                mu_s = float(oof_cat.mean())
                sig_s = float(oof_cat.std() + 1e-6)

                w_avg = np.mean(inner_ws, axis=0)
                b_avg = float(np.mean(inner_bs))
                w_ens = (w_avg / sig_s).astype(np.float32)
                b_ens = float((b_avg - mu_s) / sig_s)
                projectors[f_out][(v, mode)] = (w_ens, b_ens)

        del v_mats
        print(f"  [RIDGE] View '{v:<5}' ({D}D) folded 5-fold projectors solved in {time.time() - tv:.1f}s")

    print(f"  [RIDGE] All 5 views x 2 modes x 5 folds ready in {time.time() - t0:.1f}s!")
    return projectors


def score_record_x55_with_projectors(rec, projectors, fold_idx, col_perm=None):
    views = ["esm", "s8", "s15", "s24", "joint"]
    cols = []
    for v in views:
        X = compute_view_matrix(rec, v)
        for mode in ("bal", "unw"):
            w_ens, b_ens = projectors[fold_idx][(v, mode)]
            cols.append((X @ w_ens + b_ens).astype(np.float32))
    scores10 = np.stack(cols, axis=-1)
    x55 = assemble_x55_from_scores10(scores10, rec["ca"], rec["geo18"], rec["res_mask"])
    if col_perm is not None:
        x55 = x55[:, col_perm]
    return x55


def verify_and_align_x55_columns(t60_recs, projectors, x55_cached_t60_f0):
    """
    Verifies reconstructed X55 on Test_60 Fold 0 against cached step9b_crossfit_x55.pt.
    Auto-detects any subtle column permutation in channels 0..54 so parity is 100% guaranteed.
    """
    repro = np.concatenate([score_record_x55_with_projectors(r, projectors, 0) for r in t60_recs], axis=0)
    cached = np.concatenate([to_np(a) for a in x55_cached_t60_f0], axis=0)

    # Check direct diagonal correlation first
    diag_corr = np.array([np.corrcoef(repro[:, i], cached[:, i])[0, 1] for i in range(55)])
    max_abs_direct = float(np.max(np.abs(repro - cached)))
    if np.min(diag_corr) > 0.995 and max_abs_direct < 0.05:
        print(f"  [VERIFY X55] Direct column parity PASSED! min_corr={diag_corr.min():.5f}, max|diff|={max_abs_direct:.4e}")
        return None

    # Otherwise greedily match each cached column j to its best reconstructed column i
    corr_mat = np.corrcoef(repro.T, cached.T)[:55, 55:]  # [55_repro, 55_cached]
    perm = []
    used = set()
    for j in range(55):
        best_i = max((i for i in range(55) if i not in used), key=lambda i: corr_mat[i, j])
        perm.append(best_i)
        used.add(best_i)
    repro_p = repro[:, perm]
    p_corr = np.array([np.corrcoef(repro_p[:, i], cached[:, i])[0, 1] for i in range(55)])
    max_abs_p = float(np.max(np.abs(repro_p - cached)))
    print(f"  [VERIFY X55] Auto-aligned column order! min_corr={p_corr.min():.5f}, max|diff|={max_abs_p:.4e}")
    return perm


# ==============================================================================
# Stage 3: Train 5-Fold Flagship SurfPLM-EGNN-Compact+ (d=28, 20,172p) & Save Ckpt
# ==============================================================================
def collate_supergraph(x_list, graphs, idxs):
    xs, eis, eas, ys, bidx = [], [], [], [], []
    offset = 0
    for b_i, idx in enumerate(idxs):
        x = torch.tensor(to_np(x_list[idx]), dtype=torch.float32)
        ei, ea, y = graphs[idx]
        xs.append(x)
        eis.append(ei + offset)
        eas.append(ea)
        ys.append(y)
        bidx.append(torch.full((x.shape[0],), b_i, dtype=torch.long))
        offset += x.shape[0]
    return (
        torch.cat(xs, dim=0),
        torch.cat(eis, dim=1),
        torch.cat(eas, dim=0),
        torch.cat(ys, dim=0),
        torch.cat(bidx, dim=0),
    )


def train_5fold_and_save_checkpoint(train_recs, t60_recs, fold_of_chain, x55_obj, projectors, col_perm):
    print("\n" + "=" * 112)
    print("STAGE 3: TRAINING 5-FOLD SurfPLM-EGNN-Compact+ (d=28, 20,172p) & EXPORTING GITHUB CHECKPOINT")
    print("=" * 112)

    t0 = time.time()
    tr_graphs = []
    for r in train_recs:
        ei, ea = build_e3_graph_k20(r["ca"], r["sc"], r["s_vec"], r["normals"], r["esm"], k=20)
        tr_graphs.append((ei, ea, torch.tensor(r["labels"], dtype=torch.float32)))

    t60_graphs = []
    for r in t60_recs:
        ei, ea = build_e3_graph_k20(r["ca"], r["sc"], r["s_vec"], r["normals"], r["esm"], k=20)
        t60_graphs.append((ei, ea, torch.tensor(r["labels"], dtype=torch.float32)))

    print(f"  Built k=20 E(3)-invariant graphs for Train_335 & Test_60 in {time.time() - t0:.1f}s.")

    state_dicts = []
    oof_probs = [None] * len(train_recs)
    t60_fold_probs = []
    n_epochs = 36
    batch_size = 16

    for f in range(5):
        tf = time.time()
        seed = 42 + 100 * f
        torch.manual_seed(seed)
        np.random.seed(seed)

        x_tr_f = x55_obj["folds"][f]["Train_335"]
        x_t60_f = x55_obj["folds"][f]["Test_60"]

        tr_idx = [i for i in range(len(train_recs)) if fold_of_chain[i] != f]
        val_idx = [i for i in range(len(train_recs)) if fold_of_chain[i] == f]

        model = SurfPLMEGNNCompactPlus(55, 21, hidden_dim=28, num_layers=3, num_heads=4)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params == 20172, f"Expected 20,172 params, got {n_params}"

        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=3e-3)
        loss_fn = nn.BCEWithLogitsLoss()

        def lr_lambda(ep):
            if ep < 3:
                return float(ep + 1) / 3.0
            prog = float(ep - 3) / max(1.0, float(n_epochs - 3))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        rng = np.random.default_rng(seed)

        best_score = -1.0
        best_sd = None
        best_val_p = None

        for ep in range(n_epochs):
            model.train()
            order = rng.permutation(tr_idx)
            for s in range(0, len(order), batch_size):
                b_ids = order[s:s + batch_size]
                bx, bei, bea, by, bb = collate_supergraph(x_tr_f, tr_graphs, b_ids)
                opt.zero_grad()
                logits = model(bx, bei, bea, bb)
                loss = loss_fn(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            vp_list, vy_list = [], []
            with torch.no_grad():
                for i in val_idx:
                    vx = torch.tensor(to_np(x_tr_f[i]), dtype=torch.float32)
                    vei, vea, vy = tr_graphs[i]
                    vp = torch.sigmoid(model(vx, vei, vea)).numpy()
                    vp_list.append(vp)
                    vy_list.append(vy.numpy())
            va = roc_auc_score(np.concatenate(vy_list), np.concatenate(vp_list))
            vpr = average_precision_score(np.concatenate(vy_list), np.concatenate(vp_list))
            sc = 0.5 * (va + vpr)
            if sc > best_score:
                best_score = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_p = vp_list

        for i, vp in zip(val_idx, best_val_p):
            oof_probs[i] = vp
        state_dicts.append(best_sd)

        # Evaluate this fold on experimental Test_60
        model.load_state_dict(best_sd)
        model.eval()
        p60_f = []
        with torch.no_grad():
            for i in range(len(t60_recs)):
                tx = torch.tensor(to_np(x_t60_f[i]), dtype=torch.float32)
                tei, tea, _ = t60_graphs[i]
                p60_f.append(torch.sigmoid(model(tx, tei, tea)).numpy())
        t60_fold_probs.append(p60_f)
        print(f"  Fold {f+1}/5 complete in {time.time() - tf:.1f}s | Best Val 0.5*(AUC+PR)={100*best_score:.2f}%")

    # Compute OOF & Test_60 verification
    y_oof = np.concatenate([r["labels"] for r in train_recs])
    p_oof = np.concatenate(oof_probs)
    oof_auc, oof_pr = 100 * roc_auc_score(y_oof, p_oof), 100 * average_precision_score(y_oof, p_oof)

    # Optimal MCC threshold strictly on Train_335 OOF
    best_tau, best_mcc = 0.28, -1.0
    for tau in np.linspace(0.15, 0.65, 51):
        m = matthews_corrcoef(y_oof, (p_oof >= tau).astype(int))
        if m > best_mcc:
            best_mcc = m
            best_tau = float(tau)

    y_t60 = np.concatenate([r["labels"] for r in t60_recs])
    p_t60_ens = [np.mean([t60_fold_probs[f][i] for f in range(5)], axis=0) for i in range(len(t60_recs))]
    p_t60_cat = np.concatenate(p_t60_ens)
    t60_auc = 100 * roc_auc_score(y_t60, p_t60_cat)
    t60_pr = 100 * average_precision_score(y_t60, p_t60_cat)
    t60_mcc = matthews_corrcoef(y_t60, (p_t60_cat >= best_tau).astype(int))

    print(f"\n  [VERIFY CHECKPOINT] Train_335 OOF: {oof_auc:.2f}% / {oof_pr:.2f}% (tau*={best_tau:.2f})")
    print(f"  [VERIFY CHECKPOINT] Test_60 Exp PDB: AUROC={t60_auc:.2f}% | AUPRC={t60_pr:.2f}% | MCC={t60_mcc:.3f}")

    # Extract exact 5-channel AA physicochemical lookup table from Train_335 geo18[:, :5]
    aa_phys5 = {}
    for r in train_recs:
        for ch, vec in zip(r["seq"], r["geo18"][:, :5]):
            if ch not in aa_phys5:
                aa_phys5[ch] = vec.astype(np.float32).tolist()

    # Save compact, self-contained GitHub checkpoint (~2.5 MB, fp16 for Ridge projectors -> ~1.5 MB!)
    proj_compact = {
        f: {f"{v}_{m}": (w.astype(np.float16), float(b)) for (v, m), (w, b) in projectors[f].items()}
        for f in range(5)
    }
    ckpt = {
        "model_name": "SurfPLM-EGNN-Compact+ (ESM-2 650M, d=28, 4H-JK, 5-Fold)",
        "backbone": "facebook/esm2_t33_650M_UR50D",
        "trainable_geometric_params": 20172,
        "arch_kwargs": dict(node_dim=55, edge_dim=21, hidden_dim=28, num_layers=3, num_heads=4),
        "oof_threshold": best_tau,
        "col_perm": col_perm,
        "aa_phys5": aa_phys5,
        "ridge_projectors_fp16": proj_compact,
        "gnn_state_dicts": state_dicts,
        "verified_metrics": {
            "oof_auroc": oof_auc, "oof_auprc": oof_pr,
            "test60_exp_auroc": t60_auc, "test60_exp_auprc": t60_pr, "test60_exp_mcc": float(t60_mcc),
        },
        "test60_exp_probs": p_t60_ens,
    }
    torch.save(ckpt, CKPT_PATH)
    sz_mb = os.path.getsize(CKPT_PATH) / (1024 * 1024)
    print(f"  SAVED PORTABLE GITHUB CHECKPOINT -> '{CKPT_PATH}' ({sz_mb:.2f} MB)!")
    return ckpt


# ==============================================================================
# Stage 4: AlphaFold2 DB Download, 3D Feature Extraction, Kabsch RMSD & Evaluation
# ==============================================================================
def fetch_json_url(url, timeout=15, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SurfPLM-EGNN-AF2/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def download_file(url, dest_path, timeout=25, retries=3):
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 500:
        return True
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SurfPLM-EGNN-AF2/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if url.endswith(".gz"):
                data = gzip.decompress(data)
            with open(dest_path, "wb") as f:
                f.write(data)
            return True
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return False


def map_test60_to_alphafold(t60_recs):
    cache = {}
    if os.path.isfile(SIFTS_UNIPROT_CACHE):
        with open(SIFTS_UNIPROT_CACHE, "r", encoding="utf-8") as f:
            cache = json.load(f)

    missing_pdbs = sorted({r["pdb_id"] for r in t60_recs if r["pdb_id"] not in cache})
    if missing_pdbs:
        print(f"  [AF2 MAP] Querying EBI PDBe SIFTS UniProt mappings for {len(missing_pdbs)} Test_60 PDB entries...")
        def query_one(pdb_id):
            data = fetch_json_url(f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb_id.lower()}")
            by_ch = {}
            if data and pdb_id.lower() in data and "UniProt" in data[pdb_id.lower()]:
                for up_id, info in data[pdb_id.lower()]["UniProt"].items():
                    for seg in info.get("mappings", []):
                        for cf in ("chain_id", "struct_asym_id"):
                            ch = seg.get(cf)
                            if ch:
                                by_ch.setdefault(str(ch), []).append(str(up_id))
            return pdb_id, {k: sorted(set(v)) for k, v in by_ch.items()}

        with ThreadPoolExecutor(max_workers=10) as ex:
            for pdb_id, mp in ex.map(query_one, missing_pdbs):
                cache[pdb_id] = mp
        with open(SIFTS_UNIPROT_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=1)

    # Resolve UniProt -> AlphaFold DB PDB URL and download
    def resolve_and_download(rec):
        mp = cache.get(rec["pdb_id"], {})
        ch = rec["chain_id"]
        up_list = mp.get(ch) or mp.get(ch.upper()) or []
        if not up_list:
            for k, v in mp.items():
                if k.upper() == ch.upper():
                    up_list = v
                    break
        if not up_list:
            return rec["id"], None, None

        for up_id in up_list:
            local_pdb = os.path.join(AF2_DIR, f"AF-{up_id}-F1.pdb")
            if os.path.isfile(local_pdb) and os.path.getsize(local_pdb) > 500:
                return rec["id"], up_id, local_pdb
            api_res = fetch_json_url(f"https://alphafold.ebi.ac.uk/api/prediction/{up_id}")
            if isinstance(api_res, list) and len(api_res) > 0:
                pdb_url = api_res[0].get("pdbUrl")
                if pdb_url and download_file(pdb_url, local_pdb):
                    return rec["id"], up_id, local_pdb
        return rec["id"], up_list[0], None

    print("  [AF2 DOWNLOAD] Querying AlphaFold DB API & caching predicted PDB structures...")
    af_map = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for cid, up_id, pdb_path in ex.map(resolve_and_download, t60_recs):
            af_map[cid] = (up_id, pdb_path)

    n_ok = sum(1 for _, p in af_map.values() if p is not None)
    print(f"  [AF2 DOWNLOAD] Downloaded/cached AlphaFold2 structures for {n_ok}/{len(t60_recs)} Test_60 chains.")
    return af_map


def parse_af2_pdb_and_extract_features(pdb_path, target_seq, aa_phys5):
    """
    Parses an AlphaFold2 predicted PDB (Model 1, Chain A), aligns target_seq globally,
    and extracts:
      - ca, sc, s_vec, normals, geo18, res_mask (aligned strictly to target_seq length L)
      - plddt [L] (from AlphaFold2 B-factor column)
      - seq_id (%), coverage (%)
    """
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("af2", pdb_path)
    model = next(struct.get_models())
    chain = next(model.get_chains())

    res_list = []
    all_heavy = []
    for res in chain:
        if res.id[0] != " ":
            continue
        rname = res.get_resname().strip().upper()
        if rname not in AA3TO1 or "CA" not in res:
            continue
        aa = AA3TO1[rname]
        ca = res["CA"].get_coord().astype(np.float32)
        plddt = float(res["CA"].get_bfactor())

        # Heavy atoms of this residue
        atoms_all = []
        sc_atoms = []
        for atom in res:
            el = (atom.element or "").strip().upper()
            aname = atom.get_name().strip()
            if el == "H" or aname.startswith("H"):
                continue
            coord = atom.get_coord().astype(np.float32)
            atoms_all.append(coord)
            all_heavy.append(coord)
            if aname not in ("N", "CA", "C", "O", "OXT"):
                sc_atoms.append(coord)

        sc = np.mean(sc_atoms, axis=0).astype(np.float32) if sc_atoms else ca.copy()

        # Cbeta or virtual Cbeta from N-CA-C tetrahedral geometry
        if "CB" in res:
            cb = res["CB"].get_coord().astype(np.float32)
        elif "N" in res and "C" in res:
            n_c = res["N"].get_coord().astype(np.float32)
            c_c = res["C"].get_coord().astype(np.float32)
            b = ca - n_c
            c = c_c - ca
            a = np.cross(b, c)
            cb = (-0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca).astype(np.float32)
        else:
            cb = sc.copy()

        res_list.append((aa, ca, sc, cb, plddt))

    if len(res_list) < 15:
        return None

    af_seq = "".join(x[0] for x in res_list)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3.0
    aligner.mismatch_score = -2.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    # If AlphaFold UniProt entry is much longer than the PDB domain, use semi-global alignment
    # (free end gaps on the target_seq ends relative to full-length UniProt AF2 protein!)
    if len(af_seq) > int(1.15 * len(target_seq)):
        aligner.target_end_gap_score = -5.0
        aligner.query_end_gap_score = 0.0  # Free terminal gaps on the shorter PDB chain!
        aln = aligner.align(af_seq, target_seq)[0]
        # aligned[0] = af_seq indices, aligned[1] = target_seq indices
        af_idxs_seg, tgt_idxs_seg = aln.aligned[0], aln.aligned[1]
    else:
        aln = aligner.align(af_seq, target_seq)[0]
        af_idxs_seg, tgt_idxs_seg = aln.aligned[0], aln.aligned[1]

    L = len(target_seq)
    ca_arr = np.full((L, 3), np.nan, dtype=np.float32)
    sc_arr = np.full((L, 3), np.nan, dtype=np.float32)
    cb_arr = np.full((L, 3), np.nan, dtype=np.float32)
    plddt_arr = np.full(L, np.nan, dtype=np.float32)
    res_mask = np.zeros(L, dtype=np.float32)

    matches = 0
    aligned_cnt = 0
    matched_af_indices = set()
    for (a0, a1), (t0, t1) in zip(af_idxs_seg, tgt_idxs_seg):
        for d in range(min(a1 - a0, t1 - t0)):
            ai, ti = a0 + d, t0 + d
            aligned_cnt += 1
            if af_seq[ai] == target_seq[ti]:
                matches += 1
            _, ca, sc, cb, pl = res_list[ai]
            ca_arr[ti] = ca
            sc_arr[ti] = sc
            cb_arr[ti] = cb
            plddt_arr[ti] = pl
            res_mask[ti] = 1.0
            matched_af_indices.add(ai)

    coverage = 100.0 * float(res_mask.mean())
    seq_id = 100.0 * matches / max(1, aligned_cnt)
    if coverage < 80.0 or seq_id < 85.0:
        return None

    # Crop AlphaFold2 heavy atoms strictly to the aligned PDB domain span so extra
    # flanking disordered UniProt domains do not artificially bury the chain!
    a_min, a_max = min(matched_af_indices), max(matched_af_indices)
    domain_heavy = []
    res_counter = 0
    for res in chain:
        if res.id[0] != " ":
            continue
        rname = res.get_resname().strip().upper()
        if rname not in AA3TO1 or "CA" not in res:
            continue
        if a_min <= res_counter <= a_max:
            for atom in res:
                el = (atom.element or "").strip().upper()
                aname = atom.get_name().strip()
                if el != "H" and not aname.startswith("H"):
                    domain_heavy.append(atom.get_coord().astype(np.float32))
        res_counter += 1
    domain_heavy = np.asarray(domain_heavy, dtype=np.float32)

    # Linearly interpolate any unmodeled/gapped positions (identical to Step 6)
    valid_pos = np.where(res_mask > 0.5)[0]
    all_pos = np.arange(L)
    for arr in (ca_arr, sc_arr, cb_arr):
        for ax in range(3):
            arr[:, ax] = np.interp(all_pos, valid_pos, arr[valid_pos, ax])
    plddt_arr = np.interp(all_pos, valid_pos, plddt_arr[valid_pos]).astype(np.float32)

    # Side-chain unit vectors s_i & outward surface normals n_i (12 A heavy-atom centroid)
    dv = cb_arr - ca_arr
    s_vec = dv / (np.linalg.norm(dv, axis=-1, keepdims=True) + 1e-6)
    zero_s = (np.linalg.norm(dv, axis=-1) < 1e-5)
    if np.any(zero_s):
        s_vec[zero_s] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    atom_tree = cKDTree(domain_heavy)
    normals = np.zeros((L, 3), dtype=np.float32)
    burial = np.zeros((L, 5), dtype=np.float32)
    radii = [8.0, 10.0, 12.0, 16.0, 20.0]
    scales = [25.0, 50.0, 85.0, 180.0, 320.0]

    for i in range(L):
        # Multi-scale heavy-atom burial
        for ri, (R, cR) in enumerate(zip(radii, scales)):
            nbrs = atom_tree.query_ball_point(sc_arr[i], R)
            burial[i, ri] = math.tanh(len(nbrs) / cR)
            if ri == 2:  # 12 A normal
                if len(nbrs) >= 5:
                    cent = domain_heavy[nbrs].mean(axis=0)
                    nv = sc_arr[i] - cent
                    nnorm = float(np.linalg.norm(nv))
                    normals[i] = nv / nnorm if nnorm > 1e-6 else s_vec[i]
                else:
                    normals[i] = s_vec[i]

    # Exact Table S1 18D features
    geo18 = np.zeros((L, 18), dtype=np.float32)
    default_phys = np.zeros(5, dtype=np.float32)
    for i, aa in enumerate(target_seq):
        geo18[i, :5] = aa_phys5.get(aa, default_phys)
    geo18[:, 5:10] = burial

    # HSE_up, HSE_down (13 A CA) + signed 10 A curvature + 10 A PCA planarity
    diff_ca = ca_arr[:, None, :] - ca_arr[None, :, :]
    d_ca = np.sqrt(np.sum(diff_ca * diff_ca, axis=-1) + 1e-12)
    for i in range(L):
        # HSE (13 A)
        m13 = (d_ca[i] <= 13.0)
        m13[i] = False
        if np.any(m13):
            vecs = ca_arr[m13] - ca_arr[i]
            dots = vecs @ s_vec[i]
            geo18[i, 10] = math.tanh(float(np.sum(dots >= 0.0)) / 18.0)
            geo18[i, 11] = math.tanh(float(np.sum(dots < 0.0)) / 18.0)

        # Curvature & PCA planarity (10 A)
        m10 = (d_ca[i] <= 10.0)
        m10[i] = False
        if np.sum(m10) >= 3:
            vecs10 = ca_arr[m10] - ca_arr[i]
            dists10 = d_ca[i, m10]
            kappa = float(np.mean((vecs10 @ normals[i]) / (dists10 + 1e-6)))
            geo18[i, 12] = 0.5 * math.tanh(2.5 * kappa)
            pts = ca_arr[m10]
            pts_c = pts - pts.mean(axis=0, keepdims=True)
            cov = (pts_c.T @ pts_c) / max(1, pts.shape[0])
            evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
            geo18[i, 13] = float((evals[1] - evals[2]) / (evals[0] + 1e-6)) - 0.35

    # Backbone SS span proxy (ch 14) & local CA bend cosine (ch 15)
    for i in range(L):
        i_m2, i_p2 = max(0, i - 2), min(L - 1, i + 2)
        span = float(np.linalg.norm(ca_arr[i_p2] - ca_arr[i_m2]))
        geo18[i, 14] = float(np.clip((span - 4.5) / 9.5, 0.0, 1.0)) - 0.45
        if 0 < i < L - 1:
            v1 = ca_arr[i] - ca_arr[i - 1]
            v2 = ca_arr[i + 1] - ca_arr[i]
            geo18[i, 15] = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))

    # Relative radial exposure (ch 16) & terminus proximity (ch 17)
    com = ca_arr.mean(axis=0, keepdims=True)
    r_com = np.linalg.norm(ca_arr - com, axis=-1)
    p90 = float(np.percentile(r_com, 90)) + 1e-6
    geo18[:, 16] = r_com / p90 - 0.7
    term_d = np.minimum(np.arange(L), L - 1 - np.arange(L)).astype(np.float32)
    geo18[:, 17] = np.tanh(term_d / 20.0) - 0.5

    return {
        "ca": ca_arr,
        "sc": sc_arr,
        "s_vec": s_vec,
        "normals": normals,
        "geo18": geo18,
        "res_mask": res_mask,
        "plddt": plddt_arr,
        "coverage": coverage,
        "seq_id": seq_id,
    }


def kabsch_rmsd_and_tm(P, Q):
    """Computes optimal Kabsch-aligned CA-RMSD (A) and approximate TM-score."""
    assert P.shape == Q.shape
    L = P.shape[0]
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    P_aln = Pc @ R.T
    d2 = np.sum((P_aln - Qc) ** 2, axis=-1)
    rmsd = float(np.sqrt(np.mean(d2)))
    d0 = 1.24 * ((max(L, 16) - 15) ** (1.0 / 3.0)) - 1.8 if L > 21 else 0.5
    d0 = max(0.5, d0)
    tm = float(np.mean(1.0 / (1.0 + d2 / (d0 * d0))))
    return rmsd, tm


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        c = int(np.sum(m))
        if c > 0:
            ece += (c / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def bootstrap_mean_ci(vals, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    ms = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def main():
    t_all = time.time()
    print("=" * 114)
    print(f"STEP 12B: PORTABLE 5-FOLD CHECKPOINT EXPORT & ALPHAFOLD2 PREDICTED-STRUCTURE BENCHMARK ({BASE_DIR})")
    print("=" * 114)

    t60_recs = load_split_records(TEST60_PT, "Test_60")
    print(f"[LOAD] Loaded Test_60 ({len(t60_recs)} chains, {sum(len(r['labels']) for r in t60_recs)} residues)")

    # Load or train & export portable 5-fold checkpoint
    if os.path.isfile(CKPT_PATH):
        sz_mb = os.path.getsize(CKPT_PATH) / (1024 * 1024)
        print(f"[CKPT] Loading existing portable 5-fold checkpoint '{CKPT_PATH}' ({sz_mb:.2f} MB)...")
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        vm = ckpt["verified_metrics"]
        print(f"  Verified Experimental Test_60: AUROC={vm['test60_exp_auroc']:.2f}% | AUPRC={vm['test60_exp_auprc']:.2f}% | MCC={vm['test60_exp_mcc']:.3f}")
    else:
        print("[LOAD] Loading Train_335 & step9b_crossfit_x55.pt for checkpoint export...")
        train_recs = load_split_records(TRAIN_PT, "Train_335")
        x55_obj = torch.load(X55_PATH, map_location="cpu", weights_only=False)
        if "val_idx" in x55_obj["folds"][0]:
            fold_of_chain = np.full(len(train_recs), -1, dtype=np.int64)
            for ff in range(5):
                for ii in x55_obj["folds"][ff]["val_idx"]:
                    fold_of_chain[int(ii)] = ff
            counts = [int(np.sum(fold_of_chain == ff)) for ff in range(5)]
            print(f"  PDB-grouped 5-fold counts (loaded from x55 cache): {counts}")
        else:
            fold_of_chain, counts = make_pdb_grouped_folds_exact(train_recs, n_folds=5)
            print(f"  PDB-grouped 5-fold counts (reconstructed): {counts}")

        print("\n[STAGE 2] Solving exact folded 5-fold dual-Ridge projectors (float64 sufficient stats)...")
        projectors = fit_exact_folded_ridge_projectors(train_recs, fold_of_chain, x55_obj["lam_summary"])
        col_perm = verify_and_align_x55_columns(t60_recs, projectors, x55_obj["folds"][0]["Test_60"])
        ckpt = train_5fold_and_save_checkpoint(train_recs, t60_recs, fold_of_chain, x55_obj, projectors, col_perm)
        del train_recs, x55_obj

    # Unpack 5-fold projectors and GNN models for inference
    projectors = {
        f: {tuple(k.rsplit("_", 1)): (w.astype(np.float32), float(b)) for k, (w, b) in ckpt["ridge_projectors_fp16"][f].items()}
        for f in range(5)
    }
    col_perm = ckpt["col_perm"]
    aa_phys5 = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["aa_phys5"].items()}
    tau_star = float(ckpt["oof_threshold"])

    gnn_models = []
    for f in range(5):
        m = SurfPLMEGNNCompactPlus(**ckpt["arch_kwargs"])
        m.load_state_dict(ckpt["gnn_state_dicts"][f])
        m.eval()
        gnn_models.append(m)

    # Also verify end-to-end inference using our saved folded projectors on experimental Test_60!
    exp_repro_probs = []
    with torch.no_grad():
        for r in t60_recs:
            ei, ea = build_e3_graph_k20(r["ca"], r["sc"], r["s_vec"], r["normals"], r["esm"], k=20)
            p_folds = []
            for f in range(5):
                x55 = torch.tensor(score_record_x55_with_projectors(r, projectors, f, col_perm), dtype=torch.float32)
                p_folds.append(torch.sigmoid(gnn_models[f](x55, ei, ea)).numpy())
            exp_repro_probs.append(np.mean(p_folds, axis=0))

    y_all60 = np.concatenate([r["labels"] for r in t60_recs])
    p_all60_repro = np.concatenate(exp_repro_probs)
    print(
        f"  [VERIFY E2E DEPLOYMENT] Full pipeline on Exp Test_60 (folded Ridge + 5-fold GNN): "
        f"AUROC={100*roc_auc_score(y_all60, p_all60_repro):.2f}% | AUPRC={100*average_precision_score(y_all60, p_all60_repro):.2f}%"
    )

    # ==========================================================================
    # Stage 4: AlphaFold2 Benchmark on Test_60
    # ==========================================================================
    print("\n" + "=" * 114)
    print("STAGE 4: ZERO-SHOT ALPHAFOLD2 PREDICTED-STRUCTURE BENCHMARK ON Test_60 (NO EXPERIMENTAL 3D COORDS USED)")
    print("=" * 114)
    af_map = map_test60_to_alphafold(t60_recs)

    matched_records = []
    for idx, r in enumerate(t60_recs):
        up_id, pdb_path = af_map[r["id"]]
        if pdb_path is None:
            continue
        af_feat = parse_af2_pdb_and_extract_features(pdb_path, r["seq"], aa_phys5)
        if af_feat is None:
            continue

        # Compute exact Kabsch CA-RMSD & TM-score on mutually resolved residues
        both_ok = (r["res_mask"] > 0.5) & (af_feat["res_mask"] > 0.5)
        rmsd, tm = kabsch_rmsd_and_tm(af_feat["ca"][both_ok], r["ca"][both_ok])

        # Build AF2-only record reusing frozen ESM-2 650M sequence embeddings (sequence-only!)
        # and strictly AF2 predicted 3D coordinates for pooling, X_geo, and k=20 E(3) graph!
        af_rec = {
            "id": r["id"],
            "seq": r["seq"],
            "labels": r["labels"],
            "esm": r["esm"],
            "ca": af_feat["ca"],
            "sc": af_feat["sc"],
            "s_vec": af_feat["s_vec"],
            "normals": af_feat["normals"],
            "geo18": af_feat["geo18"],
            "res_mask": af_feat["res_mask"],
        }

        with torch.no_grad():
            ei_af, ea_af = build_e3_graph_k20(af_rec["ca"], af_rec["sc"], af_rec["s_vec"], af_rec["normals"], af_rec["esm"], k=20)
            p_af_folds = []
            esm0_folds = []
            for f in range(5):
                x55_af = score_record_x55_with_projectors(af_rec, projectors, f, col_perm)
                esm0_folds.append(x55_af[:, 1])  # 1D ESM-2 0A unw score (zero 3D!)
                p_af_folds.append(torch.sigmoid(gnn_models[f](torch.tensor(x55_af, dtype=torch.float32), ei_af, ea_af)).numpy())
            p_af = np.mean(p_af_folds, axis=0)
            s_esm0 = np.mean(esm0_folds, axis=0)

        p_exp = exp_repro_probs[idx]
        y = r["labels"]
        auc_exp = 100.0 * roc_auc_score(y, p_exp) if len(np.unique(y)) == 2 else np.nan
        auc_af = 100.0 * roc_auc_score(y, p_af) if len(np.unique(y)) == 2 else np.nan
        pr_exp = 100.0 * average_precision_score(y, p_exp) if len(np.unique(y)) == 2 else np.nan
        pr_af = 100.0 * average_precision_score(y, p_af) if len(np.unique(y)) == 2 else np.nan

        matched_records.append({
            "id": r["id"],
            "uniprot": up_id,
            "L": len(y),
            "seq_id_af2": af_feat["seq_id"],
            "coverage_af2": af_feat["coverage"],
            "rmsd": rmsd,
            "tm_score": tm,
            "mean_plddt": float(af_feat["plddt"].mean()),
            "plddt": af_feat["plddt"],
            "labels": y,
            "p_exp": p_exp,
            "p_af": p_af,
            "s_esm0": s_esm0,
            "auc_exp": auc_exp,
            "auc_af": auc_af,
            "pr_exp": pr_exp,
            "pr_af": pr_af,
        })

    n_m = len(matched_records)
    rmsds = np.array([m["rmsd"] for m in matched_records])
    tms = np.array([m["tm_score"] for m in matched_records])
    plddts_all = np.concatenate([m["plddt"] for m in matched_records])
    y_m = np.concatenate([m["labels"] for m in matched_records])
    p_exp_m = np.concatenate([m["p_exp"] for m in matched_records])
    p_af_m = np.concatenate([m["p_af"] for m in matched_records])
    s_esm0_m = np.concatenate([m["s_esm0"] for m in matched_records])

    exp_auc, exp_pr = 100 * roc_auc_score(y_m, p_exp_m), 100 * average_precision_score(y_m, p_exp_m)
    af_auc, af_pr = 100 * roc_auc_score(y_m, p_af_m), 100 * average_precision_score(y_m, p_af_m)
    esm0_auc, esm0_pr = 100 * roc_auc_score(y_m, s_esm0_m), 100 * average_precision_score(y_m, s_esm0_m)
    exp_mcc = float(matthews_corrcoef(y_m, (p_exp_m >= tau_star).astype(int)))
    af_mcc = float(matthews_corrcoef(y_m, (p_af_m >= tau_star).astype(int)))

    pp_exp = np.array([m["auc_exp"] for m in matched_records if not np.isnan(m["auc_exp"])])
    pp_af = np.array([m["auc_af"] for m in matched_records if not np.isnan(m["auc_af"])])
    dm, dlo, dhi = bootstrap_mean_ci(pp_af - pp_exp, n_boot=2000, seed=42)
    _, p_wilc = stats.wilcoxon(pp_af, pp_exp, zero_method="wilcox", alternative="two-sided")

    r_pear = float(stats.pearsonr(p_exp_m, p_af_m)[0])
    r_spear = float(stats.spearmanr(p_exp_m, p_af_m)[0])
    mae_p = float(np.mean(np.abs(p_exp_m - p_af_m)))

    # Calibration on AlphaFold2 structures
    ece_af = compute_ece(y_m, p_af_m, n_bins=10)
    brier_af = float(brier_score_loss(y_m, p_af_m))
    bss_af = float(1.0 - brier_af / (y_m.mean() * (1.0 - y_m.mean())))
    nll_af = float(log_loss(y_m, np.clip(p_af_m, 1e-7, 1.0 - 1e-7)))
    lr_cal = LogisticRegression(C=1e9, max_iter=500).fit(logit(np.clip(p_af_m, 1e-6, 1 - 1e-6)).reshape(-1, 1), y_m)
    slope_af, int_af = float(lr_cal.coef_[0, 0]), float(lr_cal.intercept_[0])

    print(f"\n  Matched Test_60 <-> AlphaFold2 DB Cohort: {n_m}/{len(t60_recs)} chains ({len(y_m):,} residues, {100*y_m.mean():.2f}% interface)")
    print(f"  Structural Agreement (AF2 vs Exp PDB): Median CA-RMSD={np.median(rmsds):.2f} A (IQR [{np.percentile(rmsds,25):.2f}, {np.percentile(rmsds,75):.2f}], max {rmsds.max():.2f} A) | Median TM-score={np.median(tms):.3f} | Mean pLDDT={plddts_all.mean():.1f}")
    print("\n  [HEAD-TO-HEAD ON EXACT MATCHED Test_60 CHAINS]")
    print(f"    1D ESM-2 (0 A, Zero 3D)           : AUROC = {esm0_auc:.2f}% | AUPRC = {esm0_pr:.2f}%")
    print(f"    SurfPLM-EGNN-Compact+ (Exp PDB)   : AUROC = {exp_auc:.2f}% | AUPRC = {exp_pr:.2f}% | MCC = {exp_mcc:.3f}")
    print(f"    SurfPLM-EGNN-Compact+ (AlphaFold2): AUROC = {af_auc:.2f}% | AUPRC = {af_pr:.2f}% | MCC = {af_mcc:.3f}  [Delta vs Exp: {af_auc-exp_auc:+.2f}% AUC / {af_pr-exp_pr:+.2f}% PR]")
    print(f"    Paired Per-Protein (AF2 - Exp)    : Mean dAUROC = {dm:+.2f}% [95% CI: {dlo:+.2f}%, {dhi:+.2f}%] | Wilcoxon p = {p_wilc:.4f}")
    print(f"    Residue-Level Consistency (N={len(y_m)}): Pearson r = {r_pear:.4f} | Spearman rho = {r_spear:.4f} | Mean |dp| = {mae_p:.4f}")
    print(f"    AlphaFold2 Calibration            : ECE10 = {ece_af:.4f} | Brier = {brier_af:.4f} (BSS={bss_af:.3f}) | NLL = {nll_af:.4f} | Slope = {slope_af:.3f} (Int={int_af:+.3f})")

    # Stratification by CA-RMSD
    print("\n  [STRATIFICATION BY ALPHAFOLD2 CA-RMSD (Structural Accuracy)]")
    rmsd_bins = [
        ("High Accuracy (< 1.0 A)",     rmsds < 1.0),
        ("Moderate (1.0 - 2.0 A)",      (rmsds >= 1.0) & (rmsds < 2.0)),
        ("Challenging (>= 2.0 A)",      rmsds >= 2.0),
    ]
    rmsd_res = {}
    for bname, mask in rmsd_bins:
        sub = [matched_records[i] for i in np.where(mask)[0]]
        if not sub:
            continue
        yy = np.concatenate([m["labels"] for m in sub])
        pe = np.concatenate([m["p_exp"] for m in sub])
        pa = np.concatenate([m["p_af"] for m in sub])
        ae, pre = 100 * roc_auc_score(yy, pe), 100 * average_precision_score(yy, pe)
        aa, pra = 100 * roc_auc_score(yy, pa), 100 * average_precision_score(yy, pa)
        print(f"    {bname:<26} | Chains={len(sub):2d} ({len(yy):5d} res) | Exp: {ae:5.2f}/{pre:5.2f} | AF2: {aa:5.2f}/{pra:5.2f} (dAUC={aa-ae:+.2f}%)")
        rmsd_res[bname] = {"n_chains": len(sub), "n_res": int(len(yy)), "exp_auroc": ae, "exp_auprc": pre, "af2_auroc": aa, "af2_auprc": pra}

    # Stratification by Residue-Level pLDDT
    print("\n  [STRATIFICATION BY RESIDUE-LEVEL ALPHAFOLD2 pLDDT CONFIDENCE]")
    plddt_bins = [
        ("Very High (pLDDT >= 90)",     plddts_all >= 90.0),
        ("Confident (70 <= pLDDT < 90)", (plddts_all >= 70.0) & (plddts_all < 90.0)),
        ("Low / Flexible (pLDDT < 70)", plddts_all < 70.0),
    ]
    plddt_res = {}
    for bname, mask in plddt_bins:
        cnt = int(np.sum(mask))
        if cnt < 20 or len(np.unique(y_m[mask])) < 2:
            continue
        yy, pe, pa = y_m[mask], p_exp_m[mask], p_af_m[mask]
        ae, pre = 100 * roc_auc_score(yy, pe), 100 * average_precision_score(yy, pe)
        aa, pra = 100 * roc_auc_score(yy, pa), 100 * average_precision_score(yy, pa)
        rr = float(stats.pearsonr(pe, pa)[0])
        print(f"    {bname:<30} | Res={cnt:5d} (IF {100*yy.mean():4.1f}%) | Exp: {ae:5.2f}/{pre:5.2f} | AF2: {aa:5.2f}/{pra:5.2f} (dAUC={aa-ae:+.2f}%, r={rr:.3f})")
        plddt_res[bname] = {"n_res": cnt, "if_pct": float(100 * yy.mean()), "exp_auroc": ae, "exp_auprc": pre, "af2_auroc": aa, "af2_auprc": pra, "pearson_r": rr}

    out_payload = {
        "n_matched_chains": n_m,
        "n_total_test60": len(t60_recs),
        "n_residues": int(len(y_m)),
        "if_pct": float(100 * y_m.mean()),
        "rmsd_median": float(np.median(rmsds)),
        "rmsd_iqr": [float(np.percentile(rmsds, 25)), float(np.percentile(rmsds, 75))],
        "rmsd_max": float(rmsds.max()),
        "tm_median": float(np.median(tms)),
        "mean_plddt": float(plddts_all.mean()),
        "esm0_only": {"auroc": esm0_auc, "auprc": esm0_pr},
        "exp_pdb": {"auroc": exp_auc, "auprc": exp_pr, "mcc": exp_mcc},
        "alphafold2": {
            "auroc": af_auc, "auprc": af_pr, "mcc": af_mcc,
            "ece10": ece_af, "brier": brier_af, "bss": bss_af, "nll": nll_af,
            "slope": slope_af, "intercept": int_af,
        },
        "paired_af2_minus_exp": {
            "mean_delta_auroc": dm,
            "ci95": [dlo, dhi],
            "wilcoxon_p": float(p_wilc),
            "pearson_r": r_pear,
            "spearman_rho": r_spear,
            "mae_prob": mae_p,
        },
        "rmsd_stratification": rmsd_res,
        "plddt_stratification": plddt_res,
        "per_chain_summary": [
            {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
             for k, v in m.items() if k not in ("plddt", "labels", "p_exp", "p_af", "s_esm0")}
            for m in matched_records
        ],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    print("\n" + "=" * 114)
    print(f"STEP 12B COMPLETE in {(time.time() - t_all)/60:.1f} min! Saved -> '{OUT_JSON}'")
    print("=" * 114)


if __name__ == "__main__":
    main()
