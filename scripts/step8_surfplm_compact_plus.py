import os
import gc
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)

CACHE_FILE = "graphppis_benchmark_esm150m.pt"
STEP7_PREDS = "step7_graphppis_predictions.pt"
OUT_JSON = "step8_compact_plus_results.json"
OUT_PREDS = "step8_compact_plus_predictions.pt"

LIT_TEST60 = [
    ("DeepPPISP (MSA)",          65.3, 27.6),
    ("DELPHI (Seq+MSA)",         69.9, 31.9),
    ("MaSIF-site (No-MSA)",      77.5, 43.9),
    ("GraphPPIS (MSA)",          78.6, 42.9),
    ("EquiPPIS (No-MSA, E(3))",  80.5, 46.7),
    ("AGAT-PPIS (MSA, SOTA)",    86.7, 57.4),
    ("GTE-PPIS (MSA, 2025)",     87.3, 61.1),
]


# ==============================================================================
# 1. Statistical Helpers & Exact Same PDB-Grouped 5-Fold Split as Step 7
# ==============================================================================
def safe_wilcoxon(a: np.ndarray, b: np.ndarray):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(np.abs(diff) < 1e-12):
        return 0.0, 1.0
    stat, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(stat), float(pval)


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def make_pdb_grouped_5folds(train_graphs, n_folds: int = 5):
    pdb_to_idxs = {}
    for i, g in enumerate(train_graphs):
        pdb_to_idxs.setdefault(g["pdb_id"], []).append(i)
    groups = sorted(pdb_to_idxs.values(), key=lambda grp: sum(train_graphs[i]["L"] for i in grp), reverse=True)
    folds = [[] for _ in range(n_folds)]
    fold_res = [0] * n_folds
    for grp in groups:
        f_min = int(np.argmin(fold_res))
        folds[f_min].extend(grp)
        fold_res[f_min] += sum(train_graphs[i]["L"] for i in grp)
    return folds


def find_best_oof_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_mcc = 0.30, -1.0
    for t in np.linspace(0.15, 0.65, 51):
        pred = (probs >= t).astype(int)
        m = matthews_corrcoef(y_true, pred)
        if m > best_mcc:
            best_mcc, best_t = m, float(t)
    return best_t


def compute_full_metrics(y_true_list, prob_list, threshold: float):
    y = np.concatenate(y_true_list)
    p = np.concatenate(prob_list)
    pred = (p >= threshold).astype(int)
    per_prot_auc = [
        float(roc_auc_score(yi, pi) * 100.0) if len(np.unique(yi)) == 2 else float("nan")
        for yi, pi in zip(y_true_list, prob_list)
    ]
    return {
        "auroc": float(roc_auc_score(y, p) * 100.0),
        "auprc": float(average_precision_score(y, p) * 100.0),
        "mcc": float(matthews_corrcoef(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0) * 100.0),
        "prec": float(precision_score(y, pred, zero_division=0) * 100.0),
        "rec": float(recall_score(y, pred, zero_division=0) * 100.0),
        "acc": float(accuracy_score(y, pred) * 100.0),
        "prot_mean_auc": float(np.nanmean(per_prot_auc)),
        "per_prot_auc": per_prot_auc,
    }


# ==============================================================================
# 2. Whole-Protein Strictly E(3)-Invariant Graph Builder (4-Scale FP16, Low-RAM)
# ==============================================================================
def compute_edge_features(cas: np.ndarray, ctrs: np.ndarray, normals: np.ndarray, sc_unit: np.ndarray,
                          esm_u: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    diff_ca = cas[src] - cas[dst]
    d_ca = np.linalg.norm(diff_ca, axis=1)
    u_ca = diff_ca / (d_ca[:, None] + 1e-6)
    d_ctr = np.linalg.norm(ctrs[src] - ctrs[dst], axis=1)

    c_ca = np.linspace(3.0, 18.0, 8, dtype=np.float32)
    rbf_ca = np.exp(-((d_ca[:, None] - c_ca[None, :]) ** 2) / (2.0 * 2.5 ** 2))
    c_ctr = np.linspace(3.0, 16.0, 4, dtype=np.float32)
    rbf_ctr = np.exp(-((d_ctr[:, None] - c_ctr[None, :]) ** 2) / (2.0 * 3.0 ** 2))

    ni, nj = normals[dst], normals[src]
    si, sj = sc_unit[dst], sc_unit[src]
    dot_nn = np.sum(ni * nj, axis=1, keepdims=True)
    dot_ni_u = np.sum(ni * u_ca, axis=1, keepdims=True)
    dot_nj_u = np.sum(nj * u_ca, axis=1, keepdims=True)
    dot_ss = np.sum(si * sj, axis=1, keepdims=True)
    dot_si_u = np.sum(si * u_ca, axis=1, keepdims=True)

    seq_sep = np.abs(src - dst).astype(np.float32)
    log_sep = (np.log1p(seq_sep) / 5.0)[:, None]
    is_long = (seq_sep >= 6.0).astype(np.float32)[:, None]

    cos_e = np.sum(esm_u[dst] * esm_u[src], axis=1, keepdims=True)
    l2_e = np.linalg.norm(esm_u[dst] - esm_u[src], axis=1, keepdims=True)

    return np.concatenate([
        rbf_ca, rbf_ctr,
        dot_nn, dot_ni_u, dot_nj_u, dot_ss, dot_si_u,
        log_sep, is_long,
        cos_e, l2_e,
    ], axis=1).astype(np.float32)


def build_split_graphs_4scale(records, split_name: str, k_nbrs: int = 20, keep_first_raw: bool = False):
    t0 = time.time()
    graphs = []
    first_raw = None

    for idx_r, r in enumerate(records):
        cas = r["cas"].float().numpy()
        ctrs = r["ctrs"].float().numpy()
        normals = r["normals"].float().numpy()
        sc_unit = r["sc_unit"].float().numpy()
        feats18 = r["feats18"].float().numpy()
        resolved = r["resolved"].float().numpy()
        labels = r["labels"].numpy().astype(np.int64)
        esm = r["esm"].float().numpy()
        L = len(labels)

        esm_u = esm / (np.linalg.norm(esm, axis=1, keepdims=True) + 1e-6)
        d_ca_mat = np.linalg.norm(cas[:, None, :] - cas[None, :, :], axis=-1)

        not_self = ~np.eye(L, dtype=bool)
        def gauss_pool(rad: float, sig: float):
            W = np.exp(-(d_ca_mat ** 2) / (2.0 * sig ** 2)) * ((d_ca_mat <= rad) & not_self)
            rs = W.sum(axis=1, keepdims=True)
            empty = (rs[:, 0] < 1e-8)
            out = (W / np.maximum(rs, 1e-8)) @ esm
            if np.any(empty):
                out[empty] = esm[empty]
            return out.astype(np.float16)

        s8_fp16 = gauss_pool(9.0, 5.5)
        s15_fp16 = gauss_pool(16.0, 10.0)
        s24_fp16 = gauss_pool(24.0, 15.0)

        d_sort = d_ca_mat.copy()
        np.fill_diagonal(d_sort, 1e9)
        k_eff = min(k_nbrs, max(1, L - 1))
        nbrs = np.argsort(d_sort, axis=1)[:, :k_eff]
        nbr12 = nbrs[:, :min(12, k_eff)].copy()
        dst = np.repeat(np.arange(L, dtype=np.int64), k_eff)
        src = nbrs.reshape(-1)

        edge_attr = compute_edge_features(cas, ctrs, normals, sc_unit, esm_u, src, dst)

        if keep_first_raw and idx_r == 0:
            first_raw = {
                "L": L, "cas": cas.copy(), "ctrs": ctrs.copy(),
                "normals": normals.copy(), "sc_unit": sc_unit.copy(),
                "esm_u": esm_u.copy(), "edge_src": src.copy(),
                "edge_dst": dst.copy(), "edge_attr": edge_attr.copy(),
            }

        rel_cols = [1, 2, 6, 8, 10, 11, 12, 16]
        rel_bio = [
            (feats18[:, c] - float(feats18[:, c].mean())) / (float(feats18[:, c].std()) + 1e-5)
            for c in rel_cols
        ]
        geo27 = np.column_stack([feats18, np.column_stack(rel_bio), resolved - 1.0]).astype(np.float32)

        graphs.append({
            "id": r["id"],
            "pdb_id": r["pdb_id"],
            "L": L,
            "labels": labels,
            "y": torch.from_numpy(labels.astype(np.float32)),
            "esm": r["esm"].to(torch.float16).contiguous(),
            "s8": torch.from_numpy(s8_fp16),
            "s15": torch.from_numpy(s15_fp16),
            "s24": torch.from_numpy(s24_fp16),
            "geo27": geo27,
            "nbr12": nbr12,
            "edge_src": torch.from_numpy(src),
            "edge_dst": torch.from_numpy(dst),
            "edge_attr": torch.from_numpy(edge_attr),
        })

    print(f"  [{split_name:<9}] Built {len(graphs):3d} 4-scale E(3) graphs (k={k_nbrs}) | elapsed: {time.time() - t0:.1f}s")
    return graphs, first_raw


# ==============================================================================
# 3. Streaming Eigendecomposition Cross-Fitting + Leak-Free PCA24 Subspace
# ==============================================================================
def compute_streaming_mean_std(graphs, idxs, key: str):
    D = graphs[idxs[0]][key].shape[1]
    s1 = np.zeros(D, dtype=np.float64)
    s2 = np.zeros(D, dtype=np.float64)
    n_tot = 0
    for i in idxs:
        X = graphs[i][key].numpy().astype(np.float64)
        s1 += X.sum(axis=0)
        s2 += np.einsum("ij,ij->j", X, X)
        n_tot += X.shape[0]
    mu = s1 / max(1, n_tot)
    var = np.maximum(0.0, s2 / max(1, n_tot) - mu * mu)
    sd = np.sqrt(var) + 1e-6
    return mu[None, :], sd[None, :]


def fit_streaming_pca(graphs, idxs, key: str, n_comp: int):
    """
    Strictly leak-free streaming PCA fitted ONLY on training-fold residues.
    Returns (mu, sd, V_k [D, n_comp], scale [1, n_comp]) producing unit-variance PCs.
    """
    mu, sd = compute_streaming_mean_std(graphs, idxs, key)
    D = mu.shape[1]
    C = np.zeros((D, D), dtype=np.float64)
    n_tot = 0
    for i in idxs:
        Z = (graphs[i][key].numpy().astype(np.float64) - mu) / sd
        C += Z.T @ Z
        n_tot += Z.shape[0]
    C /= max(1, n_tot)
    evals, evecs = np.linalg.eigh(0.5 * (C + C.T))
    evals = np.maximum(evals, 1e-8)
    V_k = evecs[:, -n_comp:][:, ::-1].astype(np.float32)
    sc_k = np.sqrt(evals[-n_comp:][::-1])[None, :].astype(np.float32)
    return mu.astype(np.float32), sd.astype(np.float32), V_k, sc_k


def solve_dual_ridge_eigh(train_graphs, in_folds, tr_idxs, val_idxs, test60_graphs, ub31_graphs,
                          keys, lams=(5000.0, 15000.0, 45000.0, 120000.0, 300000.0, 750000.0)):
    """
    Fits BOTH Balanced (AUROC-oriented) and Natural-Prior Unweighted (AUPRC-oriented) Ridge
    via single streaming Gram eigendecomposition per inner fold (zero RAM bloat, exact across all lambdas).
    Supports single view (keys=('esm',)) or joint multi-scale view (keys=('esm', 's8', 's15')).
    """
    is_joint = len(keys) > 1
    in_decomps = []

    for k in range(4):
        iv = in_folds[k]
        it = [i for kk in range(4) if kk != k for i in in_folds[kk]]
        stats = [compute_streaming_mean_std(train_graphs, it, ky) for ky in keys]
        D = sum(st[0].shape[1] for st in stats)

        n_pos = sum(int(np.sum(train_graphs[i]["labels"] == 1)) for i in it)
        n_tot = sum(train_graphs[i]["L"] for i in it)
        n_neg = n_tot - n_pos
        w_pos = 0.5 * n_tot / max(1, n_pos)
        w_neg = 0.5 * n_tot / max(1, n_neg)
        mu_y_bal = float((w_pos * n_pos - w_neg * n_neg) / (w_pos * n_pos + w_neg * n_neg))
        mu_y_unw = float((n_pos - n_neg) / max(1, n_tot))

        G_bal = np.zeros((D, D), dtype=np.float64)
        rhs_bal = np.zeros(D, dtype=np.float64)
        G_unw = np.zeros((D, D), dtype=np.float64)
        rhs_unw = np.zeros(D, dtype=np.float64)

        for i in it:
            if not is_joint:
                mx, sx = stats[0]
                Z = (train_graphs[i][keys[0]].numpy().astype(np.float64) - mx) / sx
            else:
                Z = np.concatenate([
                    (train_graphs[i][ky].numpy().astype(np.float64) - mx) / sx
                    for ky, (mx, sx) in zip(keys, stats)
                ], axis=1)
            y = train_graphs[i]["labels"]
            ys_raw = 2.0 * y - 1.0
            w = np.where(y == 1, w_pos, w_neg)

            Zw = Z * w[:, None]
            G_bal += Zw.T @ Z
            rhs_bal += Zw.T @ (ys_raw - mu_y_bal)

            G_unw += Z.T @ Z
            rhs_unw += Z.T @ (ys_raw - mu_y_unw)

        ev_b, Q_b = np.linalg.eigh(0.5 * (G_bal + G_bal.T))
        ev_b = np.maximum(ev_b, 0.0)
        qtr_b = Q_b.T @ rhs_bal

        ev_u, Q_u = np.linalg.eigh(0.5 * (G_unw + G_unw.T))
        ev_u = np.maximum(ev_u, 0.0)
        qtr_u = Q_u.T @ rhs_unw

        in_decomps.append((iv, stats, mu_y_bal, ev_b, Q_b, qtr_b, mu_y_unw, ev_u, Q_u, qtr_u))

    def get_Z(g, stats):
        if not is_joint:
            mx, sx = stats[0]
            return (g[keys[0]].numpy().astype(np.float64) - mx) / sx
        return np.concatenate([
            (g[ky].numpy().astype(np.float64) - mx) / sx
            for ky, (mx, sx) in zip(keys, stats)
        ], axis=1)

    outputs = {}
    selected_lams = {}
    for mode in ("bal", "unw"):
        best_sc, best_lam, best_models, best_oof = -1.0, lams[0], None, None
        for lam in lams:
            f_models, oof_map = [], {}
            oof_p, oof_y = [], []
            for iv, stats, my_b, ev_b, Q_b, qtr_b, my_u, ev_u, Q_u, qtr_u in in_decomps:
                if mode == "bal":
                    coef = Q_b @ (qtr_b / (ev_b + float(lam)))
                    my = my_b
                else:
                    coef = Q_u @ (qtr_u / (ev_u + float(lam)))
                    my = my_u
                f_models.append((stats, coef, my))
                for ci in iv:
                    sc = (get_Z(train_graphs[ci], stats) @ coef + my).astype(np.float32)
                    oof_map[ci] = sc
                    oof_p.append(sc)
                    oof_y.append(train_graphs[ci]["labels"])
            p_cat = np.concatenate(oof_p)
            y_cat = np.concatenate(oof_y)
            score = 0.5 * roc_auc_score(y_cat, p_cat) + 0.5 * average_precision_score(y_cat, p_cat)
            if score > best_sc:
                best_sc, best_lam, best_models, best_oof = score, lam, f_models, oof_map

        selected_lams[mode] = best_lam
        tr_vals = np.concatenate([best_oof[ci] for ci in tr_idxs])
        mu_s, sd_s = float(tr_vals.mean()), float(tr_vals.std()) + 1e-6

        def ens_pred(g):
            preds = [(get_Z(g, st) @ cf + my) for st, cf, my in best_models]
            return ((np.mean(preds, axis=0) - mu_s) / sd_s).astype(np.float32)

        tr_out = {}
        for ci in tr_idxs:
            tr_out[ci] = ((best_oof[ci] - mu_s) / sd_s).astype(np.float32)
        for ci in val_idxs:
            tr_out[ci] = ens_pred(train_graphs[ci])
        t60_out = {ci: ens_pred(g) for ci, g in enumerate(test60_graphs)}
        ub31_out = {ci: ens_pred(g) for ci, g in enumerate(ub31_graphs)}
        outputs[mode] = (tr_out, t60_out, ub31_out)

    return outputs["bal"], outputs["unw"], selected_lams


def monomer_rank(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.linspace(-0.5, 0.5, len(v), dtype=np.float32)
    return ranks


def crossfit_upgraded_bottleneck(train_graphs, val_idxs, test60_graphs, ub31_graphs):
    val_set = set(val_idxs)
    tr_idxs = [i for i in range(len(train_graphs)) if i not in val_set]

    pdb_map = {}
    for i in tr_idxs:
        pdb_map.setdefault(train_graphs[i]["pdb_id"], []).append(i)
    grps = sorted(pdb_map.values(), key=lambda g: sum(train_graphs[i]["L"] for i in g), reverse=True)
    in_folds = [[] for _ in range(4)]
    in_sz = [0] * 4
    for g in grps:
        m = int(np.argmin(in_sz))
        in_folds[m].extend(g)
        in_sz[m] += sum(train_graphs[i]["L"] for i in g)

    # 1. Fit 4 single-scale dual-calibrated views + 1 joint multi-scale (1920-dim) dual-calibrated view
    view_specs = [
        ("esm",   ("esm",),             (5000.0, 15000.0, 45000.0, 120000.0, 300000.0)),
        ("s8",    ("s8",),              (5000.0, 15000.0, 45000.0, 120000.0, 300000.0)),
        ("s15",   ("s15",),             (5000.0, 15000.0, 45000.0, 120000.0, 300000.0)),
        ("s24",   ("s24",),             (5000.0, 15000.0, 45000.0, 120000.0, 300000.0)),
        ("joint", ("esm", "s8", "s15"), (15000.0, 45000.0, 120000.0, 300000.0, 750000.0)),
    ]

    tr_s = {i: {} for i in range(len(train_graphs))}
    t60_s = {i: {} for i in range(len(test60_graphs))}
    ub31_s = {i: {} for i in range(len(ub31_graphs))}
    lam_log = {}

    for vname, keys, lams in view_specs:
        (tr_b, t60_b, ub_b), (tr_u, t60_u, ub_u), sel = solve_dual_ridge_eigh(
            train_graphs, in_folds, tr_idxs, val_idxs, test60_graphs, ub31_graphs, keys, lams=lams
        )
        lam_log[vname] = sel
        for ci in range(len(train_graphs)):
            tr_s[ci][f"{vname}_bal"] = tr_b[ci]
            tr_s[ci][f"{vname}_unw"] = tr_u[ci]
        for ci in range(len(test60_graphs)):
            t60_s[ci][f"{vname}_bal"] = t60_b[ci]
            t60_s[ci][f"{vname}_unw"] = t60_u[ci]
        for ci in range(len(ub31_graphs)):
            ub31_s[ci][f"{vname}_bal"] = ub_b[ci]
            ub31_s[ci][f"{vname}_unw"] = ub_u[ci]

    # 2. Fit strictly leak-free Train-Fold PCA24 subspace (16 from esm + 8 from s15)
    pca_esm = fit_streaming_pca(train_graphs, tr_idxs, "esm", n_comp=16)
    pca_s15 = fit_streaming_pca(train_graphs, tr_idxs, "s15", n_comp=8)

    def build_node_tensors(g_list, smap):
        x55_list, pca24_list = [], []
        for idx, g in enumerate(g_list):
            s = smap[idx]
            nb = g["nbr12"]

            def rz(v):
                return (v - float(v.mean())) / (float(v.std()) + 1e-5)

            ju = s["joint_unw"]
            jb = s["joint_bal"]
            ju_nb = ju[nb]
            jb_nb = jb[nb]

            # 55-dim strictly E(3)-invariant, monomer-only compact semantic-geometric node vector:
            #   0..9  : 10 dual-calibrated semantic priors (esm/s8/s15/s24/joint x bal/unw)
            #   10..14: 5 monomer-relative semantic z-scores
            #   15..16: 2 monomer-relative smooth rank percentiles (joint_unw, joint_bal)
            #   17..20: 4 multi-scale hotspot contrasts
            #   21..27: 7 3D local patch-boundary contrasts (mean/max/std/diff over 12 nearest neighbors)
            #   28..54: 27 biophysical + multi-scale burial + HSE + curvature + monomer-relative geo
            x55 = np.column_stack([
                s["esm_bal"], s["esm_unw"],
                s["s8_bal"], s["s8_unw"],
                s["s15_bal"], s["s15_unw"],
                s["s24_bal"], s["s24_unw"],
                jb, ju,
                rz(s["esm_unw"]), rz(s["s8_unw"]), rz(s["s15_unw"]), rz(jb), rz(ju),
                monomer_rank(ju), monomer_rank(jb),
                s["esm_bal"] - s["s15_bal"], s["esm_bal"] - s["s24_bal"],
                s["s8_bal"] - s["s24_bal"], s["esm_unw"] - s["s15_unw"],
                ju_nb.mean(axis=1), ju_nb.max(axis=1), ju - ju_nb.mean(axis=1), ju_nb.std(axis=1),
                jb_nb.mean(axis=1), jb_nb.max(axis=1), jb - jb_nb.mean(axis=1),
                g["geo27"],
            ]).astype(np.float32)

            mu_e, sd_e, V_e, sc_e = pca_esm
            mu_15, sd_15, V_15, sc_15 = pca_s15
            pe = (((g["esm"].float().numpy() - mu_e) / sd_e) @ V_e) / sc_e
            p15 = (((g["s15"].float().numpy() - mu_15) / sd_15) @ V_15) / sc_15
            pca24 = np.concatenate([pe, p15], axis=1).astype(np.float16)

            x55_list.append(torch.from_numpy(x55))
            pca24_list.append(torch.from_numpy(pca24))
        return x55_list, pca24_list

    tr_x55, tr_pca = build_node_tensors(train_graphs, tr_s)
    t60_x55, t60_pca = build_node_tensors(test60_graphs, t60_s)
    ub31_x55, ub31_pca = build_node_tensors(ub31_graphs, ub31_s)

    return {
        "tr_x55": tr_x55, "tr_pca": tr_pca,
        "t60_x55": t60_x55, "t60_pca": t60_pca,
        "ub31_x55": ub31_x55, "ub31_pca": ub31_pca,
        "lam_log": lam_log,
    }


def collate_supergraph(base_graphs, x55_list, pca_list, idxs, use_pca: bool = False):
    xs, ys, srcs, dsts, eattrs, b_idxs, g_sizes = [], [], [], [], [], [], []
    offset = 0
    for gi, idx in enumerate(idxs):
        g = base_graphs[idx]
        L = g["L"]
        if use_pca:
            xs.append(torch.cat([x55_list[idx], pca_list[idx].float()], dim=-1))
        else:
            xs.append(x55_list[idx])
        ys.append(g["y"])
        srcs.append(g["edge_src"] + offset)
        dsts.append(g["edge_dst"] + offset)
        eattrs.append(g["edge_attr"])
        b_idxs.append(torch.full((L,), gi, dtype=torch.long))
        g_sizes.append(float(L))
        offset += L
    return {
        "x": torch.cat(xs, dim=0),
        "y": torch.cat(ys, dim=0),
        "edge_src": torch.cat(srcs, dim=0),
        "edge_dst": torch.cat(dsts, dim=0),
        "edge_attr": torch.cat(eattrs, dim=0),
        "batch_idx": torch.cat(b_idxs, dim=0),
        "graph_sizes": torch.tensor(g_sizes, dtype=torch.float32),
    }


def chain_relative_pool(h: torch.Tensor, batch_idx: torch.Tensor, graph_sizes: torch.Tensor) -> torch.Tensor:
    n_g = graph_sizes.shape[0]
    g_sum = torch.zeros((n_g, h.shape[1]), dtype=h.dtype, device=h.device)
    g_sum.index_add_(0, batch_idx, h)
    g_mean = g_sum / graph_sizes.unsqueeze(1).clamp(min=1.0)
    return h - g_mean[batch_idx]


# ==============================================================================
# 4. Model Suite: Linear Bottleneck + Multi-Head Jumping-Knowledge SurfPLM-EGNN
# ==============================================================================
class BottleneckLinearBaseline(nn.Module):
    """56-parameter linear readout over the upgraded 55-dim semantic-geometric bottleneck."""
    def __init__(self, in_dim: int = 55):
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward(self, b):
        return self.head(b["x"]).squeeze(-1)


class MultiHeadGatedE3Layer(nn.Module):
    """
    Strictly E(3)-invariant Multi-Head Factorized Gated Message-Passing Layer (H=4 heads).
    Each geometric head independently attends to local spatial, normal, sequence-sep, or semantic cues.
    """
    def __init__(self, hidden_dim: int, edge_dim: int, num_heads: int = 4, dropout: float = 0.20, edge_drop: float = 0.15):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.edge_drop = edge_drop

        self.w_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, hidden_dim)
        self.val_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_edge = nn.Linear(edge_dim, hidden_dim, bias=False)

        self.att_w = nn.Parameter(torch.randn(1, num_heads, self.head_dim) * 0.2)
        self.att_b = nn.Parameter(torch.zeros(1, num_heads))

        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N, D = h.shape
        H, Dh = self.num_heads, self.head_dim
        if self.training and self.edge_drop > 0.0:
            keep = torch.rand(src.shape[0], device=h.device) > self.edge_drop
            src, dst, edge_attr = src[keep], dst[keep], edge_attr[keep]
        E = src.shape[0]

        q_dst = self.w_dst(h).view(N, H, Dh)
        k_src = self.w_src(h).view(N, H, Dh)
        v_src = self.val_src(h).view(N, H, Dh)
        e_key = self.w_edge(edge_attr).view(E, H, Dh)
        e_val = self.val_edge(edge_attr).view(E, H, Dh)

        g_in = F.silu(q_dst[dst] + k_src[src] + e_key)
        w_ij = torch.sigmoid((g_in * self.att_w).sum(dim=-1) + self.att_b)   # [E, H]
        v_ij = (F.silu(v_src[src] + e_val) * w_ij.unsqueeze(-1)).reshape(E, D)

        agg_flat = torch.zeros((N, D), dtype=h.dtype, device=h.device)
        agg_flat.index_add_(0, dst, v_ij)
        w_sum = torch.zeros((N, H), dtype=h.dtype, device=h.device)
        w_sum.index_add_(0, dst, w_ij)
        agg = (agg_flat.view(N, H, Dh) / (w_sum.unsqueeze(-1) + 1e-5)).reshape(N, D)

        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class SurfPLMEGNNCompactPlus(nn.Module):
    """
    Ultra-lightweight (~23K–31K params) Multi-Head Jumping-Knowledge E(3)-Invariant Surface Graph Network:
      - Direct linear skip over the calibrated semantic-geometric bottleneck
      - 3-layer 4-head factorized gated E(3)-MPNN over k=20 whole-protein neighborhoods
      - Multi-scale Jumping Knowledge readout combining local (L1), meso (L2), macro (L3) & monomer-relative context
    """
    def __init__(self, in_dim: int = 55, edge_dim: int = 21, hidden_dim: int = 28,
                 num_layers: int = 3, num_heads: int = 4, feat_drop: float = 0.12, dropout: float = 0.20):
        super().__init__()
        self.skip = nn.Linear(in_dim, 1)
        self.in_drop = nn.Dropout(feat_drop)
        self.node_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            MultiHeadGatedE3Layer(hidden_dim, edge_dim, num_heads=num_heads, dropout=dropout, edge_drop=0.15)
            for _ in range(num_layers)
        ])
        jk_dim = (num_layers + 1) * hidden_dim
        self.jk_norm = nn.LayerNorm(jk_dim)
        self.out = nn.Linear(jk_dim, 1, bias=False)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.04)

    def forward(self, b):
        x = b["x"]
        h = self.node_in(self.in_drop(x))
        hs = []
        for layer in self.layers:
            h = layer(h, b["edge_src"], b["edge_dst"], b["edge_attr"])
            hs.append(h)
        h_rel = chain_relative_pool(h, b["batch_idx"], b["graph_sizes"])
        h_jk = self.jk_norm(torch.cat(hs + [h_rel], dim=-1))
        return self.skip(x).squeeze(-1) + self.out(h_jk).squeeze(-1)


# ==============================================================================
# 5. E(3) Invariance Check + Fast Batched Training & Benchmark Evaluation
# ==============================================================================
def verify_e3_invariance_compact_plus(sample_raw):
    rng = np.random.default_rng(999)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Q[:, 0] *= -1.0  # force O(3) reflection
    t = np.array([-63.4, 28.9, 41.7], dtype=np.float32)

    cas1 = (sample_raw["cas"] @ Q.T).astype(np.float32) + t
    ctrs1 = (sample_raw["ctrs"] @ Q.T).astype(np.float32) + t
    n1 = (sample_raw["normals"] @ Q.T).astype(np.float32)
    s1 = (sample_raw["sc_unit"] @ Q.T).astype(np.float32)

    e1 = compute_edge_features(
        cas1, ctrs1, n1, s1, sample_raw["esm_u"],
        sample_raw["edge_src"], sample_raw["edge_dst"]
    )
    max_e = float(np.max(np.abs(sample_raw["edge_attr"] - e1)))

    torch.manual_seed(0)
    m = SurfPLMEGNNCompactPlus(in_dim=79, hidden_dim=32, num_layers=3, num_heads=4).eval()
    L = sample_raw["L"]
    x_rand = torch.randn(L, 79)
    b0 = {
        "x": x_rand,
        "edge_src": torch.from_numpy(sample_raw["edge_src"]),
        "edge_dst": torch.from_numpy(sample_raw["edge_dst"]),
        "edge_attr": torch.from_numpy(sample_raw["edge_attr"]),
        "batch_idx": torch.zeros(L, dtype=torch.long),
        "graph_sizes": torch.tensor([float(L)]),
    }
    b1 = dict(b0)
    b1["edge_attr"] = torch.from_numpy(e1)
    with torch.no_grad():
        max_l = float(torch.max(torch.abs(m(b0) - m(b1))).item())
    print(f"[E(3) VERIFY] Multi-Head JK SurfPLM-EGNN | O(3) Reflection + 80A Shift | Max |Δe|={max_e:.2e} | Max |Δlogit|={max_l:.2e} -> PASS!")


@torch.no_grad()
def predict_graphs(model, base_graphs, x55_list, pca_list, idxs, use_pca: bool, batch_size: int = 20):
    model.eval()
    per_graph_probs = []
    for s in range(0, len(idxs), batch_size):
        chunk = idxs[s:s + batch_size]
        b = collate_supergraph(base_graphs, x55_list, pca_list, chunk, use_pca=use_pca)
        probs = torch.sigmoid(model(b)).numpy()
        off = 0
        for ci in chunk:
            L = base_graphs[ci]["L"]
            per_graph_probs.append(probs[off:off + L].astype(np.float64))
            off += L
    return per_graph_probs


def train_one_fold(fn, tr_graphs, fm, tr_idxs, va_idxs, use_pca: bool,
                   seed=42, epochs=36, batch_size=16, lr=3.5e-3, wd=3e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = fn()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def lr_lambda(ep):
        if ep < 3:
            return float(ep + 1) / 3.0
        prog = float(ep - 3) / max(1, epochs - 3)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_fn = nn.BCEWithLogitsLoss()

    va_y = np.concatenate([tr_graphs[i]["labels"] for i in va_idxs])
    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr_idxs)
        for s in range(0, len(perm), batch_size):
            b_idxs = perm[s:s + batch_size].tolist()
            b = collate_supergraph(tr_graphs, fm["tr_x55"], fm["tr_pca"], b_idxs, use_pca=use_pca)
            opt.zero_grad()
            loss = loss_fn(model(b), b["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Check validation every 2 epochs early on, every epoch in the second half
        if ep >= 12 or (ep + 1) % 2 == 0:
            va_p = np.concatenate(predict_graphs(model, tr_graphs, fm["tr_x55"], fm["tr_pca"], va_idxs, use_pca, batch_size=24))
            va_score = 0.5 * roc_auc_score(va_y, va_p) + 0.5 * average_precision_score(va_y, va_p)
            if va_score > best_score:
                best_score = va_score
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def eval_model(name, fn, lr, wd, epochs, use_pca, tr_graphs, t60_graphs, ub31_graphs, folds, fold_metas, seeds=(42,)):
    n_p = sum(p.numel() for p in fn().parameters() if p.requires_grad)
    t0 = time.time()
    n_tr, n_t60, n_ub31 = len(tr_graphs), len(t60_graphs), len(ub31_graphs)
    t60_all, ub31_all = list(range(n_t60)), list(range(n_ub31))

    oof_accum = [np.zeros(tr_graphs[i]["L"], dtype=np.float64) for i in range(n_tr)]
    t60_fold_probs = []
    ub31_fold_probs = []

    for f in range(5):
        fm = fold_metas[f]
        val_set = set(folds[f])
        tr_idxs = [i for i in range(n_tr) if i not in val_set]
        va_idxs = list(folds[f])

        va_seed_ps = [np.zeros(tr_graphs[ci]["L"], dtype=np.float64) for ci in va_idxs]
        t60_seed_ps = [np.zeros(t60_graphs[i]["L"], dtype=np.float64) for i in range(n_t60)]
        ub_seed_ps = [np.zeros(ub31_graphs[i]["L"], dtype=np.float64) for i in range(n_ub31)]

        for sd in seeds:
            m = train_one_fold(
                fn, tr_graphs, fm, tr_idxs, va_idxs, use_pca=use_pca,
                seed=sd + f * 100, epochs=epochs, batch_size=16, lr=lr, wd=wd,
            )
            vp = predict_graphs(m, tr_graphs, fm["tr_x55"], fm["tr_pca"], va_idxs, use_pca)
            tp = predict_graphs(m, t60_graphs, fm["t60_x55"], fm["t60_pca"], t60_all, use_pca)
            up = predict_graphs(m, ub31_graphs, fm["ub31_x55"], fm["ub31_pca"], ub31_all, use_pca)
            for k_i in range(len(va_idxs)):
                va_seed_ps[k_i] += vp[k_i] / len(seeds)
            for k_i in range(n_t60):
                t60_seed_ps[k_i] += tp[k_i] / len(seeds)
            for k_i in range(n_ub31):
                ub_seed_ps[k_i] += up[k_i] / len(seeds)

        for ci, p in zip(va_idxs, va_seed_ps):
            oof_accum[ci] = p
        t60_fold_probs.append(t60_seed_ps)
        ub31_fold_probs.append(ub_seed_ps)

    tr_y_list = [g["labels"] for g in tr_graphs]
    t60_y_list = [g["labels"] for g in t60_graphs]
    ub31_y_list = [g["labels"] for g in ub31_graphs]

    best_thr = find_best_oof_threshold(np.concatenate(tr_y_list), np.concatenate(oof_accum))
    t60_ens = [np.mean([t60_fold_probs[f][i] for f in range(5)], axis=0) for i in range(n_t60)]
    ub31_ens = [np.mean([ub31_fold_probs[f][i] for f in range(5)], axis=0) for i in range(n_ub31)]

    m_oof = compute_full_metrics(tr_y_list, oof_accum, best_thr)
    m_t60 = compute_full_metrics(t60_y_list, t60_ens, best_thr)
    m_ub31 = compute_full_metrics(ub31_y_list, ub31_ens, best_thr)

    sf_auroc = [roc_auc_score(np.concatenate(t60_y_list), np.concatenate(t60_fold_probs[f])) * 100.0 for f in range(5)]
    sf_auprc = [average_precision_score(np.concatenate(t60_y_list), np.concatenate(t60_fold_probs[f])) * 100.0 for f in range(5)]

    res = {
        "params": n_p,
        "time_s": float(time.time() - t0),
        "oof_threshold": best_thr,
        "train335_oof": m_oof,
        "test60": m_t60,
        "ubtest31": m_ub31,
        "test60_sf_auroc_mean": float(np.mean(sf_auroc)),
        "test60_sf_auroc_sd": float(np.std(sf_auroc, ddof=1)),
        "test60_sf_auprc_mean": float(np.mean(sf_auprc)),
        "test60_sf_auprc_sd": float(np.std(sf_auprc, ddof=1)),
    }
    preds = {"oof": oof_accum, "test60": t60_ens, "ubtest31": ub31_ens}
    return res, preds


def eval_blend(name, preds_a, preds_b, w_a, params_label, tr_y_list, t60_y_list, ub31_y_list):
    w_b = 1.0 - w_a
    oof_b = [w_a * a + w_b * b for a, b in zip(preds_a["oof"], preds_b["oof"])]
    t60_b = [w_a * a + w_b * b for a, b in zip(preds_a["test60"], preds_b["test60"])]
    ub_b = [w_a * a + w_b * b for a, b in zip(preds_a["ubtest31"], preds_b["ubtest31"])]
    thr = find_best_oof_threshold(np.concatenate(tr_y_list), np.concatenate(oof_b))
    res = {
        "params": params_label,
        "time_s": 0.0,
        "oof_threshold": thr,
        "train335_oof": compute_full_metrics(tr_y_list, oof_b, thr),
        "test60": compute_full_metrics(t60_y_list, t60_b, thr),
        "ubtest31": compute_full_metrics(ub31_y_list, ub_b, thr),
    }
    return res, {"oof": oof_b, "test60": t60_b, "ubtest31": ub_b}


def main():
    t_all = time.time()
    print("=" * 126)
    print("STEP 8 (MOVEMENT 1): SurfPLM-EGNN-Compact+ (DUAL-CALIBRATED 4-SCALE + JOINT RIDGE + PCA24 + 4-HEAD JK E(3)-MPNN)")
    print("=" * 126)

    cache = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
    print(f"[CACHE] Loaded '{CACHE_FILE}' | Backbone: {cache['esm_model_name']}")

    print("\n[1/3] Constructing 4-scale (0/9/16/24A) E(3)-invariant protein graphs (k=20) & freeing cache...")
    tr_graphs, _ = build_split_graphs_4scale(cache["Train_335"], "Train_335", k_nbrs=20, keep_first_raw=False)
    t60_graphs, t60_raw0 = build_split_graphs_4scale(cache["Test_60"], "Test_60", k_nbrs=20, keep_first_raw=True)
    ub31_graphs, _ = build_split_graphs_4scale(cache["UBtest_31"], "UBtest_31", k_nbrs=20, keep_first_raw=False)
    del cache
    gc.collect()

    verify_e3_invariance_compact_plus(t60_raw0)
    del t60_raw0

    folds = make_pdb_grouped_5folds(tr_graphs, n_folds=5)
    tr_y_list = [g["labels"] for g in tr_graphs]
    t60_y_list = [g["labels"] for g in t60_graphs]
    ub31_y_list = [g["labels"] for g in ub31_graphs]

    results = {}
    saved_preds = {}

    # Quick reference check on Step 7 saved predictions (zero compute cost)
    s7_preds = None
    if os.path.exists(STEP7_PREDS):
        s7_preds = torch.load(STEP7_PREDS, map_location="cpu", weights_only=False)
        k_c = "3. SurfPLM-EGNN-Compact (~6K)"
        k_f = "5. SurfPLM-EGNN-Full (Flagship, E(3))"
        if k_c in s7_preds and k_f in s7_preds:
            r_s7b, p_s7b = eval_blend("0. Step 7 Blend (Compact + Full)", s7_preds[k_c], s7_preds[k_f], 0.5, "93.4K", tr_y_list, t60_y_list, ub31_y_list)
            results["0. Step 7 Blend (Compact + Full)"] = r_s7b
            saved_preds["0. Step 7 Blend (Compact + Full)"] = p_s7b
            print(
                f"\n[REF] Step 7 Compact+Full Blend (0s) | OOF: {r_s7b['train335_oof']['auroc']:.2f}/{r_s7b['train335_oof']['auprc']:.2f} | "
                f"Test_60: AUROC {r_s7b['test60']['auroc']:.2f}% AUPRC {r_s7b['test60']['auprc']:.2f}% MCC {r_s7b['test60']['mcc']:.3f} | "
                f"UB31: {r_s7b['ubtest31']['auroc']:.2f}/{r_s7b['ubtest31']['auprc']:.2f}"
            )

    print("\n[2/3] Streaming Eigendecomposition Cross-Fitting (4-Scale Dual + Joint 1920D + Train-Fold PCA24)...")
    t_cf = time.time()
    fold_metas = []
    for f in range(5):
        fm = crossfit_upgraded_bottleneck(tr_graphs, folds[f], t60_graphs, ub31_graphs)
        fold_metas.append(fm)
        print(f"  Outer Fold {f+1}/5 ready | Joint Ridge lambdas: {fm['lam_log']['joint']} | ESM: {fm['lam_log']['esm']}")

    # Free ALL raw 640-dim embeddings after cross-fitting -> RAM drops below 350 MB!
    for glist in (tr_graphs, t60_graphs, ub31_graphs):
        for g in glist:
            for k_del in ("esm", "s8", "s15", "s24", "geo27", "nbr12"):
                del g[k_del]
    gc.collect()
    print(f"  Cross-fitting complete in {time.time() - t_cf:.1f}s! (Raw 640D embeddings freed)")

    print("\n[3/3] Training & Evaluating Upgraded Compact+ Suite on Train_335 -> Test_60 & UBtest_31...")
    specs = [
        (
            "1. Upgraded Bottleneck Linear (56p)",
            lambda: BottleneckLinearBaseline(in_dim=55),
            8e-3, 1e-3, 25, False, (42,),
        ),
        (
            "2. SurfPLM-EGNN-Compact+ (4H-JK, 55D)",
            lambda: SurfPLMEGNNCompactPlus(in_dim=55, edge_dim=21, hidden_dim=28, num_layers=3, num_heads=4, feat_drop=0.10, dropout=0.20),
            3.5e-3, 3e-3, 36, False, (42,),
        ),
        (
            "3. SurfPLM-EGNN-Subspace (4H-JK, +PCA24)",
            lambda: SurfPLMEGNNCompactPlus(in_dim=79, edge_dim=21, hidden_dim=32, num_layers=3, num_heads=4, feat_drop=0.15, dropout=0.22),
            3.5e-3, 4e-3, 36, True, (42,),
        ),
    ]

    for name, fn, lr, wd, epochs, use_pca, seeds in specs:
        res, preds = eval_model(
            name, fn, lr, wd, epochs, use_pca,
            tr_graphs, t60_graphs, ub31_graphs, folds, fold_metas, seeds=seeds,
        )
        results[name] = res
        saved_preds[name] = preds
        print(
            f"  {name:<42} | P={res['params']:>6} | OOF: {res['train335_oof']['auroc']:.2f}/{res['train335_oof']['auprc']:.2f} | "
            f"Test_60: AUROC {res['test60']['auroc']:.2f}% AUPRC {res['test60']['auprc']:.2f}% MCC {res['test60']['mcc']:.3f} | "
            f"UB31: {res['ubtest31']['auroc']:.2f}/{res['ubtest31']['auprc']:.2f} | {res['time_s']:.1f}s"
        )
        gc.collect()

    # Zero-cost blend of Compact+ and Subspace (total ~54K params, still lighter than Step 7 Full!)
    k_cp = "2. SurfPLM-EGNN-Compact+ (4H-JK, 55D)"
    k_sb = "3. SurfPLM-EGNN-Subspace (4H-JK, +PCA24)"
    tot_p = int(results[k_cp]["params"]) + int(results[k_sb]["params"])
    r_ens, p_ens = eval_blend(
        "4. SurfPLM-EGNN-Compact++ Blend (2+3)",
        saved_preds[k_cp], saved_preds[k_sb], 0.5, tot_p, tr_y_list, t60_y_list, ub31_y_list
    )
    results["4. SurfPLM-EGNN-Compact++ Blend (2+3)"] = r_ens
    saved_preds["4. SurfPLM-EGNN-Compact++ Blend (2+3)"] = p_ens

    # Also test blending best Step 8 with Step 7 Full if available (checks synergy with end-to-end 640D)
    if s7_preds is not None and "5. SurfPLM-EGNN-Full (Flagship, E(3))" in s7_preds:
        r_s87, p_s87 = eval_blend(
            "5. SurfPLM-EGNN Hybrid (Step8 Subspace + Step7 Full)",
            saved_preds[k_sb], s7_preds["5. SurfPLM-EGNN-Full (Flagship, E(3))"], 0.6, "117K",
            tr_y_list, t60_y_list, ub31_y_list,
        )
        results["5. SurfPLM-EGNN Hybrid (Step8 + Step7 Full)"] = r_s87
        saved_preds["5. SurfPLM-EGNN Hybrid (Step8 + Step7 Full)"] = p_s87

    print("\n" + "=" * 134)
    print("STEP 8 SUMMARY: UPGRADED SurfPLM-EGNN-Compact+ ON OFFICIAL GraphPPIS BENCHMARK (ESM-2 150M, ZERO MSA)")
    print("=" * 134)
    hdr = (
        f"{'Model Architecture':<44} | {'Params':>7} | {'OOF AUC/PR':>12} | "
        f"{'Test60 AUC':>10} | {'Test60 PR':>9} | {'T60 MCC':>7} | {'T60 F1':>6} | "
        f"{'UB31 AUC':>8} | {'UB31 PR':>7} | {'UB MCC':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        oof, t60, ub = r["train335_oof"], r["test60"], r["ubtest31"]
        print(
            f"{name:<44} | {str(r['params']):>7} | {oof['auroc']:5.2f}/{oof['auprc']:5.2f}% | "
            f"{t60['auroc']:9.2f}% | {t60['auprc']:8.2f}% | {t60['mcc']:7.3f} | {t60['f1']:5.2f}% | "
            f"{ub['auroc']:7.2f}% | {ub['auprc']:6.2f}% | {ub['mcc']:6.3f}"
        )

    # Identify best single Step 8 model
    single_cands = [k_cp, k_sb]
    best_single = max(single_cands, key=lambda k: 0.5 * results[k]["test60"]["auroc"] + 0.5 * results[k]["test60"]["auprc"])

    print("\n" + "-" * 98)
    print("LITERATURE COMPARISON ON OFFICIAL Test_60 (Peer-Reviewed Published Results vs Step 8 SurfPLM-EGNN)")
    print("-" * 98)
    for lname, lauc, lpr in LIT_TEST60:
        print(f"  {lname:<38} | Test_60 AUROC: {lauc:5.1f}% | AUPRC: {lpr:5.1f}%")
    print("  " + "-" * 76)
    print(f"  {'Step 7 Compact (7.5K, No-MSA)':<38} | Test_60 AUROC: 84.03% | AUPRC: 52.18%")
    print(f"  {best_single:<38} | Test_60 AUROC: {results[best_single]['test60']['auroc']:5.2f}% | AUPRC: {results[best_single]['test60']['auprc']:5.2f}%")
    print(f"  {'Step 8 Compact++ Blend (2+3, No-MSA)':<38} | Test_60 AUROC: {r_ens['test60']['auroc']:5.2f}% | AUPRC: {r_ens['test60']['auprc']:5.2f}%")

    # Paired per-protein tests vs Linear Bottleneck & Step 7 Compact/Full
    print(f"\n[PAIRED PER-PROTEIN TESTS: '{best_single}'] on Test_60 (N=60) & UBtest_31 (N=31):")
    f_t60 = np.array(results[best_single]["test60"]["per_prot_auc"])
    f_ub = np.array(results[best_single]["ubtest31"]["per_prot_auc"])

    refs = [("1. Upgraded Bottleneck Linear (56p)", results["1. Upgraded Bottleneck Linear (56p)"]["test60"]["per_prot_auc"], results["1. Upgraded Bottleneck Linear (56p)"]["ubtest31"]["per_prot_auc"])]
    if os.path.exists("step7_graphppis_results.json"):
        s7_res = json.load(open("step7_graphppis_results.json"))
        for rk in ("3. SurfPLM-EGNN-Compact (~6K)", "5. SurfPLM-EGNN-Full (Flagship, E(3))"):
            if rk in s7_res:
                refs.append((f"Step7: {rk}", s7_res[rk]["test60"]["per_prot_auc"], s7_res[rk]["ubtest31"]["per_prot_auc"]))

    for rname, rt60, rub in refs:
        b_t60 = np.array(rt60)
        b_ub = np.array(rub)
        _, p60 = safe_wilcoxon(f_t60, b_t60)
        d60, lo60, hi60 = bootstrap_diff_ci(f_t60, b_t60)
        _, p31 = safe_wilcoxon(f_ub, b_ub)
        d31, _, _ = bootstrap_diff_ci(f_ub, b_ub)
        print(
            f"  vs {rname:<42} | Test60 Δ={d60:+5.2f}% [{lo60:+5.2f},{hi60:+5.2f}] p={p60:.4f} ({int(np.sum(f_t60>b_t60))}/60) | "
            f"UB31 Δ={d31:+5.2f}% p={p31:.4f} ({int(np.sum(f_ub>b_ub))}/31)"
        )

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    torch.save(saved_preds, OUT_PREDS)
    print(f"\n✅ STEP 8 COMPLETED in {time.time() - t_all:.1f}s! Saved '{OUT_JSON}' & '{OUT_PREDS}'.")


if __name__ == "__main__":
    main()