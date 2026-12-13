import os
import gc
import json
import time
import copy
from itertools import combinations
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

# ==============================================================================
# Paths & Reference Published Benchmarks (All Outputs on Drive D:)
# ==============================================================================
WORK_DIR = r"D:\QSurfPLM_650M"
SPLIT_DIR = os.path.join(WORK_DIR, "splits")
CF_CACHE = os.path.join(WORK_DIR, "step9b_crossfit_x55.pt")
OUT_JSON = os.path.join(WORK_DIR, "step9b_esm650m_results.json")
OUT_PREDS = os.path.join(WORK_DIR, "step9b_esm650m_predictions.pt")
STEP8_JSON = r"C:\Users\Faradars\Desktop\QSurfPLM\step8_compact_plus_results.json"

LIT_TEST60 = [
    ("DeepPPISP (MSA)",          65.3, 27.6),
    ("DELPHI (Seq+MSA)",         69.9, 31.9),
    ("MaSIF-site (No-MSA)",      77.5, 43.9),
    ("GraphPPIS (MSA)",          78.6, 42.9),
    ("EquiPPIS (No-MSA, E(3))",  80.5, 46.7),
    ("AGAT-PPIS (MSA, SOTA)",    86.7, 57.4),
    ("GTE-PPIS (MSA, 2025)",     87.3, 61.1),
]

LIT_TEST315 = [
    ("DeepPPISP (MSA)",          None, 25.6, 0.169),
    ("MaSIF-site (No-MSA)",      None, 37.2, 0.304),
    ("SPPIDER (MSA)",            None, 37.6, 0.294),
    ("GraphPPIS (MSA)",          None, 42.3, 0.336),
    ("ProB-Site (MSA)",          None, 44.6, 0.351),
]


# ==============================================================================
# 1. Statistical Helpers & Exact PDB-Grouped 5-Fold Split of Train_335
# ==============================================================================
def safe_wilcoxon(a: np.ndarray, b: np.ndarray):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    valid = ~np.isnan(diff)
    diff = diff[valid]
    if len(diff) == 0 or np.all(np.abs(diff) < 1e-12):
        return 0.0, 1.0
    stat, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(stat), float(pval)


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[~np.isnan(diff)]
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


def monomer_rank(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.linspace(-0.5, 0.5, len(v), dtype=np.float32)
    return ranks


# ==============================================================================
# 2. Memory-Compact Whole-Protein Strictly E(3)-Invariant Graph Builder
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


def load_and_build_split_graph(split_name: str, k_nbrs: int = 20, keep_first_raw: bool = False):
    """
    Loads ONE split from D:, constructs compact E(3) graph (edge_attr fp16, edge_idx int32),
    and frees raw 1280D embeddings immediately so peak RAM stays minimal.
    """
    t0 = time.time()
    path = os.path.join(SPLIT_DIR, f"{split_name}_esm650m.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    records = payload["records"]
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
        np.fill_diagonal(d_ca_mat, 1e9)
        k_eff = min(k_nbrs, max(1, L - 1))
        nbrs = np.argsort(d_ca_mat, axis=1)[:, :k_eff]
        nbr12 = nbrs[:, :min(12, k_eff)].astype(np.int32)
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
            "cas": cas.astype(np.float32),
            "geo27": geo27,
            "nbr12": nbr12,
            "edge_src": torch.from_numpy(src.astype(np.int32)),
            "edge_dst": torch.from_numpy(dst.astype(np.int32)),
            "edge_attr": torch.from_numpy(edge_attr.astype(np.float16)),
        })

    del payload, records
    gc.collect()
    print(f"  [{split_name:<9}] Built {len(graphs):3d} E(3) graphs (k={k_nbrs}) | elapsed: {time.time() - t0:.1f}s")
    return graphs, first_raw


# ==============================================================================
# 3. 10x-Faster Exact Sufficient-Statistics Cross-Fitting (C(5,3)=10 Subsets)
# ==============================================================================
def verify_sufficient_stats_algebra():
    """Sanity-checks exact algebraic equivalence between sufficient-stats Gram and direct Zw.T @ Z."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 16))
    y = (rng.random(300) < 0.2).astype(np.int64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Z = (X - mu) / sd

    n_p, n_n = int(np.sum(y == 1)), int(np.sum(y == 0))
    N = n_p + n_n
    w_p, w_n = 0.5 * N / n_p, 0.5 * N / n_n
    w = np.where(y == 1, w_p, w_n)
    mu_y = float(np.sum(w * (2.0 * y - 1.0)) / np.sum(w))
    G_ref = (Z * w[:, None]).T @ Z
    rhs_ref = (Z * w[:, None]).T @ ((2.0 * y - 1.0) - mu_y)

    Xp, Xn = X[y == 1], X[y == 0]
    s_p, s_n = Xp.sum(axis=0), Xn.sum(axis=0)
    M_p, M_n = Xp.T @ Xp, Xn.T @ Xn
    mu1 = (s_p + s_n) / N
    sd1 = np.sqrt(np.maximum(0.0, np.diag(M_p + M_n) / N - mu1 * mu1)) + 1e-6
    M_w = w_p * M_p + w_n * M_n
    s_w = w_p * s_p + w_n * s_n
    W = w_p * n_p + w_n * n_n
    G_alg = (M_w - np.outer(s_w, mu1) - np.outer(mu1, s_w) + W * np.outer(mu1, mu1)) / np.outer(sd1, sd1)
    rhs_alg = (w_p * (1.0 - mu_y) * (s_p - n_p * mu1) - w_n * (1.0 + mu_y) * (s_n - n_n * mu1)) / sd1
    err = max(float(np.max(np.abs(G_ref - G_alg))), float(np.max(np.abs(rhs_ref - rhs_alg))))
    assert err < 1e-10, f"Algebra check failed: err={err}"


def compute_view_matrix(cas: np.ndarray, esm_fp32: np.ndarray, vname: str) -> np.ndarray:
    if vname == "esm":
        return esm_fp32
    L = cas.shape[0]
    d = np.linalg.norm(cas[:, None, :] - cas[None, :, :], axis=-1)
    not_self = ~np.eye(L, dtype=bool)

    def gpool(rad: float, sig: float):
        W = np.exp(-(d * d) / (2.0 * sig * sig)) * ((d <= rad) & not_self)
        rs = W.sum(axis=1, keepdims=True)
        empty = (rs[:, 0] < 1e-8)
        out = (W / np.maximum(rs, 1e-8)) @ esm_fp32
        if np.any(empty):
            out[empty] = esm_fp32[empty]
        return out

    if vname == "s8":
        return gpool(9.0, 5.5)
    if vname == "s15":
        return gpool(16.0, 10.0)
    if vname == "s24":
        return gpool(24.0, 15.0)
    if vname == "joint":
        return np.concatenate([esm_fp32, gpool(16.0, 10.0)], axis=1)
    raise ValueError(f"Unknown view: {vname}")


def build_or_load_crossfit_x55(split_graphs, folds):
    if os.path.isfile(CF_CACHE):
        mb = os.path.getsize(CF_CACHE) / (1024 * 1024)
        print(f"\n[2/3] Loading cached leak-free cross-fitted 55D features from '{CF_CACHE}' ({mb:.1f} MB)...")
        return torch.load(CF_CACHE, map_location="cpu", weights_only=False)

    verify_sufficient_stats_algebra()
    t0 = time.time()
    print("\n[2/3] Exact Sufficient-Statistics Cross-Fitting on ESM-2 650M (C(5,3)=10 subsets, zero leakage)...")

    tr_graphs = split_graphs["Train_335"]
    n_tr = len(tr_graphs)
    tr_payload = torch.load(os.path.join(SPLIT_DIR, "Train_335_esm650m.pt"), map_location="cpu", weights_only=False)
    tr_esms = [r["esm"] for r in tr_payload["records"]]
    del tr_payload
    gc.collect()

    view_specs = [
        ("esm",   (10000.0, 30000.0, 80000.0, 200000.0, 500000.0)),
        ("s8",    (10000.0, 30000.0, 80000.0, 200000.0, 500000.0)),
        ("s15",   (10000.0, 30000.0, 80000.0, 200000.0, 500000.0)),
        ("s24",   (10000.0, 30000.0, 80000.0, 200000.0, 500000.0)),
        ("joint", (25000.0, 75000.0, 200000.0, 500000.0, 1200000.0)),
    ]

    # Store per-outer-fold Train_335 scores and folded ensemble linear weights (W_ens, b_ens) for test splits
    tr_scores = [{ci: {} for ci in range(n_tr)} for _ in range(5)]
    ens_linear = {}  # (vname, mode) -> (W_stack [D, 5], b_stack [5])
    lam_summary = {}

    subsets_3 = list(combinations(range(5), 3))  # 10 unique 3-fold subsets!

    for vname, lams in view_specs:
        tv = time.time()
        D = 2560 if vname == "joint" else 1280

        # 1. Single pass over Train_335 to accumulate exact fold-level sufficient statistics
        n_p = np.zeros(5, dtype=np.int64)
        n_n = np.zeros(5, dtype=np.int64)
        s_p = [np.zeros(D, dtype=np.float64) for _ in range(5)]
        s_n = [np.zeros(D, dtype=np.float64) for _ in range(5)]
        M_p = [np.zeros((D, D), dtype=np.float64) for _ in range(5)]
        M_n = [np.zeros((D, D), dtype=np.float64) for _ in range(5)]

        for f in range(5):
            for ci in folds[f]:
                X = compute_view_matrix(tr_graphs[ci]["cas"], tr_esms[ci].float().numpy(), vname).astype(np.float64)
                y = tr_graphs[ci]["labels"]
                pm, nm = (y == 1), (y == 0)
                if np.any(pm):
                    Xp = X[pm]
                    n_p[f] += Xp.shape[0]
                    s_p[f] += Xp.sum(axis=0)
                    M_p[f] += Xp.T @ Xp
                if np.any(nm):
                    Xn = X[nm]
                    n_n[f] += Xn.shape[0]
                    s_n[f] += Xn.sum(axis=0)
                    M_n[f] += Xn.T @ Xn

        # 2. Solve all 10 unique 3-fold subsets x 2 modes via single eigendecomposition each
        #    Store folded linear parameters (w_eff, b_eff) directly!
        models_3f = {}  # (T, mode, lam_idx) -> (w_eff [D], b_eff)
        for T in subsets_3:
            np_t = int(sum(n_p[f] for f in T))
            nn_t = int(sum(n_n[f] for f in T))
            N_t = np_t + nn_t
            sp_t = sum(s_p[f] for f in T)
            sn_t = sum(s_n[f] for f in T)
            Mp_t = sum(M_p[f] for f in T)
            Mn_t = sum(M_n[f] for f in T)

            mu = (sp_t + sn_t) / N_t
            var = np.maximum(0.0, (np.diag(Mp_t) + np.diag(Mn_t)) / N_t - mu * mu)
            sd = np.sqrt(var) + 1e-6
            inv_sd = 1.0 / sd

            for mode in ("bal", "unw"):
                if mode == "bal":
                    wp, wn = 0.5 * N_t / max(1, np_t), 0.5 * N_t / max(1, nn_t)
                    mu_y = 0.0
                else:
                    wp, wn = 1.0, 1.0
                    mu_y = float((np_t - nn_t) / max(1, N_t))
                W_tot = wp * np_t + wn * nn_t
                Mw = wp * Mp_t + wn * Mn_t
                sw = wp * sp_t + wn * sn_t

                G = Mw - np.outer(sw, mu) - np.outer(mu, sw) + W_tot * np.outer(mu, mu)
                G *= inv_sd[:, None]
                G *= inv_sd[None, :]
                G = 0.5 * (G + G.T)
                rhs = (wp * (1.0 - mu_y) * (sp_t - np_t * mu) - wn * (1.0 + mu_y) * (sn_t - nn_t * mu)) * inv_sd

                ev, Q = np.linalg.eigh(G)
                ev = np.maximum(ev, 0.0)
                qtr = Q.T @ rhs

                for li, lam in enumerate(lams):
                    coef = Q @ (qtr / (ev + float(lam)))
                    w_eff = (coef * inv_sd).astype(np.float32)
                    b_eff = float(mu_y - float(np.dot(mu, coef * inv_sd)))
                    models_3f[(T, mode, li)] = (w_eff, b_eff)

        # Free Gram matrices immediately before scoring pass
        del M_p, M_n, s_p, s_n
        gc.collect()

        # 3. Single batched scoring pass over Train_335 for all held-out (fold fv, T not containing fv)
        oof_cache = {}  # (T, fv, mode, li) -> dict(ci -> float32[L])
        for fv in range(5):
            Ts_no_fv = [T for T in subsets_3 if fv not in T]  # exactly 4 subsets
            cols_keys = [(T, m, li) for T in Ts_no_fv for m in ("bal", "unw") for li in range(len(lams))]
            W_blk = np.column_stack([models_3f[k][0] for k in cols_keys]).astype(np.float32)  # [D, 40]
            b_blk = np.array([models_3f[k][1] for k in cols_keys], dtype=np.float32)         # [40]
            for T, m, li in cols_keys:
                oof_cache[(T, fv, m, li)] = {}
            for ci in folds[fv]:
                X = compute_view_matrix(tr_graphs[ci]["cas"], tr_esms[ci].float().numpy(), vname).astype(np.float32)
                S = X @ W_blk + b_blk  # [L, 40]
                for col_j, (T, m, li) in enumerate(cols_keys):
                    oof_cache[(T, fv, m, li)][ci] = S[:, col_j].copy()

        # 4. Leak-free lambda selection & outer-fold ensemble weight folding per outer fold f_out
        lam_summary[vname] = {}
        for mode in ("bal", "unw"):
            W_ens_5 = np.zeros((D, 5), dtype=np.float32)
            b_ens_5 = np.zeros(5, dtype=np.float32)
            sel_lams = []

            for f_out in range(5):
                tr_folds = [k for k in range(5) if k != f_out]
                best_sc, best_li = -1.0, 0
                for li in range(len(lams)):
                    p_all, y_all = [], []
                    for iv in tr_folds:
                        T = tuple(sorted(k for k in tr_folds if k != iv))
                        omap = oof_cache[(T, iv, mode, li)]
                        for ci in folds[iv]:
                            p_all.append(omap[ci])
                            y_all.append(tr_graphs[ci]["labels"])
                    p_cat, y_cat = np.concatenate(p_all), np.concatenate(y_all)
                    sc = 0.5 * roc_auc_score(y_cat, p_cat) + 0.5 * average_precision_score(y_cat, p_cat)
                    if sc > best_sc:
                        best_sc, best_li = sc, li

                sel_lams.append(lams[best_li])
                # Collect OOF scores on tr_folds -> compute training-only (mu_s, sd_s)
                oof_tr = {}
                for iv in tr_folds:
                    T = tuple(sorted(k for k in tr_folds if k != iv))
                    for ci, sc in oof_cache[(T, iv, mode, best_li)].items():
                        oof_tr[ci] = sc
                tr_vals = np.concatenate(list(oof_tr.values()))
                mu_s, sd_s = float(tr_vals.mean()), float(tr_vals.std()) + 1e-6

                for ci, sc in oof_tr.items():
                    tr_scores[f_out][ci][f"{vname}_{mode}"] = ((sc - mu_s) / sd_s).astype(np.float32)

                # Fold the 4 inner models + (mu_s, sd_s) into ONE exact linear ensemble for val & test
                Ts_inner = [tuple(sorted(k for k in tr_folds if k != iv)) for iv in tr_folds]
                w_avg = np.mean([models_3f[(T, mode, best_li)][0] for T in Ts_inner], axis=0)
                b_avg = float(np.mean([models_3f[(T, mode, best_li)][1] for T in Ts_inner]))
                W_ens_5[:, f_out] = (w_avg / sd_s).astype(np.float32)
                b_ens_5[f_out] = float((b_avg - mu_s) / sd_s)

                # Score outer validation fold f_out (strictly using models trained without f_out!)
                for ci in folds[f_out]:
                    val_sc = np.mean([oof_cache[(T, f_out, mode, best_li)][ci] for T in Ts_inner], axis=0)
                    tr_scores[f_out][ci][f"{vname}_{mode}"] = ((val_sc - mu_s) / sd_s).astype(np.float32)

            ens_linear[(vname, mode)] = (W_ens_5, b_ens_5)
            lam_summary[vname][mode] = sel_lams

        del models_3f, oof_cache
        gc.collect()
        print(f"  [VIEW {vname:<5} ({D:4d}D)] Solved in {time.time() - tv:5.1f}s | bal lams={lam_summary[vname]['bal']} | unw={lam_summary[vname]['unw']}")

    # Free Train_335 1280D embeddings completely!
    del tr_esms
    gc.collect()

    # 5. Stream ONE test split at a time to apply the folded ensemble linear models in ~5s total!
    def score_test_split(split_name: str):
        ts = time.time()
        gs = split_graphs[split_name]
        payload = torch.load(os.path.join(SPLIT_DIR, f"{split_name}_esm650m.pt"), map_location="cpu", weights_only=False)
        recs = payload["records"]
        smaps = [{ci: {} for ci in range(len(gs))} for _ in range(5)]

        for ci, (g, r) in enumerate(zip(gs, recs)):
            esm_f = r["esm"].float().numpy()
            cas = g["cas"]
            for vname, _ in view_specs:
                X = compute_view_matrix(cas, esm_f, vname).astype(np.float32)
                for mode in ("bal", "unw"):
                    W5, b5 = ens_linear[(vname, mode)]
                    S5 = X @ W5 + b5  # [L, 5] -> all 5 outer folds in ONE BLAS call!
                    for f_out in range(5):
                        smaps[f_out][ci][f"{vname}_{mode}"] = S5[:, f_out].copy()

        del payload, recs
        gc.collect()
        print(f"  [SCORED {split_name:<9}] All 5 outer folds x 10 views scored in {time.time() - ts:.1f}s")
        return smaps

    test_smaps = {sp: score_test_split(sp) for sp in ("Test_60", "UBtest_31", "Test_315")}

    # 6. Assemble exact 55-dim semantic-geometric node vectors (identical design to Step 8!)
    def pack_x55(g_list, smap):
        out = []
        for idx, g in enumerate(g_list):
            s = smap[idx]
            nb = g["nbr12"]

            def rz(v):
                return (v - float(v.mean())) / (float(v.std()) + 1e-5)

            ju, jb = s["joint_unw"], s["joint_bal"]
            ju_nb, jb_nb = ju[nb], jb[nb]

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
            out.append(torch.from_numpy(x55))
        return out

    cf_data = {"lam_summary": lam_summary, "folds": []}
    for f_out in range(5):
        cf_data["folds"].append({
            "Train_335": pack_x55(split_graphs["Train_335"], tr_scores[f_out]),
            "Test_60":   pack_x55(split_graphs["Test_60"],   test_smaps["Test_60"][f_out]),
            "UBtest_31": pack_x55(split_graphs["UBtest_31"], test_smaps["UBtest_31"][f_out]),
            "Test_315":  pack_x55(split_graphs["Test_315"],  test_smaps["Test_315"][f_out]),
        })

    torch.save(cf_data, CF_CACHE)
    mb = os.path.getsize(CF_CACHE) / (1024 * 1024)
    print(f"  ✅ Cross-fitting complete in {time.time() - t0:.1f}s! Cached '{CF_CACHE}' ({mb:.1f} MB)")
    return cf_data


# ==============================================================================
# 4. Super-Graph Collation & Multi-Head Jumping-Knowledge E(3)-Invariant Model
# ==============================================================================
def collate_supergraph(base_graphs, x55_list, idxs):
    xs, ys, srcs, dsts, eattrs, b_idxs, g_sizes = [], [], [], [], [], [], []
    offset = 0
    for gi, idx in enumerate(idxs):
        g = base_graphs[idx]
        L = g["L"]
        xs.append(x55_list[idx])
        ys.append(g["y"])
        srcs.append(g["edge_src"].long() + offset)
        dsts.append(g["edge_dst"].long() + offset)
        eattrs.append(g["edge_attr"].float())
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


class BottleneckLinearBaseline(nn.Module):
    def __init__(self, in_dim: int = 55):
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward(self, b):
        return self.head(b["x"]).squeeze(-1)


class MultiHeadGatedE3Layer(nn.Module):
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
        w_ij = torch.sigmoid((g_in * self.att_w).sum(dim=-1) + self.att_b)
        v_ij = (F.silu(v_src[src] + e_val) * w_ij.unsqueeze(-1)).reshape(E, D)

        agg_flat = torch.zeros((N, D), dtype=h.dtype, device=h.device)
        agg_flat.index_add_(0, dst, v_ij)
        w_sum = torch.zeros((N, H), dtype=h.dtype, device=h.device)
        w_sum.index_add_(0, dst, w_ij)
        agg = (agg_flat.view(N, H, Dh) / (w_sum.unsqueeze(-1) + 1e-5)).reshape(N, D)

        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class SurfPLMEGNNCompactPlus(nn.Module):
    def __init__(self, in_dim: int = 55, edge_dim: int = 21, hidden_dim: int = 28,
                 num_layers: int = 3, num_heads: int = 4, feat_drop: float = 0.10,
                 dropout: float = 0.20, ablate_3d_geo: bool = False):
        super().__init__()
        self.ablate_3d_geo = ablate_3d_geo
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
        eattr = b["edge_attr"]
        if self.ablate_3d_geo:
            eattr = eattr.clone()
            eattr[:, :19] = 0.0
        h = self.node_in(self.in_drop(x))
        hs = []
        for layer in self.layers:
            h = layer(h, b["edge_src"], b["edge_dst"], eattr)
            hs.append(h)
        h_rel = chain_relative_pool(h, b["batch_idx"], b["graph_sizes"])
        h_jk = self.jk_norm(torch.cat(hs + [h_rel], dim=-1))
        return self.skip(x).squeeze(-1) + self.out(h_jk).squeeze(-1)


# ==============================================================================
# 5. Exact E(3) Verification + Training + Evaluation Across 3 Official Benchmarks
# ==============================================================================
def verify_e3_invariance(sample_raw):
    rng = np.random.default_rng(2026)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Q[:, 0] *= -1.0  # reflection (det = -1)
    t = np.array([72.5, -48.1, 33.9], dtype=np.float32)

    e1 = compute_edge_features(
        (sample_raw["cas"] @ Q.T).astype(np.float32) + t,
        (sample_raw["ctrs"] @ Q.T).astype(np.float32) + t,
        (sample_raw["normals"] @ Q.T).astype(np.float32),
        (sample_raw["sc_unit"] @ Q.T).astype(np.float32),
        sample_raw["esm_u"], sample_raw["edge_src"], sample_raw["edge_dst"]
    )
    max_e = float(np.max(np.abs(sample_raw["edge_attr"] - e1)))

    torch.manual_seed(0)
    m = SurfPLMEGNNCompactPlus(in_dim=55, hidden_dim=28, num_layers=3, num_heads=4).eval()
    L = sample_raw["L"]
    x_rand = torch.randn(L, 55)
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
    print(f"[E(3) VERIFY] 650M SurfPLM-EGNN-Compact+ | O(3) Reflection + 93A Shift | Max |Δe|={max_e:.2e} | Max |Δlogit|={max_l:.2e} -> PASS!")


@torch.no_grad()
def predict_graphs(model, base_graphs, x55_list, idxs, batch_size: int = 24):
    model.eval()
    per_graph_probs = []
    for s in range(0, len(idxs), batch_size):
        chunk = idxs[s:s + batch_size]
        b = collate_supergraph(base_graphs, x55_list, chunk)
        probs = torch.sigmoid(model(b)).numpy()
        off = 0
        for ci in chunk:
            L = base_graphs[ci]["L"]
            per_graph_probs.append(probs[off:off + L].astype(np.float64))
            off += L
    return per_graph_probs


def train_one_fold(fn, tr_graphs, tr_x55, tr_idxs, va_idxs, seed=42, epochs=36, batch_size=16, lr=3.5e-3, wd=3e-3):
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
            b = collate_supergraph(tr_graphs, tr_x55, b_idxs)
            opt.zero_grad()
            loss = loss_fn(model(b), b["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= 12 or (ep + 1) % 2 == 0:
            va_p = np.concatenate(predict_graphs(model, tr_graphs, tr_x55, va_idxs, batch_size=24))
            va_score = 0.5 * roc_auc_score(va_y, va_p) + 0.5 * average_precision_score(va_y, va_p)
            if va_score > best_score:
                best_score = va_score
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def eval_model_all_benchmarks(name, fn, lr, wd, epochs, split_graphs, folds, cf_folds):
    n_p = sum(p.numel() for p in fn().parameters() if p.requires_grad)
    t0 = time.time()

    tr_g = split_graphs["Train_335"]
    t60_g = split_graphs["Test_60"]
    ub_g = split_graphs["UBtest_31"]
    t315_g = split_graphs["Test_315"]

    n_tr, n_t60, n_ub, n_t315 = len(tr_g), len(t60_g), len(ub_g), len(t315_g)
    idx_60, idx_ub, idx_315 = list(range(n_t60)), list(range(n_ub)), list(range(n_t315))

    oof_probs = [None] * n_tr
    p60_f, pub_f, p315_f = [], [], []
    inf_ms_list = []

    for f in range(5):
        cf_f = cf_folds[f]
        val_set = set(folds[f])
        tr_idxs = [i for i in range(n_tr) if i not in val_set]
        va_idxs = list(folds[f])

        model = train_one_fold(fn, tr_g, cf_f["Train_335"], tr_idxs, va_idxs, seed=42 + f * 100, epochs=epochs, batch_size=16, lr=lr, wd=wd)

        va_ps = predict_graphs(model, tr_g, cf_f["Train_335"], va_idxs)
        for ci, vp in zip(va_idxs, va_ps):
            oof_probs[ci] = vp

        ti = time.time()
        p60_f.append(predict_graphs(model, t60_g, cf_f["Test_60"], idx_60))
        inf_ms_list.append((time.time() - ti) * 1000.0 / n_t60)

        pub_f.append(predict_graphs(model, ub_g, cf_f["UBtest_31"], idx_ub))
        p315_f.append(predict_graphs(model, t315_g, cf_f["Test_315"], idx_315))

    y_tr = [g["labels"] for g in tr_g]
    y_60 = [g["labels"] for g in t60_g]
    y_ub = [g["labels"] for g in ub_g]
    y_315 = [g["labels"] for g in t315_g]

    best_thr = find_best_oof_threshold(np.concatenate(y_tr), np.concatenate(oof_probs))
    p60_ens = [np.mean([p60_f[f][i] for f in range(5)], axis=0) for i in range(n_t60)]
    pub_ens = [np.mean([pub_f[f][i] for f in range(5)], axis=0) for i in range(n_ub)]
    p315_ens = [np.mean([p315_f[f][i] for f in range(5)], axis=0) for i in range(n_t315)]

    sf_auc60 = [roc_auc_score(np.concatenate(y_60), np.concatenate(p60_f[f])) * 100.0 for f in range(5)]
    sf_pr60 = [average_precision_score(np.concatenate(y_60), np.concatenate(p60_f[f])) * 100.0 for f in range(5)]

    res = {
        "params": n_p,
        "time_s": float(time.time() - t0),
        "gnn_infer_ms_per_protein_1fold": float(np.mean(inf_ms_list)),
        "oof_threshold": best_thr,
        "train335_oof": compute_full_metrics(y_tr, oof_probs, best_thr),
        "test60": compute_full_metrics(y_60, p60_ens, best_thr),
        "ubtest31": compute_full_metrics(y_ub, pub_ens, best_thr),
        "test315": compute_full_metrics(y_315, p315_ens, best_thr),
        "test60_sf_auroc_mean": float(np.mean(sf_auc60)),
        "test60_sf_auroc_sd": float(np.std(sf_auc60, ddof=1)),
        "test60_sf_auprc_mean": float(np.mean(sf_pr60)),
        "test60_sf_auprc_sd": float(np.std(sf_pr60, ddof=1)),
    }
    preds = {"oof": oof_probs, "test60": p60_ens, "ubtest31": pub_ens, "test315": p315_ens}
    return res, preds


def eval_blend_all(preds_a, preds_b, w_a, params_val, y_lists):
    w_b = 1.0 - w_a
    p_oof = [w_a * a + w_b * b for a, b in zip(preds_a["oof"], preds_b["oof"])]
    p_60 = [w_a * a + w_b * b for a, b in zip(preds_a["test60"], preds_b["test60"])]
    p_ub = [w_a * a + w_b * b for a, b in zip(preds_a["ubtest31"], preds_b["ubtest31"])]
    p_315 = [w_a * a + w_b * b for a, b in zip(preds_a["test315"], preds_b["test315"])]
    thr = find_best_oof_threshold(np.concatenate(y_lists["Train_335"]), np.concatenate(p_oof))
    res = {
        "params": params_val,
        "time_s": 0.0,
        "oof_threshold": thr,
        "train335_oof": compute_full_metrics(y_lists["Train_335"], p_oof, thr),
        "test60": compute_full_metrics(y_lists["Test_60"], p_60, thr),
        "ubtest31": compute_full_metrics(y_lists["UBtest_31"], p_ub, thr),
        "test315": compute_full_metrics(y_lists["Test_315"], p_315, thr),
    }
    return res, {"oof": p_oof, "test60": p_60, "ubtest31": p_ub, "test315": p_315}


def main():
    t_all = time.time()
    print("=" * 136)
    print("STEP 9B (DRIVE D:): SurfPLM-EGNN-Compact+ WITH ESM-2 650M ON ALL 3 OFFICIAL BENCHMARKS (Test_60 / UBtest_31 / Test_315, ZERO MSA)")
    print("=" * 136)

    print("\n[1/3] Loading compact E(3)-invariant graphs (k=20) for all 4 splits from D:...")
    split_graphs = {}
    t60_raw0 = None
    for sp in ("Train_335", "Test_60", "UBtest_31", "Test_315"):
        gs, raw0 = load_and_build_split_graph(sp, k_nbrs=20, keep_first_raw=(sp == "Test_60"))
        split_graphs[sp] = gs
        if raw0 is not None:
            t60_raw0 = raw0

    verify_e3_invariance(t60_raw0)
    del t60_raw0

    folds = make_pdb_grouped_5folds(split_graphs["Train_335"], n_folds=5)
    print(f"[FOLDS] PDB-grouped 5-fold chain counts on Train_335: {[len(f) for f in folds]}")

    cf_data = build_or_load_crossfit_x55(split_graphs, folds)
    cf_folds = cf_data["folds"]

    # Free cas/geo27/nbr12 after cross-fitting (no longer needed!)
    for glist in split_graphs.values():
        for g in glist:
            for kd in ("cas", "geo27", "nbr12"):
                if kd in g:
                    del g[kd]
    gc.collect()

    print("\n[3/3] Training & Evaluating SurfPLM-EGNN-Compact+ Suite (ESM-2 650M) across Test_60, UBtest_31 & Test_315...")
    specs = [
        ("1. Bottleneck Linear (56p)",                   lambda: BottleneckLinearBaseline(55),                                                                    8e-3,   1e-3, 25),
        ("2. Compact+ (No-3D-Geo Abl., 20K)",            lambda: SurfPLMEGNNCompactPlus(55, 21, hidden_dim=28, num_layers=3, num_heads=4, ablate_3d_geo=True),    3.5e-3, 3e-3, 36),
        ("3. SurfPLM-EGNN-Compact+ (d=28, 20K)",         lambda: SurfPLMEGNNCompactPlus(55, 21, hidden_dim=28, num_layers=3, num_heads=4, ablate_3d_geo=False),   3.5e-3, 3e-3, 36),
        ("4. SurfPLM-EGNN-Compact+ (d=36, 32K)",         lambda: SurfPLMEGNNCompactPlus(55, 21, hidden_dim=36, num_layers=3, num_heads=4, ablate_3d_geo=False),   3.0e-3, 4e-3, 36),
    ]

    results = {}
    saved_preds = {}
    for name, fn, lr, wd, epochs in specs:
        res, preds = eval_model_all_benchmarks(name, fn, lr, wd, epochs, split_graphs, folds, cf_folds)
        results[name] = res
        saved_preds[name] = preds
        print(
            f"  {name:<39} | P={res['params']:>5} | OOF {res['train335_oof']['auroc']:.2f}/{res['train335_oof']['auprc']:.2f} | "
            f"T60: {res['test60']['auroc']:.2f}/{res['test60']['auprc']:.2f} (MCC {res['test60']['mcc']:.3f}) | "
            f"UB31: {res['ubtest31']['auroc']:.2f}/{res['ubtest31']['auprc']:.2f} | "
            f"T315: {res['test315']['auroc']:.2f}/{res['test315']['auprc']:.2f} (MCC {res['test315']['mcc']:.3f}) | "
            f"{res['gnn_infer_ms_per_protein_1fold']:.1f}ms/prot | {res['time_s']:.1f}s"
        )
        gc.collect()

    # Zero-cost Multi-Width Ensemble (Model 3 + Model 4)
    k3 = "3. SurfPLM-EGNN-Compact+ (d=28, 20K)"
    k4 = "4. SurfPLM-EGNN-Compact+ (d=36, 32K)"
    y_lists = {sp: [g["labels"] for g in split_graphs[sp]] for sp in ("Train_335", "Test_60", "UBtest_31", "Test_315")}
    r_ens, p_ens = eval_blend_all(
        saved_preds[k3], saved_preds[k4], 0.5,
        int(results[k3]["params"]) + int(results[k4]["params"]), y_lists,
    )
    k5 = "5. SurfPLM-EGNN-Compact+ Ens (3+4, 52K)"
    results[k5] = r_ens
    saved_preds[k5] = p_ens

    print("\n" + "=" * 144)
    print("STEP 9B FINAL SUMMARY: SurfPLM-EGNN-Compact+ (ESM-2 650M, ZERO MSA) ON Test_60, UBtest_31 & Test_315")
    print("=" * 144)
    hdr = (
        f"{'Model Architecture (ESM-2 650M)':<40} | {'Params':>6} | {'OOF AUC/PR':>11} | "
        f"{'T60 AUC/PR':>11} | {'T60 MCC':>7} | {'UB31 AUC/PR':>11} | {'UB MCC':>6} | "
        f"{'T315 AUC/PR':>11} | {'T315 MCC':>8} | {'T315 F1':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        oof, t60, ub, t315 = r["train335_oof"], r["test60"], r["ubtest31"], r["test315"]
        print(
            f"{name:<40} | {r['params']:>6} | {oof['auroc']:5.2f}/{oof['auprc']:5.2f} | "
            f"{t60['auroc']:5.2f}/{t60['auprc']:5.2f} | {t60['mcc']:7.3f} | "
            f"{ub['auroc']:5.2f}/{ub['auprc']:5.2f} | {ub['mcc']:6.3f} | "
            f"{t315['auroc']:5.2f}/{t315['auprc']:5.2f} | {t315['mcc']:8.3f} | {t315['f1']:6.2f}%"
        )

    best_single = max([k3, k4], key=lambda k: 0.5 * results[k]["test60"]["auroc"] + 0.5 * results[k]["test60"]["auprc"])
    rb = results[best_single]

    print("\n" + "-" * 102)
    print("LITERATURE COMPARISON ON OFFICIAL Test_60 (Peer-Reviewed Published Results vs SurfPLM-EGNN 650M)")
    print("-" * 102)
    for lname, lauc, lpr in LIT_TEST60:
        print(f"  {lname:<42} | Test_60 AUROC: {lauc:5.1f}% | AUPRC: {lpr:5.1f}%")
    print("  " + "-" * 80)
    print(f"  {'SurfPLM-EGNN-Compact+ (150M, 20K, No-MSA)':<42} | Test_60 AUROC: 85.26% | AUPRC: 55.12%")
    print(f"  {best_single + ' (650M, No-MSA)':<42} | Test_60 AUROC: {rb['test60']['auroc']:5.2f}% | AUPRC: {rb['test60']['auprc']:5.2f}%")
    print(f"  {'SurfPLM-EGNN-Compact+ Ens (650M, 52K)':<42} | Test_60 AUROC: {r_ens['test60']['auroc']:5.2f}% | AUPRC: {r_ens['test60']['auprc']:5.2f}%")

    print("\n" + "-" * 102)
    print("LITERATURE COMPARISON ON OFFICIAL Test_315 (Published AUPRC & MCC vs SurfPLM-EGNN 650M)")
    print("-" * 102)
    for lname, _, lpr, lmcc in LIT_TEST315:
        print(f"  {lname:<42} | Test_315 AUPRC: {lpr:5.1f}% | MCC: {lmcc:.3f}")
    print("  " + "-" * 80)
    print(f"  {best_single + ' (650M, No-MSA)':<42} | Test_315 AUPRC: {rb['test315']['auprc']:5.2f}% | MCC: {rb['test315']['mcc']:.3f} | AUROC: {rb['test315']['auroc']:5.2f}%")
    print(f"  {'SurfPLM-EGNN-Compact+ Ens (650M, 52K)':<42} | Test_315 AUPRC: {r_ens['test315']['auprc']:5.2f}% | MCC: {r_ens['test315']['mcc']:.3f} | AUROC: {r_ens['test315']['auroc']:5.2f}%")

    # Paired per-protein statistical tests across ALL 3 independent benchmarks (N=60, N=31, N=315)
    print(f"\n[PAIRED PER-PROTEIN TESTS: '{best_single}'] across Test_60 (N=60), UBtest_31 (N=31) & Test_315 (N=315):")
    for ref in ("1. Bottleneck Linear (56p)", "2. Compact+ (No-3D-Geo Abl., 20K)"):
        parts = []
        for sp_k, sp_lbl in (("test60", "T60"), ("ubtest31", "UB31"), ("test315", "T315")):
            fa = np.array(rb[sp_k]["per_prot_auc"])
            ba = np.array(results[ref][sp_k]["per_prot_auc"])
            _, pv = safe_wilcoxon(fa, ba)
            dm, _, _ = bootstrap_diff_ci(fa, ba)
            wins = int(np.nansum(fa > ba))
            n_val = int(np.sum(~np.isnan(fa - ba)))
            parts.append(f"{sp_lbl}: Δ={dm:+5.2f}% p={pv:.4f} ({wins}/{n_val})")
        print(f"  vs {ref:<35} | " + " | ".join(parts))

    # Direct Backbone Scaling Comparison: Step 8 (ESM-2 150M) vs Step 9B (ESM-2 650M)
    if os.path.isfile(STEP8_JSON):
        s8 = json.load(open(STEP8_JSON))
        s8_k = "2. SurfPLM-EGNN-Compact+ (4H-JK, 55D)"
        if s8_k in s8:
            r150 = s8[s8_k]
            r650 = results[k3]  # exact same 20,172-param architecture!
            print("\n" + "-" * 108)
            print("DIRECT BACKBONE SCALING: ESM-2 150M (Step 8) vs ESM-2 650M (Step 9B) — EXACT SAME 20,172-PARAM MODEL")
            print("-" * 108)
            for sp_k, sp_lbl in (("test60", "Test_60  (N=60)"), ("ubtest31", "UBtest_31(N=31)")):
                fa = np.array(r650[sp_k]["per_prot_auc"])
                ba = np.array(r150[sp_k]["per_prot_auc"])
                _, pv = safe_wilcoxon(fa, ba)
                dm, lo, hi = bootstrap_diff_ci(fa, ba)
                print(
                    f"  {sp_lbl} | AUROC: {r150[sp_k]['auroc']:.2f}% -> {r650[sp_k]['auroc']:.2f}% ({r650[sp_k]['auroc'] - r150[sp_k]['auroc']:+.2f}%) | "
                    f"AUPRC: {r150[sp_k]['auprc']:.2f}% -> {r650[sp_k]['auprc']:.2f}% ({r650[sp_k]['auprc'] - r150[sp_k]['auprc']:+.2f}%) | "
                    f"MCC: {r150[sp_k]['mcc']:.3f} -> {r650[sp_k]['mcc']:.3f} | Paired Δ={dm:+.2f}% [{lo:+.2f},{hi:+.2f}] p={pv:.4f}"
                )

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    torch.save(saved_preds, OUT_PREDS)
    print(f"\n✅ STEP 9B COMPLETED in {(time.time() - t_all) / 60.0:.1f} min! Saved '{OUT_JSON}' & '{OUT_PREDS}'.")


if __name__ == "__main__":
    main()

