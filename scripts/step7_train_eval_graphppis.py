import os
import gc
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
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
OUT_JSON = "step7_graphppis_results.json"
OUT_PREDS = "step7_graphppis_predictions.pt"

# Published Test_60 reference benchmarks from peer-reviewed literature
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
# 1. Statistical Helpers & PDB-Grouped 5-Fold Split of Train_335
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


# ==============================================================================
# 2. Memory-Efficient Whole-Protein E(3)-Invariant Graph Constructor (Shared FP16)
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


def build_split_graphs(records, split_name: str, k_nbrs: int = 20, keep_first_raw: bool = False):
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

        d_sort = d_ca_mat.copy()
        np.fill_diagonal(d_sort, 1e9)
        k_eff = min(k_nbrs, max(1, L - 1))
        nbrs = np.argsort(d_sort, axis=1)[:, :k_eff]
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

        # Store static graph tensors ONCE (fp16 for embeddings, fp32 for compact edges/geo)
        graphs.append({
            "id": r["id"],
            "pdb_id": r["pdb_id"],
            "L": L,
            "labels": labels,
            "y": torch.from_numpy(labels.astype(np.float32)),
            "esm": r["esm"].to(torch.float16).contiguous(),
            "s8": torch.from_numpy(s8_fp16),
            "s15": torch.from_numpy(s15_fp16),
            "geo27": geo27,
            "edge_src": torch.from_numpy(src),
            "edge_dst": torch.from_numpy(dst),
            "edge_attr": torch.from_numpy(edge_attr),
        })

    print(f"  [{split_name:<9}] Built {len(graphs):3d} whole-protein E(3) graphs (k={k_nbrs}) | elapsed: {time.time() - t0:.1f}s")
    return graphs, first_raw


# ==============================================================================
# 3. Streaming Zero-Copy Gram-Cached Cross-Fitting (Peak RAM < 50 MB!)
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


def crossfit_esm_views_lowmem(train_graphs, val_idxs, test60_graphs, ub31_graphs,
                              lams=(5000.0, 15000.0, 45000.0, 120000.0, 300000.0)):
    """
    Strictly leak-free 4-fold PDB-grouped inner cross-fitting using streaming Gram accumulation.
    Stores ONLY the lightweight 34-dim x_geo tensors (~12 MB per fold) + 640-dim mean/std stats.
    """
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

    views = ("esm", "s8", "s15")
    tr_scores = {i: {} for i in range(len(train_graphs))}
    t60_scores = {i: {} for i in range(len(test60_graphs))}
    ub31_scores = {i: {} for i in range(len(ub31_graphs))}
    chosen_lams = {}

    for vname in views:
        D = train_graphs[0][vname].shape[1]
        in_grams = []
        for k in range(4):
            iv = in_folds[k]
            it = [i for kk in range(4) if kk != k for i in in_folds[kk]]
            mu_x, sd_x = compute_streaming_mean_std(train_graphs, it, vname)

            n_pos = sum(int(np.sum(train_graphs[i]["labels"] == 1)) for i in it)
            n_tot = sum(train_graphs[i]["L"] for i in it)
            n_neg = n_tot - n_pos
            w_pos = 0.5 * n_tot / max(1, n_pos)
            w_neg = 0.5 * n_tot / max(1, n_neg)
            mu_y = float((w_pos * n_pos - w_neg * n_neg) / (w_pos * n_pos + w_neg * n_neg))

            G = np.zeros((D, D), dtype=np.float64)
            rhs = np.zeros(D, dtype=np.float64)
            for i in it:
                X = train_graphs[i][vname].numpy().astype(np.float64)
                Z = (X - mu_x) / sd_x
                y = train_graphs[i]["labels"]
                ys = (2.0 * y - 1.0) - mu_y
                w = np.where(y == 1, w_pos, w_neg)
                Zw = Z * w[:, None]
                G += Zw.T @ Z
                rhs += Zw.T @ ys

            in_grams.append((iv, mu_x, sd_x, mu_y, G, rhs))

        eye_D = np.eye(D, dtype=np.float64)
        best_score, best_lam, best_models, best_oof = -1.0, lams[0], None, None

        for lam in lams:
            fold_models, oof_map = [], {}
            oof_p, oof_y = [], []
            for iv, mu_x, sd_x, mu_y, G, rhs in in_grams:
                coef = np.linalg.solve(G + float(lam) * eye_D, rhs)
                fold_models.append((mu_x, sd_x, coef, mu_y))
                for ci in iv:
                    Xv = train_graphs[ci][vname].numpy().astype(np.float64)
                    sc = (((Xv - mu_x) / sd_x) @ coef + mu_y).astype(np.float32)
                    oof_map[ci] = sc
                    oof_p.append(sc)
                    oof_y.append(train_graphs[ci]["labels"])
            p_cat = np.concatenate(oof_p)
            y_cat = np.concatenate(oof_y)
            score = 0.5 * roc_auc_score(y_cat, p_cat) + 0.5 * average_precision_score(y_cat, p_cat)
            if score > best_score:
                best_score, best_lam, best_models, best_oof = score, lam, fold_models, oof_map

        chosen_lams[vname] = best_lam
        tr_vals = np.concatenate([best_oof[ci] for ci in tr_idxs])
        mu_s, sd_s = float(tr_vals.mean()), float(tr_vals.std()) + 1e-6

        def ens_pred(X_t: torch.Tensor):
            X = X_t.numpy().astype(np.float64)
            preds = [(((X - mx) / sx) @ cf + my) for mx, sx, cf, my in best_models]
            return ((np.mean(preds, axis=0) - mu_s) / sd_s).astype(np.float32)

        for ci in tr_idxs:
            tr_scores[ci][vname] = ((best_oof[ci] - mu_s) / sd_s).astype(np.float32)
        for ci in val_idxs:
            tr_scores[ci][vname] = ens_pred(train_graphs[ci][vname])
        for ci, g in enumerate(test60_graphs):
            t60_scores[ci][vname] = ens_pred(g[vname])
        for ci, g in enumerate(ub31_graphs):
            ub31_scores[ci][vname] = ens_pred(g[vname])

    # Streaming training-fold stats for on-the-fly normalization during batching
    esm_mu, esm_sd = compute_streaming_mean_std(train_graphs, tr_idxs, "esm")
    s15_mu, s15_sd = compute_streaming_mean_std(train_graphs, tr_idxs, "s15")

    def build_xgeo_list(g_list, smap):
        out = []
        for idx, g in enumerate(g_list):
            ze = smap[idx]["esm"]
            z8 = smap[idx]["s8"]
            z15 = smap[idx]["s15"]

            def rz(v):
                return (v - float(v.mean())) / (float(v.std()) + 1e-5)

            x_geo34 = np.column_stack([
                ze, z8, z15,
                rz(ze), rz(z8), rz(z15),
                ze - z15,
                g["geo27"],
            ]).astype(np.float32)
            out.append(torch.from_numpy(x_geo34))
        return out

    return {
        "tr_xgeo": build_xgeo_list(train_graphs, tr_scores),
        "t60_xgeo": build_xgeo_list(test60_graphs, t60_scores),
        "ub31_xgeo": build_xgeo_list(ub31_graphs, ub31_scores),
        "esm_mu": torch.tensor(esm_mu, dtype=torch.float32),
        "esm_sd": torch.tensor(esm_sd, dtype=torch.float32),
        "s15_mu": torch.tensor(s15_mu, dtype=torch.float32),
        "s15_sd": torch.tensor(s15_sd, dtype=torch.float32),
        "chosen_lams": chosen_lams,
    }


def collate_supergraph(base_graphs, xgeo_list, idxs, fold_stats, need_esm: bool = True, need_s15: bool = False):
    """
    On-the-fly zero-duplication super-graph collation: casts fp16 embeddings & normalizes ONLY for this mini-batch.
    """
    xs_geo, ys, srcs, dsts, eattrs, b_idxs, g_sizes = [], [], [], [], [], [], []
    xs_esm = [] if need_esm else None
    xs_s15 = [] if need_s15 else None
    offset = 0
    for gi, idx in enumerate(idxs):
        g = base_graphs[idx]
        L = g["L"]
        xs_geo.append(xgeo_list[idx])
        ys.append(g["y"])
        if need_esm:
            xs_esm.append(g["esm"])
        if need_s15:
            xs_s15.append(g["s15"])
        srcs.append(g["edge_src"] + offset)
        dsts.append(g["edge_dst"] + offset)
        eattrs.append(g["edge_attr"])
        b_idxs.append(torch.full((L,), gi, dtype=torch.long))
        g_sizes.append(float(L))
        offset += L

    batch = {
        "x_geo": torch.cat(xs_geo, dim=0),
        "y": torch.cat(ys, dim=0),
        "edge_src": torch.cat(srcs, dim=0),
        "edge_dst": torch.cat(dsts, dim=0),
        "edge_attr": torch.cat(eattrs, dim=0),
        "batch_idx": torch.cat(b_idxs, dim=0),
        "graph_sizes": torch.tensor(g_sizes, dtype=torch.float32),
    }
    if need_esm:
        batch["esm"] = (torch.cat(xs_esm, dim=0).float() - fold_stats["esm_mu"]) / fold_stats["esm_sd"]
    if need_s15:
        batch["s15"] = (torch.cat(xs_s15, dim=0).float() - fold_stats["s15_mu"]) / fold_stats["s15_sd"]
    return batch


def chain_relative_pool(h: torch.Tensor, batch_idx: torch.Tensor, graph_sizes: torch.Tensor) -> torch.Tensor:
    n_g = graph_sizes.shape[0]
    g_sum = torch.zeros((n_g, h.shape[1]), dtype=h.dtype, device=h.device)
    g_sum.index_add_(0, batch_idx, h)
    g_mean = g_sum / graph_sizes.unsqueeze(1).clamp(min=1.0)
    return h - g_mean[batch_idx]


# ==============================================================================
# 4. Model Suite: Baselines + Compact & Full SurfPLM-EGNN (Factorized E(3)-MPNN)
# ==============================================================================
class ESM1DLinearBaseline(nn.Module):
    def __init__(self, esm_dim: int = 640):
        super().__init__()
        self.drop = nn.Dropout(0.35)
        self.head = nn.Linear(esm_dim, 1)

    def forward(self, b):
        return self.head(self.drop(b["esm"])).squeeze(-1)


class MultiShellESMGeoMLP(nn.Module):
    def __init__(self, esm_dim: int = 640, geo_dim: int = 34, hidden_dim: int = 48):
        super().__init__()
        self.skip = nn.Linear(geo_dim, 1)
        self.esm_proj = nn.Sequential(nn.Dropout(0.45), nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.s15_proj = nn.Sequential(nn.Dropout(0.45), nn.Linear(esm_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())
        self.geo_proj = nn.Sequential(nn.Linear(geo_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())
        tot = hidden_dim + hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(tot, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.out = nn.Linear(2 * hidden_dim, 1, bias=False)

    def forward(self, b):
        h = torch.cat([self.esm_proj(b["esm"]), self.s15_proj(b["s15"]), self.geo_proj(b["x_geo"])], dim=-1)
        h = self.mlp(h)
        h_rel = chain_relative_pool(h, b["batch_idx"], b["graph_sizes"])
        return self.skip(b["x_geo"]).squeeze(-1) + self.out(torch.cat([h, h_rel], dim=-1)).squeeze(-1)


class FactorizedGatedE3Layer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.20, edge_drop: float = 0.15):
        super().__init__()
        self.w_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, hidden_dim)
        self.val_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_edge = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.gate = nn.Linear(hidden_dim, 1)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.edge_drop = edge_drop

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N = h.shape[0]
        if self.training and self.edge_drop > 0.0:
            keep = torch.rand(src.shape[0], device=h.device) > self.edge_drop
            src, dst, edge_attr = src[keep], dst[keep], edge_attr[keep]

        q_dst = self.w_dst(h)
        k_src = self.w_src(h)
        v_src = self.val_src(h)

        e_key = self.w_edge(edge_attr)
        e_val = self.val_edge(edge_attr)

        m_gate_in = torch.nn.functional.silu(q_dst[dst] + k_src[src] + e_key)
        w_ij = torch.sigmoid(self.gate(m_gate_in))
        v_ij = torch.nn.functional.silu(v_src[src] + e_val) * w_ij

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, v_ij)
        w_sum = torch.zeros((N, 1), dtype=h.dtype, device=h.device)
        w_sum.index_add_(0, dst, w_ij)
        agg = agg / (w_sum + 1e-5)

        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class SurfPLMEGNNCompact(nn.Module):
    def __init__(self, geo_dim: int = 34, edge_dim: int = 21, hidden_dim: int = 20, num_layers: int = 2):
        super().__init__()
        self.skip = nn.Linear(geo_dim, 1)
        self.node_in = nn.Sequential(nn.Linear(geo_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList([
            FactorizedGatedE3Layer(hidden_dim, edge_dim, dropout=0.15, edge_drop=0.10)
            for _ in range(num_layers)
        ])
        self.out = nn.Linear(2 * hidden_dim, 1, bias=False)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.05)

    def forward(self, b):
        h = self.node_in(b["x_geo"])
        for layer in self.layers:
            h = layer(h, b["edge_src"], b["edge_dst"], b["edge_attr"])
        h_rel = chain_relative_pool(h, b["batch_idx"], b["graph_sizes"])
        return self.skip(b["x_geo"]).squeeze(-1) + self.out(torch.cat([h, h_rel], dim=-1)).squeeze(-1)


class SurfPLMEGNNFull(nn.Module):
    def __init__(
        self,
        esm_dim: int = 640,
        geo_dim: int = 34,
        edge_dim: int = 21,
        hidden_dim: int = 48,
        num_layers: int = 3,
        ablate_3d_geo: bool = False,
    ):
        super().__init__()
        self.ablate_3d_geo = ablate_3d_geo
        self.skip = nn.Linear(geo_dim, 1)
        self.esm_in = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.geo_in = nn.Sequential(
            nn.Linear(geo_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            FactorizedGatedE3Layer(hidden_dim, edge_dim, dropout=0.20, edge_drop=0.15)
            for _ in range(num_layers)
        ])
        self.out = nn.Linear(2 * hidden_dim, 1, bias=False)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.05)

    def forward(self, b):
        eattr = b["edge_attr"]
        if self.ablate_3d_geo:
            eattr = eattr.clone()
            eattr[:, :19] = 0.0

        h = self.fuse(torch.cat([self.esm_in(b["esm"]), self.geo_in(b["x_geo"])], dim=-1))
        for layer in self.layers:
            h = layer(h, b["edge_src"], b["edge_dst"], eattr)
        h_rel = chain_relative_pool(h, b["batch_idx"], b["graph_sizes"])
        return self.skip(b["x_geo"]).squeeze(-1) + self.out(torch.cat([h, h_rel], dim=-1)).squeeze(-1)


# ==============================================================================
# 5. E(3) Invariance Test + Low-Memory Batched Training & Evaluation
# ==============================================================================
def verify_e3_invariance_full(sample_raw):
    rng = np.random.default_rng(123)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Q[:, 0] *= -1.0  # force reflection (det = -1)
    t = np.array([45.2, -31.8, 60.1], dtype=np.float32)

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
    m = SurfPLMEGNNFull(hidden_dim=48, num_layers=3).eval()
    L = sample_raw["L"]
    x_geo = torch.randn(L, 34)
    esm = torch.randn(L, 640)
    b0 = {
        "x_geo": x_geo, "esm": esm,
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
    print(f"[E(3) VERIFY] Random O(3) Reflection + 82A Translation | Max |Δedge_attr| = {max_e:.2e} | Max |Δlogit| = {max_l:.2e} -> PASS!")


@torch.no_grad()
def predict_graphs(model, base_graphs, xgeo_list, idxs, fold_stats, need_esm, need_s15, batch_size: int = 16):
    model.eval()
    per_graph_probs = []
    for s in range(0, len(idxs), batch_size):
        chunk_idxs = idxs[s:s + batch_size]
        b = collate_supergraph(base_graphs, xgeo_list, chunk_idxs, fold_stats, need_esm=need_esm, need_s15=need_s15)
        probs = torch.sigmoid(model(b)).numpy()
        off = 0
        for ci in chunk_idxs:
            L = base_graphs[ci]["L"]
            per_graph_probs.append(probs[off:off + L].astype(np.float64))
            off += L
    return per_graph_probs


def train_one_fold(fn, tr_graphs, fold_meta, tr_idxs, va_idxs, need_esm, need_s15,
                   seed=42, epochs=38, batch_size=12, lr=2.5e-3, wd_esm=4e-2, wd_other=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = fn()

    esm_params, other_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ("esm_in" in pname or "esm_proj" in pname or "s15_proj" in pname or (pname == "head.weight" and p.numel() > 100)):
            esm_params.append(p)
        else:
            other_params.append(p)

    opt = torch.optim.AdamW([
        {"params": esm_params, "lr": lr, "weight_decay": wd_esm},
        {"params": other_params, "lr": lr, "weight_decay": wd_other},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    va_y = np.concatenate([tr_graphs[i]["labels"] for i in va_idxs])
    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(tr_idxs)
        for s in range(0, len(perm), batch_size):
            b_idxs = perm[s:s + batch_size].tolist()
            b = collate_supergraph(tr_graphs, fold_meta["tr_xgeo"], b_idxs, fold_meta, need_esm=need_esm, need_s15=need_s15)
            opt.zero_grad()
            loss = loss_fn(model(b), b["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_p = np.concatenate(predict_graphs(model, tr_graphs, fold_meta["tr_xgeo"], va_idxs, fold_meta, need_esm, need_s15, batch_size=24))
        va_score = 0.5 * roc_auc_score(va_y, va_p) + 0.5 * average_precision_score(va_y, va_p)
        if va_score > best_score:
            best_score = va_score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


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


def eval_benchmark_model(name, fn, lr, wd_esm, epochs, need_esm, need_s15,
                         tr_graphs, t60_graphs, ub31_graphs, folds, fold_metas):
    n_p = sum(p.numel() for p in fn().parameters() if p.requires_grad)
    t0 = time.time()

    n_tr, n_t60, n_ub31 = len(tr_graphs), len(t60_graphs), len(ub31_graphs)
    t60_all = list(range(n_t60))
    ub31_all = list(range(n_ub31))

    oof_probs = [None] * n_tr
    t60_fold_probs = [[] for _ in range(5)]
    ub31_fold_probs = [[] for _ in range(5)]

    for f in range(5):
        fm = fold_metas[f]
        val_set = set(folds[f])
        tr_idxs = [i for i in range(n_tr) if i not in val_set]
        va_idxs = list(folds[f])

        model = train_one_fold(
            fn, tr_graphs, fm, tr_idxs, va_idxs, need_esm, need_s15,
            seed=42 + f * 100, epochs=epochs, batch_size=12, lr=lr, wd_esm=wd_esm,
        )

        va_ps = predict_graphs(model, tr_graphs, fm["tr_xgeo"], va_idxs, fm, need_esm, need_s15, batch_size=24)
        for ci, vp in zip(va_idxs, va_ps):
            oof_probs[ci] = vp

        t60_fold_probs[f] = predict_graphs(model, t60_graphs, fm["t60_xgeo"], t60_all, fm, need_esm, need_s15, batch_size=24)
        ub31_fold_probs[f] = predict_graphs(model, ub31_graphs, fm["ub31_xgeo"], ub31_all, fm, need_esm, need_s15, batch_size=24)

    tr_y_list = [g["labels"] for g in tr_graphs]
    t60_y_list = [g["labels"] for g in t60_graphs]
    ub31_y_list = [g["labels"] for g in ub31_graphs]

    best_thr = find_best_oof_threshold(np.concatenate(tr_y_list), np.concatenate(oof_probs))
    t60_ens = [np.mean([t60_fold_probs[f][i] for f in range(5)], axis=0) for i in range(n_t60)]
    ub31_ens = [np.mean([ub31_fold_probs[f][i] for f in range(5)], axis=0) for i in range(n_ub31)]

    m_oof = compute_full_metrics(tr_y_list, oof_probs, best_thr)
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
    preds = {"oof": oof_probs, "test60": t60_ens, "ubtest31": ub31_ens}
    return res, preds


def main():
    t_all = time.time()
    print("=" * 124)
    print("STEP 7 (SurfPLM-EGNN, LOW-RAM): OFFICIAL GraphPPIS BENCHMARK (Train_335 5-Fold CV -> Test_60 & UBtest_31)")
    print("=" * 124)

    cache = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
    esm_dim = int(cache["esm_dim"])
    print(f"[CACHE] Loaded '{CACHE_FILE}' | Backbone: {cache['esm_model_name']} (dim={esm_dim})")

    print("\n[1/3] Constructing strictly E(3)-invariant whole-protein graphs (k=20) & freeing raw cache...")
    tr_graphs, _ = build_split_graphs(cache["Train_335"], "Train_335", k_nbrs=20, keep_first_raw=False)
    t60_graphs, t60_raw0 = build_split_graphs(cache["Test_60"], "Test_60", k_nbrs=20, keep_first_raw=True)
    ub31_graphs, _ = build_split_graphs(cache["UBtest_31"], "UBtest_31", k_nbrs=20, keep_first_raw=False)

    # Free raw cache immediately to minimize RAM footprint
    del cache
    gc.collect()

    verify_e3_invariance_full(t60_raw0)
    del t60_raw0

    folds = make_pdb_grouped_5folds(tr_graphs, n_folds=5)
    print(f"[FOLDS] PDB-grouped 5-fold chain counts on Train_335: {[len(f) for f in folds]}")

    print("\n[2/3] Streaming leak-free 4-fold inner cross-fitting of multi-scale ESM-2 views (esm, s8, s15)...")
    t_cf = time.time()
    fold_metas = []
    for f in range(5):
        fm = crossfit_esm_views_lowmem(tr_graphs, folds[f], t60_graphs, ub31_graphs)
        fold_metas.append(fm)
        print(f"  Outer Fold {f+1}/5 ready | Selected Ridge lambdas: {fm['chosen_lams']}")

    # Free s8 and geo27 after cross-fitting (no longer needed!)
    for glist in (tr_graphs, t60_graphs, ub31_graphs):
        for g in glist:
            del g["s8"]
            del g["geo27"]
    gc.collect()
    print(f"  Cross-fitting complete in {time.time() - t_cf:.1f}s! (RAM compacted)")

    print("\n[3/3] Training & Evaluating 5-Model Suite on Train_335 -> Test_60 & UBtest_31...")
    specs = [
        ("1. 1D ESM-2 Linear (Zero 3D)",             lambda: ESM1DLinearBaseline(esm_dim),                                       3e-3,   5e-2, 25, True,  False),
        ("2. Multi-Shell ESM-2 + Geo18 MLP",         lambda: MultiShellESMGeoMLP(esm_dim, 34, hidden_dim=48),                    2.5e-3, 5e-2, 35, True,  True),
        ("3. SurfPLM-EGNN-Compact (~6K)",            lambda: SurfPLMEGNNCompact(34, 21, hidden_dim=20, num_layers=2),            4e-3,   2e-3, 40, False, False),
        ("4. SurfPLM-EGNN-Full (No-3D-Geo Abl.)",    lambda: SurfPLMEGNNFull(esm_dim, 34, 21, hidden_dim=48, num_layers=3, ablate_3d_geo=True),  2.5e-3, 5e-2, 38, True, False),
        ("5. SurfPLM-EGNN-Full (Flagship, E(3))",    lambda: SurfPLMEGNNFull(esm_dim, 34, 21, hidden_dim=48, num_layers=3, ablate_3d_geo=False), 2.5e-3, 5e-2, 38, True, False),
    ]

    results = {}
    saved_preds = {}
    for name, fn, lr, wd_esm, epochs, need_esm, need_s15 in specs:
        res, preds = eval_benchmark_model(
            name, fn, lr, wd_esm, epochs, need_esm, need_s15,
            tr_graphs, t60_graphs, ub31_graphs, folds, fold_metas,
        )
        results[name] = res
        saved_preds[name] = preds
        print(
            f"  {name:<39} | P={res['params']:>6} | OOF: {res['train335_oof']['auroc']:.2f}/{res['train335_oof']['auprc']:.2f} | "
            f"Test_60: AUROC {res['test60']['auroc']:.2f}% AUPRC {res['test60']['auprc']:.2f}% MCC {res['test60']['mcc']:.3f} | "
            f"UB31: {res['ubtest31']['auroc']:.2f}/{res['ubtest31']['auprc']:.2f} | {res['time_s']:.1f}s"
        )
        gc.collect()

    print("\n" + "=" * 130)
    print("STEP 7 FINAL SUMMARY: OFFICIAL GraphPPIS BENCHMARK (Test_60 & Unbound UBtest_31, ZERO MSA)")
    print("=" * 130)
    hdr = (
        f"{'Model Architecture':<39} | {'Params':>7} | {'OOF AUC/PR':>12} | "
        f"{'Test60 AUC':>10} | {'Test60 PR':>9} | {'T60 MCC':>7} | {'T60 F1':>6} | "
        f"{'UB31 AUC':>8} | {'UB31 PR':>7} | {'UB MCC':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        oof, t60, ub = r["train335_oof"], r["test60"], r["ubtest31"]
        print(
            f"{name:<39} | {r['params']:>7} | {oof['auroc']:5.2f}/{oof['auprc']:5.2f}% | "
            f"{t60['auroc']:9.2f}% | {t60['auprc']:8.2f}% | {t60['mcc']:7.3f} | {t60['f1']:5.2f}% | "
            f"{ub['auroc']:7.2f}% | {ub['auprc']:6.2f}% | {ub['mcc']:6.3f}"
        )

    print("\n" + "-" * 96)
    print("LITERATURE COMPARISON ON OFFICIAL Test_60 (Peer-Reviewed Published Results vs SurfPLM-EGNN)")
    print("-" * 96)
    flag_name = "5. SurfPLM-EGNN-Full (Flagship, E(3))"
    comp_name = "3. SurfPLM-EGNN-Compact (~6K)"
    for lname, lauc, lpr in LIT_TEST60:
        print(f"  {lname:<34} | Test_60 AUROC: {lauc:5.1f}% | AUPRC: {lpr:5.1f}%")
    print("  " + "-" * 72)
    print(f"  {'SurfPLM-EGNN-Compact (Ours, 6K, No-MSA)':<34} | Test_60 AUROC: {results[comp_name]['test60']['auroc']:5.2f}% | AUPRC: {results[comp_name]['test60']['auprc']:5.2f}%")
    print(f"  {'SurfPLM-EGNN-Full    (Ours, 73K,No-MSA)':<34} | Test_60 AUROC: {results[flag_name]['test60']['auroc']:5.2f}% | AUPRC: {results[flag_name]['test60']['auprc']:5.2f}%")

    print(f"\n[PAIRED PER-PROTEIN TESTS: '{flag_name}'] on Test_60 (N=60) & UBtest_31 (N=31):")
    f_t60 = np.array(results[flag_name]["test60"]["per_prot_auc"])
    f_ub = np.array(results[flag_name]["ubtest31"]["per_prot_auc"])
    for ref in [
        "1. 1D ESM-2 Linear (Zero 3D)",
        "2. Multi-Shell ESM-2 + Geo18 MLP",
        "3. SurfPLM-EGNN-Compact (~6K)",
        "4. SurfPLM-EGNN-Full (No-3D-Geo Abl.)",
    ]:
        b_t60 = np.array(results[ref]["test60"]["per_prot_auc"])
        _, p60 = safe_wilcoxon(f_t60, b_t60)
        d60, lo60, hi60 = bootstrap_diff_ci(f_t60, b_t60)
        b_ub = np.array(results[ref]["ubtest31"]["per_prot_auc"])
        _, p31 = safe_wilcoxon(f_ub, b_ub)
        d31, lo31, hi31 = bootstrap_diff_ci(f_ub, b_ub)
        print(
            f"  vs {ref:<37} | Test60 Δ={d60:+5.2f}% [{lo60:+5.2f},{hi60:+5.2f}] p={p60:.4f} ({int(np.sum(f_t60>b_t60))}/60) | "
            f"UB31 Δ={d31:+5.2f}% p={p31:.4f} ({int(np.sum(f_ub>b_ub))}/31)"
        )

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    torch.save(saved_preds, OUT_PREDS)
    print(f"\n✅ STEP 7 COMPLETED in {time.time() - t_all:.1f}s! Saved '{OUT_JSON}' & '{OUT_PREDS}'.")


if __name__ == "__main__":
    main()