#!/usr/bin/env python3
r"""
Step 14: Fair Head-to-Head PLM-Enhanced Baselines, Non-Linear Bottleneck Controls,
         and 3-Seed Stability Audit on ESM-2 650M (D:\QSurfPLM_650M)
==================================================================================
Addresses every major technical question raised in strict peer review (JCIM):

  STAGE 1 — Non-Graph Non-Linear Baselines on Exact 55D Bottleneck (Zero Graph):
    1A. 55D Bottleneck MLP (Iso-Param ~20K, Zero Graph):
        Proves the +7.5% AUROC / +14.2% AUPRC jump over Bottleneck Linear is driven
        by 3D E(3)-invariant spatial message passing, NOT mere non-linearity.
    1B. 55D Bottleneck GBDT (HistGradientBoosting, Zero Graph):
        Strong tabular tree ensemble baseline on the exact same 55D bottleneck.

  STAGE 2 — Fair Head-to-Head End-to-End PLM-Enhanced GNNs (Raw 1280D ESM-2 650M + 27D Geo):
    Trained on the EXACT same Train_335, EXACT same PDB-grouped 5-fold splits, and
    EXACT same k=20 spatial graphs (with fold-only input standardization, zero leakage):
    2A. End-to-End GCNII (GraphPPIS-style, 6-layer deep GCNII, ESM-2 650M + Geo27)
    2B. End-to-End Edge-GAT (AGAT-PPIS-style, 3-layer 4-head Edge-GAT, ESM-2 650M + Geo27)
    2C. End-to-End SurfPLM-EGNN-Full (Same 3L 4H-JK E(3)-MPNN without Ridge bottleneck,
        ingesting raw 1307D ESM-2 650M + Geo27 directly)

  STAGE 3 — Multi-Seed Stability Audit for Flagship SurfPLM-EGNN-Compact+ (d=28, 20,172p):
    Runs 3 independent base seeds ([42, 1042, 2042], 5 folds each = 15 models) and
    computes exact mean +/- std across Train_335 OOF, Test_60, UBtest_31, and Test_315,
    plus target-independent paired Wilcoxon tests (N=375 unique targets & per-split)
    comparing flagship Compact+ (20K) against every Stage 1 & Stage 2 baseline.

Features:
  - Uses existing cached ESM-2 650M splits & step9b_crossfit_x55.pt (ZERO ESM-2 re-extraction!)
  - Incremental checkpoint saving after EVERY model to step14_fair_baselines_results.json
    and step14_fair_baselines_preds.pt (safe to interrupt & resume automatically!)
  - CLI options:
      python step14_fair_plm_baselines_and_seeds.py              # Full run (Stages 1-3)
      python step14_fair_plm_baselines_and_seeds.py --stage 1    # Only Stage 1 (~2 min)
      python step14_fair_plm_baselines_and_seeds.py --stage 2    # Only Stage 2 (~25 min)
      python step14_fair_plm_baselines_and_seeds.py --stage 3    # Only Stage 3 (~45 min)
      python step14_fair_plm_baselines_and_seeds.py --force      # Re-run completed models
"""

import argparse
import gc
import json
import math
import os
import random
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

BASE_DIR = r"D:\QSurfPLM_650M" if os.path.isdir(r"D:\QSurfPLM_650M") else os.getcwd()
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
X55_PATH = os.path.join(BASE_DIR, "step9b_crossfit_x55.pt")
REF_PREDS_PATH = os.path.join(BASE_DIR, "step9b_esm650m_predictions.pt")
OUT_JSON = os.path.join(BASE_DIR, "step14_fair_baselines_results.json")
OUT_PREDS = os.path.join(BASE_DIR, "step14_fair_baselines_preds.pt")

SPLIT_NAMES = ["Train_335", "Test_60", "UBtest_31", "Test_315"]
Z_GEO_COLS = [1, 2, 6, 8, 10, 11, 12, 16]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_np(x, dtype=np.float32):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(dtype)
    return np.asarray(x, dtype=dtype)


def pick_key(d, candidates, required=True, ctx=""):
    for k in candidates:
        if k in d and d[k] is not None:
            return d[k]
    if required:
        raise KeyError(f"Could not find any of {candidates} in {ctx}. Available keys: {list(d.keys())}")
    return None


def assign_pdb_grouped_5folds(train_recs):
    """Exact greedy PDB-grouped 5-fold assignment by descending residue count -> [71, 68, 63, 69, 64]."""
    pdb_groups = {}
    for idx, r in enumerate(train_recs):
        pdb = r["pdb_id"]
        pdb_groups.setdefault(pdb, []).append(idx)
    sorted_pdbs = sorted(
        pdb_groups.keys(),
        key=lambda p: sum(len(train_recs[i]["labels"]) for i in pdb_groups[p]),
        reverse=True,
    )
    fold_res = [0] * 5
    fold_of = np.zeros(len(train_recs), dtype=np.int64)
    for pdb in sorted_pdbs:
        f = int(np.argmin(fold_res))
        for idx in pdb_groups[pdb]:
            fold_of[idx] = f
            fold_res[f] += len(train_recs[idx]["labels"])
    return fold_of


# ==============================================================================
# 1. Data & Cross-Fitted 55D Feature Loaders (Defensive Schema Resolution)
# ==============================================================================
def load_splits():
    splits = {}
    for sp in SPLIT_NAMES:
        path = os.path.join(SPLITS_DIR, f"{sp}_esm650m.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing split cache: {path}")
        raw = torch.load(path, map_location="cpu", weights_only=False)
        recs = raw if isinstance(raw, list) else raw.get(sp, raw.get("records", raw))
        parsed = []
        for r in recs:
            cid = str(r.get("id", f"{r.get('pdb_id', '')}{r.get('chain_id', '')}"))
            pdb_id = str(r.get("pdb_id", cid[:4])).strip().upper()
            chain_id = str(r.get("chain_id", cid[4:])).strip()
            labels = to_np(pick_key(r, ["labels", "y", "target"], ctx=cid), np.int64).reshape(-1)
            L = len(labels)

            esm = to_np(pick_key(r, ["esm", "esm650m", "esm_emb", "h_esm", "emb", "plm"], ctx=cid), np.float32)
            ca = to_np(pick_key(r, ["cas", "ca", "ca_coords", "coords_ca", "pos"], ctx=cid), np.float32)
            sc_raw = pick_key(r, ["ctrs", "sc", "sc_coords", "coords_sc"], required=False, ctx=cid)
            sc = to_np(sc_raw, np.float32) if sc_raw is not None else ca.copy()
            normals = pick_key(r, ["normals", "surf_normals", "n_vec", "normal"], required=False)
            s_vec = pick_key(r, ["sc_unit", "s_vec", "svec", "sidechain_vec", "sc_vec"], required=False)

            if normals is None:
                # Fallback outward normal from 12A Ca neighborhood
                diff = ca[:, None, :] - ca[None, :, :]
                d = np.linalg.norm(diff, axis=-1)
                n_arr = np.zeros((L, 3), dtype=np.float32)
                for i in range(L):
                    m = (d[i] <= 12.0) & (np.arange(L) != i)
                    nv = (sc[i] - ca[m].mean(axis=0)) if np.sum(m) >= 3 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    n_arr[i] = nv / (np.linalg.norm(nv) + 1e-6)
                normals = n_arr
            else:
                normals = to_np(normals, np.float32)

            if s_vec is None:
                cb = pick_key(r, ["cb", "cb_coords"], required=False)
                dv = (to_np(cb, np.float32) - ca) if cb is not None else (sc - ca)
                s_arr = dv / (np.linalg.norm(dv, axis=-1, keepdims=True) + 1e-6)
                s_arr[np.linalg.norm(dv, axis=-1) < 1e-5] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                s_vec = s_arr
            else:
                s_vec = to_np(s_vec, np.float32)

            geo27 = pick_key(r, ["geo27", "x_geo27", "x_geo"], required=False)
            if geo27 is not None:
                geo27 = to_np(geo27, np.float32)
            else:
                geo18 = to_np(pick_key(r, ["feats18", "geo18", "f18", "geo", "monomer_geo"], ctx=cid), np.float32)
                res_mask = pick_key(r, ["resolved", "res_mask", "resolved_mask", "mask"], required=False)
                res_mask = to_np(res_mask, np.float32).reshape(-1) if res_mask is not None else np.ones(L, dtype=np.float32)
                z_geo = np.stack(
                    [(geo18[:, c] - geo18[:, c].mean()) / (geo18[:, c].std() + 1e-5) for c in Z_GEO_COLS],
                    axis=-1,
                )
                geo27 = np.concatenate([geo18, z_geo, (res_mask - 1.0)[:, None]], axis=-1).astype(np.float32)

            parsed.append({
                "id": cid,
                "pdb_id": pdb_id,
                "chain_id": chain_id,
                "labels": labels,
                "esm": esm,       # (L, 1280) float32
                "geo27": geo27,   # (L, 27) float32
                "ca": ca,
                "sc": sc,
                "normals": normals,
                "s_vec": s_vec,
            })
        splits[sp] = parsed
        del raw
        gc.collect()
        print(f"  [LOAD] {sp:<10}: {len(parsed):3d} chains | {sum(len(r['labels']) for r in parsed):6d} residues | ESM={parsed[0]['esm'].shape[1]}D, Geo={parsed[0]['geo27'].shape[1]}D")
    return splits


def _try_parse_x55_split(val, recs):
    lengths = [len(r["labels"]) for r in recs]
    tot = sum(lengths)
    if isinstance(val, (list, tuple)) and len(val) == len(recs):
        arrs = [to_np(v, np.float32) for v in val]
        if all(a.ndim == 2 and a.shape == (L, 55) for a, L in zip(arrs, lengths)):
            return arrs
    if isinstance(val, (np.ndarray, torch.Tensor)):
        arr = to_np(val, np.float32)
        if arr.ndim == 2 and arr.shape == (tot, 55):
            out, pos = [], 0
            for L in lengths:
                out.append(arr[pos:pos + L])
                pos += L
            return out
    return None


def load_crossfit_x55(splits):
    """Loads step9b_crossfit_x55.pt into x55[fold_idx][split_name] = list of (L, 55) float32 arrays + fold_of."""
    raw = torch.load(X55_PATH, map_location="cpu", weights_only=False)
    print(f"  [LOAD X55] Top-level keys in step9b_crossfit_x55.pt: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")

    fold_of = None
    if isinstance(raw, dict):
        for fk in ("fold_of", "folds", "train_folds", "fold_ids", "cv_folds"):
            if fk in raw:
                cand = raw[fk]
                if isinstance(cand, (list, np.ndarray, torch.Tensor)) and len(cand) == len(splits["Train_335"]):
                    arr = np.asarray(cand, dtype=np.int64).reshape(-1)
                    if set(np.unique(arr)).issubset({0, 1, 2, 3, 4}):
                        fold_of = arr
                        break
    if fold_of is None and isinstance(raw, dict) and isinstance(raw.get("folds"), (list, tuple, dict)):
        f_container = raw["folds"]
        f_items = [(f, f_container[f]) for f in range(5)] if isinstance(f_container, (list, tuple)) and len(f_container) == 5 else [
            (int(str(k).replace("fold_", "")), v) for k, v in f_container.items() if str(k).replace("fold_", "") in {"0", "1", "2", "3", "4"}
        ]
        if len(f_items) == 5 and all(isinstance(v, dict) for _, v in f_items):
            cand_fo = np.full(len(splits["Train_335"]), -1, dtype=np.int64)
            ok = True
            for f_id, f_dict in f_items:
                v_idx = None
                for vk in ("val_idx", "va_idx", "valid_idx", "val_indices", "outer_val_idx"):
                    if vk in f_dict and f_dict[vk] is not None:
                        v_idx = np.asarray(f_dict[vk], dtype=np.int64).reshape(-1)
                        break
                if v_idx is None:
                    ok = False
                    break
                cand_fo[v_idx] = f_id
            if ok and np.all(cand_fo >= 0):
                fold_of = cand_fo
                print("  [LOAD X55] Extracted exact fold_of directly from step9b_crossfit_x55.pt['folds']!")
    if fold_of is None:
        fold_of = assign_pdb_grouped_5folds(splits["Train_335"])
    counts = [int(np.sum(fold_of == f)) for f in range(5)]
    print(f"  [LOAD X55] PDB-grouped 5-fold counts: {counts}")

    # Resolve nested dict into canonical x55[f][sp] = list of (L, 55)
    x55 = {f: {} for f in range(5)}
    sp_aliases = {
        "Train_335": ["Train_335", "train_335", "train", "Train", "X_train", "tr"],
        "Test_60":   ["Test_60", "test_60", "t60", "T60"],
        "UBtest_31": ["UBtest_31", "ubtest_31", "ub31", "UB31"],
        "Test_315":  ["Test_315", "test_315", "t315", "T315"],
    }

    def search_container(obj):
        if not isinstance(obj, dict):
            return
        # Pattern 1: fold-indexed dict {0: {split: ...}, ...} or {"0": ...}
        fold_keys = [k for k in obj.keys() if k in (0, 1, 2, 3, 4, "0", "1", "2", "3", "4", "fold_0", "fold_1", "fold_2", "fold_3", "fold_4")]
        if len(fold_keys) == 5:
            for k in fold_keys:
                f = int(str(k).replace("fold_", ""))
                sub = obj[k]
                if isinstance(sub, dict):
                    for sp, als in sp_aliases.items():
                        if sp in x55[f]:
                            continue
                        for al in als:
                            if al in sub:
                                parsed = _try_parse_x55_split(sub[al], splits[sp])
                                if parsed is not None:
                                    x55[f][sp] = parsed
                                    break
                        if sp not in x55[f]:
                            for sv in sub.values():
                                parsed = _try_parse_x55_split(sv, splits[sp])
                                if parsed is not None:
                                    x55[f][sp] = parsed
                                    break
        # Pattern 2: split-indexed dict {"Train_335": [f0..f4] or {0..4: ...}}
        for sp, als in sp_aliases.items():
            for al in als:
                if al in obj:
                    val = obj[al]
                    if isinstance(val, (list, tuple)) and len(val) == 5:
                        for f in range(5):
                            if sp not in x55[f]:
                                parsed = _try_parse_x55_split(val[f], splits[sp])
                                if parsed is not None:
                                    x55[f][sp] = parsed
                    elif isinstance(val, dict):
                        for f in range(5):
                            if sp not in x55[f]:
                                for fk in (f, str(f), f"fold_{f}"):
                                    if fk in val:
                                        parsed = _try_parse_x55_split(val[fk], splits[sp])
                                        if parsed is not None:
                                            x55[f][sp] = parsed
                                            break
        # Recurse into likely nested subdicts
        for k, v in obj.items():
            if isinstance(v, dict) and k not in (0, 1, 2, 3, 4):
                search_container(v)

    search_container(raw)
    # Pattern 3: Handle flat train_x_by_fold + val_x_by_fold OR fold-specific dicts where train/val are separated
    if isinstance(raw, dict):
        # Some pipelines store per-fold {"train_feats": list_of_L_by_55 (len=n_tr_fold), "val_feats": list (len=n_va_fold), "Test_60": ..., ...}
        # or {"outer_folds": [{...}, ...]} or list of 5 fold dicts
        fold_objs = None
        for fk in ("outer_folds", "folds_data", "fold_data", "x55_folds", "folds"):
            if fk in raw and isinstance(raw[fk], (list, tuple)) and len(raw[fk]) == 5 and isinstance(raw[fk][0], dict):
                fold_objs = {f: raw[fk][f] for f in range(5)}
                break
        if fold_objs is None and all(k in raw for k in range(5)) and isinstance(raw[0], dict):
            fold_objs = {f: raw[f] for f in range(5)}
        elif fold_objs is None and all(str(k) in raw for k in range(5)) and isinstance(raw["0"], dict):
            fold_objs = {f: raw[str(f)] for f in range(5)}

        if fold_objs is not None:
            for f, sub in fold_objs.items():
                # Check if Train_335 is split into train + val subsets for fold f
                if "Train_335" not in x55[f]:
                    tr_idx = [i for i in range(len(splits["Train_335"])) if fold_of[i] != f]
                    va_idx = [i for i in range(len(splits["Train_335"])) if fold_of[i] == f]
                    tr_recs = [splits["Train_335"][i] for i in tr_idx]
                    va_recs = [splits["Train_335"][i] for i in va_idx]
                    tr_parsed, va_parsed = None, None
                    for sv in sub.values():
                        if tr_parsed is None:
                            tr_parsed = _try_parse_x55_split(sv, tr_recs)
                        if va_parsed is None:
                            va_parsed = _try_parse_x55_split(sv, va_recs)
                    if tr_parsed is not None and va_parsed is not None:
                        full_tr = [None] * len(splits["Train_335"])
                        for idx, arr in zip(tr_idx, tr_parsed):
                            full_tr[idx] = arr
                        for idx, arr in zip(va_idx, va_parsed):
                            full_tr[idx] = arr
                        x55[f]["Train_335"] = full_tr
                for sp in SPLIT_NAMES:
                    if sp not in x55[f]:
                        for sv in sub.values():
                            parsed = _try_parse_x55_split(sv, splits[sp])
                            if parsed is not None:
                                x55[f][sp] = parsed
                                break

    # Pattern 4: Handle single shared split list (e.g., {"Test_60": list_of_60_arrays, ...} averaged or fold-shared)
    if isinstance(raw, dict):
        for sp in SPLIT_NAMES:
            if all(sp not in x55[f] for f in range(5)):
                for k, v in raw.items():
                    parsed = _try_parse_x55_split(v, splits[sp])
                    if parsed is not None:
                        for f in range(5):
                            x55[f][sp] = parsed
                        break

    missing = [(f, sp) for f in range(5) for sp in SPLIT_NAMES if sp not in x55[f]]
    if missing:
        # Print diagnostic schema tree so we can inspect immediately
        def _describe(o, depth=0):
            pad = '  ' * depth
            if isinstance(o, dict):
                items = [f'{pad}  {k!r}: {_describe(v, depth+1)}' for k, v in list(o.items())[:12]]
                return '{\n' + '\n'.join(items) + f'\n{pad}}}'
            if isinstance(o, (list, tuple)):
                sample = _describe(o[0], depth+1) if len(o) > 0 else 'empty'
                return f'{type(o).__name__}(len={len(o)}, [0]={sample})'
            if isinstance(o, (np.ndarray, torch.Tensor)):
                return f'{type(o).__name__}(shape={tuple(o.shape)}, dtype={o.dtype})'
            return f'{type(o).__name__}({str(o)[:40]})'
        print('  [DEBUG X55 SCHEMA]\n' + _describe(raw))
        raise RuntimeError(f"Could not resolve all x55 splits from {X55_PATH}. Missing: {missing[:10]}")
    print("  [LOAD X55] Successfully resolved all 5 folds x 4 splits (55D)!")
    del raw
    gc.collect()
    return x55, fold_of


# ==============================================================================
# 2. Strictly E(3)-Invariant Whole-Protein k=20 Graph Builder (Built ONCE!)
# ==============================================================================
def build_e3_graph_k20(rec, k=20):
    ca = rec["ca"].astype(np.float64)
    sc = rec["sc"].astype(np.float64)
    normals = rec["normals"].astype(np.float64)
    s_vec = rec["s_vec"].astype(np.float64)
    esm = rec["esm"]

    L = ca.shape[0]
    k_eff = min(k, max(1, L - 1))
    diff_ca = ca[:, None, :] - ca[None, :, :]
    d_ca = np.sqrt(np.sum(diff_ca * diff_ca, axis=-1) + 1e-18)
    np.fill_diagonal(d_ca, np.inf)

    nbr_idx = np.argsort(d_ca, axis=1)[:, :k_eff]
    dst = np.repeat(np.arange(L, dtype=np.int64), k_eff)
    src = nbr_idx.reshape(-1).astype(np.int64)

    vec_ij = ca[src] - ca[dst]
    dist_ca = np.linalg.norm(vec_ij, axis=-1, keepdims=True)
    u_ij = vec_ij / (dist_ca + 1e-8)
    dist_sc = np.linalg.norm(sc[src] - sc[dst], axis=-1, keepdims=True)

    c_ca = np.linspace(3.0, 18.0, 8, dtype=np.float64)[None, :]
    rbf_ca = np.exp(-((dist_ca - c_ca) ** 2) / (2.0 * 2.5 ** 2)).astype(np.float32)
    c_sc = np.linspace(3.0, 16.0, 4, dtype=np.float64)[None, :]
    rbf_sc = np.exp(-((dist_sc - c_sc) ** 2) / (2.0 * 3.0 ** 2)).astype(np.float32)

    ni, nj = normals[dst], normals[src]
    si, sj = s_vec[dst], s_vec[src]
    o1 = np.sum(ni * nj, axis=-1, keepdims=True).astype(np.float32)
    o2 = np.sum(ni * u_ij, axis=-1, keepdims=True).astype(np.float32)
    o3 = np.sum(nj * u_ij, axis=-1, keepdims=True).astype(np.float32)
    o4 = np.sum(si * sj, axis=-1, keepdims=True).astype(np.float32)
    o5 = np.sum(si * u_ij, axis=-1, keepdims=True).astype(np.float32)

    sep = np.abs(src - dst).astype(np.float32)[:, None]
    s1 = np.log1p(sep) / 5.0
    s2 = (sep >= 6.0).astype(np.float32)

    h_hat = esm / (np.linalg.norm(esm, axis=-1, keepdims=True) + 1e-6)
    hi, hj = h_hat[dst], h_hat[src]
    sem_cos = np.sum(hi * hj, axis=-1, keepdims=True).astype(np.float32)
    sem_l2 = np.linalg.norm(hi - hj, axis=-1, keepdims=True).astype(np.float32)

    edge_attr = np.concatenate(
        [rbf_ca, rbf_sc, o1, o2, o3, o4, o5, s1, s2, sem_cos, sem_l2], axis=-1
    ).astype(np.float32)

    # Distance-decay scalar edge weight for GraphPPIS-style GCNII (symmetric normalized later)
    gcn_w = np.exp(-dist_ca.reshape(-1) / 8.0).astype(np.float32)

    return {
        "edge_index": torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
        "gcn_w": torch.tensor(gcn_w, dtype=torch.float32),
        "y": torch.tensor(rec["labels"], dtype=torch.float32),
    }


def build_all_graphs(splits):
    t0 = time.time()
    graphs = {sp: [build_e3_graph_k20(r, k=20) for r in splits[sp]] for sp in SPLIT_NAMES}
    print(f"  [GRAPHS] Built all 741 whole-protein k=20 E(3) graphs in {time.time() - t0:.1f}s.")
    return graphs


def collate_supergraph(x_list, g_list):
    xs, eis, eas, gws, ys = [], [], [], [], []
    offset = 0
    for x, g in zip(x_list, g_list):
        L = x.shape[0]
        xs.append(x)
        eis.append(g["edge_index"] + offset)
        eas.append(g["edge_attr"])
        gws.append(g["gcn_w"])
        ys.append(g["y"])
        offset += L
    return (
        torch.cat(xs, dim=0),
        torch.cat(eis, dim=1),
        torch.cat(eas, dim=0),
        torch.cat(gws, dim=0),
        torch.cat(ys, dim=0),
    )


# ==============================================================================
# 3. Model Architectures
# ==============================================================================
class BottleneckMLP20K(nn.Module):
    """Iso-parameter (~20,152p) non-linear MLP on 55D bottleneck — ZERO graph message passing."""
    def __init__(self, in_dim=55, h1=128, h2=96, feat_drop=0.10, dropout=0.20):
        super().__init__()
        self.feat_drop = nn.Dropout(feat_drop)
        self.skip = nn.Linear(in_dim, 1, bias=True)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(h2, 1, bias=False)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.04)

    def forward(self, x, edge_index=None, edge_attr=None, gcn_w=None):
        h = self.net(self.feat_drop(x))
        return (self.skip(x) + self.out(h)).squeeze(-1)


class GCNIILayer(nn.Module):
    """GraphPPIS-style deep residual GCNII layer with initial residual alpha and identity mapping beta."""
    def __init__(self, hidden_dim=64, alpha=0.15, theta=0.5, layer_idx=1, dropout=0.30):
        super().__init__()
        self.alpha = alpha
        self.beta = math.log(theta / layer_idx + 1.0)
        self.lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, h0, edge_index, gcn_w):
        src, dst = edge_index[0], edge_index[1]
        N = h.shape[0]
        # Normalized weighted neighborhood aggregation + self-loop
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, h[src] * gcn_w.unsqueeze(-1))
        deg = torch.zeros(N, 1, device=h.device, dtype=h.dtype)
        deg.index_add_(0, dst, gcn_w.unsqueeze(-1))
        # Add self-loop weight = 1.0
        prop = (agg + h) / (deg + 1.0)
        support = (1.0 - self.alpha) * prop + self.alpha * h0
        out = (1.0 - self.beta) * support + self.beta * self.lin(support)
        return self.norm(F.silu(self.drop(out)) + h)


class EndToEndGCNII(nn.Module):
    """GraphPPIS-style 6-layer deep GCNII ingesting raw standardized 1280D ESM-2 650M + 27D Geo."""
    def __init__(self, in_dim=1307, hidden_dim=64, num_layers=6, alpha=0.15, theta=0.5,
                 feat_drop=0.20, dropout=0.30):
        super().__init__()
        self.feat_drop = nn.Dropout(feat_drop)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([
            GCNIILayer(hidden_dim, alpha=alpha, theta=theta, layer_idx=l + 1, dropout=dropout)
            for l in range(num_layers)
        ])
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index, edge_attr=None, gcn_w=None):
        h0 = self.in_proj(self.feat_drop(x))
        h = h0
        for layer in self.layers:
            h = layer(h, h0, edge_index, gcn_w)
        return self.out(h).squeeze(-1)


class EdgeGATLayer(nn.Module):
    """AGAT-PPIS-style multi-head edge-augmented graph attention layer with initial residual."""
    def __init__(self, hidden_dim=64, edge_dim=21, num_heads=4, alpha=0.15, dropout=0.30, edge_drop=0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.alpha = alpha
        self.edge_drop = edge_drop

        self.w_node = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.att_src = nn.Parameter(torch.randn(1, num_heads, self.head_dim) * 0.1)
        self.att_dst = nn.Parameter(torch.randn(1, num_heads, self.head_dim) * 0.1)
        self.att_edge = nn.Parameter(torch.randn(1, num_heads, self.head_dim) * 0.1)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, h0, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        if self.training and self.edge_drop > 0.0:
            keep = torch.rand(src.shape[0], device=h.device) >= self.edge_drop
            src, dst, edge_attr = src[keep], dst[keep], edge_attr[keep]
        E, N = src.shape[0], h.shape[0]
        H, Dh = self.num_heads, self.head_dim

        hn = self.w_node(h).view(N, H, Dh)
        he = self.w_edge(edge_attr).view(E, H, Dh)

        # Edge-augmented LeakyReLU attention logits
        e_logit = F.leaky_relu(
            (hn[dst] * self.att_dst).sum(-1)
            + (hn[src] * self.att_src).sum(-1)
            + (he * self.att_edge).sum(-1),
            negative_slope=0.2,
        )  # (E, H)

        # Numerically stable per-destination softmax via scatter max
        max_e = torch.full((N, H), -1e9, device=h.device, dtype=h.dtype)
        max_e.scatter_reduce_(0, dst.unsqueeze(-1).expand(E, H), e_logit, reduce="amax", include_self=True)
        exp_e = torch.exp(e_logit - max_e[dst])
        denom = torch.zeros(N, H, device=h.device, dtype=h.dtype)
        denom.index_add_(0, dst, exp_e)
        att = exp_e / (denom[dst] + 1e-8)

        msg = (hn[src] + he) * att.unsqueeze(-1)
        agg = torch.zeros(N, H, Dh, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, msg)
        m = agg.reshape(N, self.hidden_dim)

        upd = (1.0 - self.alpha) * F.silu(self.out_proj(m)) + self.alpha * h0
        return self.norm(h + self.drop(upd))


class EndToEndEdgeGAT(nn.Module):
    """AGAT-PPIS-style 3-layer 4-head Edge-GAT ingesting raw standardized 1280D ESM-2 650M + 27D Geo."""
    def __init__(self, in_dim=1307, edge_dim=21, hidden_dim=64, num_layers=3, num_heads=4,
                 alpha=0.15, feat_drop=0.20, dropout=0.30, edge_drop=0.15):
        super().__init__()
        self.feat_drop = nn.Dropout(feat_drop)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([
            EdgeGATLayer(hidden_dim, edge_dim, num_heads, alpha=alpha, dropout=dropout, edge_drop=edge_drop)
            for _ in range(num_layers)
        ])
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index, edge_attr, gcn_w=None):
        h0 = self.in_proj(self.feat_drop(x))
        h = h0
        for layer in self.layers:
            h = layer(h, h0, edge_index, edge_attr)
        return self.out(h).squeeze(-1)


class MultiHeadGatedE3Layer(nn.Module):
    """Exact flagship Multi-Head Factorized Gated E(3) Layer."""
    def __init__(self, hidden_dim=28, edge_dim=21, num_heads=4, dropout=0.20, edge_drop=0.15):
        super().__init__()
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
        if self.training and self.edge_drop > 0.0:
            keep = torch.rand(src.shape[0], device=h.device) >= self.edge_drop
            src, dst, edge_attr = src[keep], dst[keep], edge_attr[keep]
        E, N = src.shape[0], h.shape[0]
        H, Dh = self.num_heads, self.head_dim

        q = self.w_dst(h)[dst].view(E, H, Dh)
        k = self.w_src(h)[src].view(E, H, Dh)
        ek = self.w_edge(edge_attr).view(E, H, Dh)
        w = torch.sigmoid((F.silu(q + k + ek) * self.att_w).sum(dim=-1) + self.att_b)

        v = self.val_src(h)[src].view(E, H, Dh)
        ev = self.val_edge(edge_attr).view(E, H, Dh)
        msg = F.silu(v + ev) * w.unsqueeze(-1)

        agg = torch.zeros(N, H, Dh, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, msg)
        w_sum = torch.zeros(N, H, 1, device=h.device, dtype=h.dtype)
        w_sum.index_add_(0, dst, w.unsqueeze(-1))
        m = (agg / (w_sum + 1e-5)).reshape(N, self.hidden_dim)
        return self.norm(h + self.node_mlp(torch.cat([h, m], dim=-1)))


class SurfPLMEGNNCompactPlus(nn.Module):
    """Exact 20,172-parameter flagship (node_dim=55, d=28) or End-to-End Full (node_dim=1307, d=64)."""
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

    def forward(self, x, edge_index, edge_attr, gcn_w=None):
        h = self.node_in(self.feat_drop(x))
        hs = []
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
            hs.append(h)
        h_rel = h - h.mean(dim=0, keepdim=True)
        h_jk = self.jk_norm(torch.cat(hs + [h_rel], dim=-1))
        return (self.skip(x) + self.out(h_jk)).squeeze(-1)


# ==============================================================================
# 4. Evaluation Metrics & Statistical Tests
# ==============================================================================
def compute_ece10(y, p):
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y)
    for b in range(10):
        m = (p >= bins[b]) & (p <= bins[b + 1] if b == 9 else p < bins[b + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def find_oof_threshold(y_oof, p_oof):
    best_t, best_mcc = 0.28, -1.0
    for t in np.linspace(0.15, 0.65, 51):
        mcc = matthews_corrcoef(y_oof, (p_oof >= t).astype(np.int64))
        if mcc > best_mcc:
            best_mcc, best_t = float(mcc), float(t)
    return best_t


def eval_split(recs, probs_list, thr):
    y = np.concatenate([r["labels"] for r in recs])
    p = np.concatenate(probs_list)
    yhat = (p >= thr).astype(np.int64)
    pp = [100.0 * roc_auc_score(r["labels"], pr) for r, pr in zip(recs, probs_list) if len(np.unique(r["labels"])) == 2]
    brier = float(np.mean((p - y) ** 2))
    return {
        "auroc": float(100.0 * roc_auc_score(y, p)),
        "auprc": float(100.0 * average_precision_score(y, p)),
        "mcc": float(matthews_corrcoef(y, yhat)),
        "f1": float(100.0 * f1_score(y, yhat)),
        "pp_auroc": float(np.mean(pp)),
        "ece10": compute_ece10(y, p),
        "brier": brier,
    }


def evaluate_all_splits(splits, preds_dict):
    y_oof = np.concatenate([r["labels"] for r in splits["Train_335"]])
    p_oof = np.concatenate(preds_dict["Train_335"])
    thr = find_oof_threshold(y_oof, p_oof)
    metrics = {"tau_star": thr}
    for sp in SPLIT_NAMES:
        metrics[sp] = eval_split(splits[sp], preds_dict[sp], thr)
    return metrics


def paired_wilcoxon_vs_ref(splits, ref_preds, base_preds):
    """Exact paired per-chain AUROC comparison: Flagship (ref) - Baseline (base)."""
    out = {}
    t60_d, ub31_d, t315_d = [], [], []
    for sp, bucket in [("Test_60", t60_d), ("UBtest_31", ub31_d), ("Test_315", t315_d)]:
        for r, pr, pb in zip(splits[sp], ref_preds[sp], base_preds[sp]):
            if len(np.unique(r["labels"])) == 2:
                bucket.append(100.0 * (roc_auc_score(r["labels"], pr) - roc_auc_score(r["labels"], pb)))
    for name, arr in [
        ("Test_60", np.array(t60_d)),
        ("UBtest_31", np.array(ub31_d)),
        ("Test_315", np.array(t315_d)),
        ("Unique_Bound_375", np.concatenate([t60_d, t315_d])),
    ]:
        _, pv = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(arr), size=(2000, len(arr)))
        boots = np.mean(arr[idx], axis=1)
        wins = int(np.sum(arr > 0))
        out[name] = {
            "n": int(len(arr)),
            "mean_delta": float(np.mean(arr)),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wins": wins,
            "win_pct": float(100.0 * wins / len(arr)),
            "wilcoxon_p": float(pv),
        }
    return out


# ==============================================================================
# 5. Standardized 5-Fold PyTorch Trainer & GBDT Trainer
# ==============================================================================
def build_raw1307_fold_tensors(splits, fold_of, fold_idx):
    """Strictly training-fold standardized 1307D (1280D ESM-2 650M + 27D Geo) features."""
    tr_idxs = [i for i in range(len(splits["Train_335"])) if fold_of[i] != fold_idx]
    # Streaming float64 mean & std over training fold only (low RAM)
    n_tot = 0
    s1 = np.zeros(1307, dtype=np.float64)
    s2 = np.zeros(1307, dtype=np.float64)
    for i in tr_idxs:
        r = splits["Train_335"][i]
        x = np.concatenate([r["esm"], r["geo27"]], axis=-1).astype(np.float64)
        n_tot += x.shape[0]
        s1 += x.sum(axis=0)
        s2 += (x * x).sum(axis=0)
    mu = (s1 / n_tot).astype(np.float32)
    var = np.maximum(s2 / n_tot - (s1 / n_tot) ** 2, 1e-12)
    sd = (np.sqrt(var) + 1e-6).astype(np.float32)

    out = {}
    for sp in SPLIT_NAMES:
        out[sp] = [
            torch.tensor((np.concatenate([r["esm"], r["geo27"]], axis=-1) - mu) / sd, dtype=torch.float32)
            for r in splits[sp]
        ]
    return out


@torch.no_grad()
def predict_model(model, x_list, g_list, device):
    model.eval()
    probs = []
    for x, g in zip(x_list, g_list):
        z = model(
            x.to(device),
            g["edge_index"].to(device),
            g["edge_attr"].to(device),
            g["gcn_w"].to(device),
        )
        probs.append(torch.sigmoid(z).cpu().numpy().astype(np.float32))
    return probs


def train_5fold_pytorch(
    model_name,
    model_fn,
    feature_mode,   # "x55" or "raw1307"
    splits,
    graphs,
    x55,
    fold_of,
    device,
    epochs=36,
    lr=3.5e-3,
    wd=3e-3,
    batch_size=16,
    warmup=3,
    base_seed=42,
):
    t_all = time.time()
    n_tr = len(splits["Train_335"])
    oof_preds = [None] * n_tr
    test_accum = {sp: [np.zeros(len(r["labels"]), dtype=np.float64) for r in splits[sp]] for sp in SPLIT_NAMES[1:]}
    n_params = None

    print(f"\n{'=' * 104}")
    print(f"[TRAIN 5-FOLD] {model_name} | features={feature_mode} | epochs={epochs}, lr={lr}, wd={wd}, base_seed={base_seed}")
    print(f"{'=' * 104}")

    for f in range(5):
        tf = time.time()
        seed_everything(base_seed + 100 * f)
        tr_idx = [i for i in range(n_tr) if fold_of[i] != f]
        va_idx = [i for i in range(n_tr) if fold_of[i] == f]

        if feature_mode == "x55":
            fold_x = {sp: [torch.tensor(a, dtype=torch.float32) for a in x55[f][sp]] for sp in SPLIT_NAMES}
        else:
            fold_x = build_raw1307_fold_tensors(splits, fold_of, f)

        model = model_fn().to(device)
        if n_params is None:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Trainable parameters: {n_params:,}")

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        def lr_lambda(ep):
            if ep < warmup:
                return float(ep + 1) / float(max(1, warmup))
            prog = (ep - warmup) / float(max(1, epochs - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        criterion = nn.BCEWithLogitsLoss()

        best_score = -1.0
        best_state = None
        va_x = [fold_x["Train_335"][i] for i in va_idx]
        va_g = [graphs["Train_335"][i] for i in va_idx]
        va_y = np.concatenate([splits["Train_335"][i]["labels"] for i in va_idx])

        rng_ep = np.random.default_rng(base_seed + 100 * f + 7)
        for ep in range(epochs):
            model.train()
            perm = rng_ep.permutation(tr_idx)
            for b0 in range(0, len(perm), batch_size):
                batch_ids = perm[b0:b0 + batch_size]
                bx, bei, bea, bgw, by = collate_supergraph(
                    [fold_x["Train_335"][i] for i in batch_ids],
                    [graphs["Train_335"][i] for i in batch_ids],
                )
                opt.zero_grad(set_to_none=True)
                logits = model(bx.to(device), bei.to(device), bea.to(device), bgw.to(device))
                loss = criterion(logits, by.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Evaluate on held-out outer validation fold
            va_probs_list = predict_model(model, va_x, va_g, device)
            va_p = np.concatenate(va_probs_list)
            sc = 0.5 * (roc_auc_score(va_y, va_p) + average_precision_score(va_y, va_p))
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        va_probs_list = predict_model(model, va_x, va_g, device)
        for idx, pr in zip(va_idx, va_probs_list):
            oof_preds[idx] = pr

        for sp in SPLIT_NAMES[1:]:
            sp_probs = predict_model(model, fold_x[sp], graphs[sp], device)
            for i, pr in enumerate(sp_probs):
                test_accum[sp][i] += pr / 5.0

        print(f"  Fold {f + 1}/5 done in {time.time() - tf:5.1f}s | Best Val 0.5*(AUC+PR) = {100.0 * best_score:.2f}%")
        del fold_x, model, best_state
        gc.collect()

    preds = {"Train_335": oof_preds}
    for sp in SPLIT_NAMES[1:]:
        preds[sp] = [a.astype(np.float32) for a in test_accum[sp]]

    metrics = evaluate_all_splits(splits, preds)
    metrics["params"] = int(n_params)
    metrics["train_time_sec"] = float(time.time() - t_all)
    print(
        f"  [RESULT] {model_name} ({n_params:,}p, {metrics['train_time_sec']:.1f}s) -> "
        f"OOF: {metrics['Train_335']['auroc']:.2f}/{metrics['Train_335']['auprc']:.2f} | "
        f"Test_60: {metrics['Test_60']['auroc']:.2f}/{metrics['Test_60']['auprc']:.2f} (MCC {metrics['Test_60']['mcc']:.3f}) | "
        f"UBtest_31: {metrics['UBtest_31']['auroc']:.2f}/{metrics['UBtest_31']['auprc']:.2f} | "
        f"Test_315: {metrics['Test_315']['auroc']:.2f}/{metrics['Test_315']['auprc']:.2f}"
    )
    return metrics, preds


def train_5fold_gbdt(splits, x55, fold_of):
    t_all = time.time()
    n_tr = len(splits["Train_335"])
    oof_preds = [None] * n_tr
    test_accum = {sp: [np.zeros(len(r["labels"]), dtype=np.float64) for r in splits[sp]] for sp in SPLIT_NAMES[1:]}

    print(f"\n{'=' * 104}")
    print("[TRAIN 5-FOLD] 1B. 55D Bottleneck GBDT (HistGradientBoostingClassifier, Zero Graph)")
    print(f"{'=' * 104}")

    for f in range(5):
        tf = time.time()
        tr_idx = [i for i in range(n_tr) if fold_of[i] != f]
        va_idx = [i for i in range(n_tr) if fold_of[i] == f]

        X_tr = np.concatenate([x55[f]["Train_335"][i] for i in tr_idx], axis=0)
        y_tr = np.concatenate([splits["Train_335"][i]["labels"] for i in tr_idx], axis=0)

        clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42 + 100 * f,
        )
        clf.fit(X_tr, y_tr)

        for i in va_idx:
            oof_preds[i] = clf.predict_proba(x55[f]["Train_335"][i])[:, 1].astype(np.float32)

        for sp in SPLIT_NAMES[1:]:
            for i, arr in enumerate(x55[f][sp]):
                test_accum[sp][i] += clf.predict_proba(arr)[:, 1] / 5.0

        va_y = np.concatenate([splits["Train_335"][i]["labels"] for i in va_idx])
        va_p = np.concatenate([oof_preds[i] for i in va_idx])
        print(
            f"  Fold {f + 1}/5 done in {time.time() - tf:4.1f}s | Trees={clf.n_iter_:3d} | "
            f"Val AUC/PR = {100*roc_auc_score(va_y, va_p):.2f}% / {100*average_precision_score(va_y, va_p):.2f}%"
        )

    preds = {"Train_335": oof_preds}
    for sp in SPLIT_NAMES[1:]:
        preds[sp] = [a.astype(np.float32) for a in test_accum[sp]]

    metrics = evaluate_all_splits(splits, preds)
    metrics["params"] = "Trees (HistGBM)"
    metrics["train_time_sec"] = float(time.time() - t_all)
    print(
        f"  [RESULT] 55D Bottleneck GBDT ({metrics['train_time_sec']:.1f}s) -> "
        f"OOF: {metrics['Train_335']['auroc']:.2f}/{metrics['Train_335']['auprc']:.2f} | "
        f"Test_60: {metrics['Test_60']['auroc']:.2f}/{metrics['Test_60']['auprc']:.2f} (MCC {metrics['Test_60']['mcc']:.3f}) | "
        f"UBtest_31: {metrics['UBtest_31']['auroc']:.2f}/{metrics['UBtest_31']['auprc']:.2f} | "
        f"Test_315: {metrics['Test_315']['auroc']:.2f}/{metrics['Test_315']['auprc']:.2f}"
    )
    return metrics, preds


def save_checkpoint(results_dict, preds_dict):
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
    torch.save(preds_dict, OUT_PREDS)


def main():
    ap = argparse.ArgumentParser(description="Step 14: Fair PLM Baselines & Multi-Seed Audit")
    ap.add_argument("--stage", type=int, default=0, choices=[0, 1, 2, 3],
                    help="0 = Run all stages (1, 2, 3); or run only a specific stage")
    ap.add_argument("--force", action="store_true", help="Re-run even if already saved in step14 JSON")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 4))

    print("=" * 104)
    print(f"STEP 14: FAIR HEAD-TO-HEAD PLM BASELINES, NON-LINEAR CONTROLS & 3-SEED AUDIT ({BASE_DIR})")
    print(f"Device: {device} | CPU threads: {torch.get_num_threads()}")
    print("=" * 104)

    # Load existing partial checkpoint if resuming
    results = {"models": {}, "multiseed_compact_plus": {}, "paired_wilcoxon_vs_flagship": {}}
    saved_preds = {}
    if not args.force and os.path.isfile(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"[RESUME] Loaded existing results from '{OUT_JSON}' with models: {list(results.get('models', {}).keys())}")
    if not args.force and os.path.isfile(OUT_PREDS):
        saved_preds = torch.load(OUT_PREDS, map_location="cpu", weights_only=False)

    run_s1 = args.stage in (0, 1)
    run_s2 = args.stage in (0, 2)
    run_s3 = args.stage in (0, 3)

    splits = load_splits()
    x55, fold_of = load_crossfit_x55(splits)
    if run_s2 or run_s3:
        graphs = build_all_graphs(splits)
    else:
        # Lightweight dummy graphs for Stage 1 (MLP/GBDT do not use graph edges)
        graphs = {
            sp: [{
                "edge_index": torch.zeros((2, 0), dtype=torch.long),
                "edge_attr": torch.zeros((0, 21), dtype=torch.float32),
                "gcn_w": torch.zeros((0,), dtype=torch.float32),
                "y": torch.tensor(r["labels"], dtype=torch.float32),
            } for r in splits[sp]]
            for sp in SPLIT_NAMES
        }
        print("  [GRAPHS] Skipped k=20 edge construction for Stage 1 (non-graph baselines).")

    # --------------------------------------------------------------------------
    # STAGE 1: Non-Graph Non-Linear Baselines on 55D Bottleneck
    # --------------------------------------------------------------------------
    if run_s1:
        k_mlp = "1A. 55D Bottleneck MLP (20K, No Graph)"
        if args.force or k_mlp not in results["models"]:
            m, p = train_5fold_pytorch(
                k_mlp,
                lambda: BottleneckMLP20K(in_dim=55, h1=128, h2=96, feat_drop=0.10, dropout=0.20),
                "x55", splits, graphs, x55, fold_of, device,
                epochs=36, lr=3.5e-3, wd=3e-3, batch_size=16, warmup=3, base_seed=42,
            )
            results["models"][k_mlp] = m
            saved_preds[k_mlp] = p
            save_checkpoint(results, saved_preds)

        k_gbdt = "1B. 55D Bottleneck GBDT (HistGBM, No Graph)"
        if args.force or k_gbdt not in results["models"]:
            m, p = train_5fold_gbdt(splits, x55, fold_of)
            results["models"][k_gbdt] = m
            saved_preds[k_gbdt] = p
            save_checkpoint(results, saved_preds)

    # --------------------------------------------------------------------------
    # STAGE 2: Fair End-to-End PLM-Enhanced GNNs on Raw 1280D ESM-2 650M + Geo27
    # --------------------------------------------------------------------------
    if run_s2:
        k_gcnii = "2A. End-to-End GCNII (GraphPPIS-style, ESM-2 650M)"
        if args.force or k_gcnii not in results["models"]:
            m, p = train_5fold_pytorch(
                k_gcnii,
                lambda: EndToEndGCNII(in_dim=1307, hidden_dim=64, num_layers=6, alpha=0.15, theta=0.5, feat_drop=0.20, dropout=0.30),
                "raw1307", splits, graphs, x55, fold_of, device,
                epochs=30, lr=2.0e-3, wd=5e-3, batch_size=16, warmup=3, base_seed=42,
            )
            results["models"][k_gcnii] = m
            saved_preds[k_gcnii] = p
            save_checkpoint(results, saved_preds)

        k_gat = "2B. End-to-End Edge-GAT (AGAT-PPIS-style, ESM-2 650M)"
        if args.force or k_gat not in results["models"]:
            m, p = train_5fold_pytorch(
                k_gat,
                lambda: EndToEndEdgeGAT(in_dim=1307, edge_dim=21, hidden_dim=64, num_layers=3, num_heads=4, alpha=0.15, feat_drop=0.20, dropout=0.30, edge_drop=0.15),
                "raw1307", splits, graphs, x55, fold_of, device,
                epochs=30, lr=2.0e-3, wd=5e-3, batch_size=16, warmup=3, base_seed=42,
            )
            results["models"][k_gat] = m
            saved_preds[k_gat] = p
            save_checkpoint(results, saved_preds)

        k_full = "2C. End-to-End SurfPLM-EGNN-Full (No Bottleneck, ESM-2 650M)"
        if args.force or k_full not in results["models"]:
            m, p = train_5fold_pytorch(
                k_full,
                lambda: SurfPLMEGNNCompactPlus(node_dim=1307, edge_dim=21, hidden_dim=64, num_layers=3, num_heads=4, feat_drop=0.20, dropout=0.30, edge_drop=0.15),
                "raw1307", splits, graphs, x55, fold_of, device,
                epochs=30, lr=2.0e-3, wd=5e-3, batch_size=16, warmup=3, base_seed=42,
            )
            results["models"][k_full] = m
            saved_preds[k_full] = p
            save_checkpoint(results, saved_preds)

    # --------------------------------------------------------------------------
    # STAGE 3: 3-Seed Stability Audit for Flagship SurfPLM-EGNN-Compact+ (20,172p)
    # --------------------------------------------------------------------------
    if run_s3:
        seed_runs = results.setdefault("multiseed_compact_plus", {}).setdefault("runs", {})
        for bseed in (42, 1042, 2042):
            sk = f"seed_{bseed}"
            if args.force or sk not in seed_runs:
                m, p = train_5fold_pytorch(
                    f"3. Flagship Compact+ (d=28, 20,172p) [base_seed={bseed}]",
                    lambda: SurfPLMEGNNCompactPlus(node_dim=55, edge_dim=21, hidden_dim=28, num_layers=3, num_heads=4, feat_drop=0.10, dropout=0.20, edge_drop=0.15),
                    "x55", splits, graphs, x55, fold_of, device,
                    epochs=36, lr=3.5e-3, wd=3e-3, batch_size=16, warmup=3, base_seed=bseed,
                )
                seed_runs[sk] = m
                saved_preds[f"CompactPlus_{sk}"] = p
                save_checkpoint(results, saved_preds)

        if len(seed_runs) >= 2:
            summary = {}
            for sp in SPLIT_NAMES:
                summary[sp] = {}
                for metric_k in ("auroc", "auprc", "mcc", "ece10", "brier"):
                    vals = [seed_runs[sk][sp][metric_k] for sk in sorted(seed_runs.keys())]
                    summary[sp][metric_k] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "values": vals,
                    }
            results["multiseed_compact_plus"]["summary"] = summary
            save_checkpoint(results, saved_preds)

    # --------------------------------------------------------------------------
    # Paired Statistical Comparison: Flagship Compact+ (20K) vs Every New Baseline
    # --------------------------------------------------------------------------
    ref_preds = saved_preds.get("CompactPlus_seed_42")
    if ref_preds is None and os.path.isfile(REF_PREDS_PATH):
        raw_p = torch.load(REF_PREDS_PATH, map_location="cpu", weights_only=False)
        cont = raw_p
        for k in ("predictions", "preds", "models", "model_preds"):
            if isinstance(raw_p, dict) and k in raw_p and isinstance(raw_p[k], dict):
                cont = raw_p[k]
                break
        sp_als = {
            "Train_335": ["Train_335", "train_335", "oof", "OOF", "train_oof"],
            "Test_60":   ["Test_60", "test_60", "t60", "T60"],
            "UBtest_31": ["UBtest_31", "ubtest_31", "ub31", "UB31"],
            "Test_315":  ["Test_315", "test_315", "t315", "T315"],
        }
        for mk, mv in cont.items():
            if not isinstance(mv, dict):
                continue
            if not any(t in mk.lower() for t in ("d=28", "3. surfplm", "3. compact")):
                continue
            cand = {}
            for sp, als in sp_als.items():
                lengths = [len(r["labels"]) for r in splits[sp]]
                tot = sum(lengths)
                found = None
                for al in als:
                    if al in mv:
                        v = mv[al]
                        if isinstance(v, (list, tuple)) and len(v) == len(lengths):
                            arrs = [to_np(a, np.float32).reshape(-1) for a in v]
                            if all(len(a) == L for a, L in zip(arrs, lengths)):
                                found = arrs
                                break
                        else:
                            arr = to_np(v, np.float32).reshape(-1)
                            if len(arr) == tot:
                                out_l, pos = [], 0
                                for L in lengths:
                                    out_l.append(arr[pos:pos + L])
                                    pos += L
                                found = out_l
                                break
                if found is not None:
                    cand[sp] = found
            if "Test_60" in cand and "UBtest_31" in cand and "Test_315" in cand:
                ref_preds = cand
                print(f"  [REF] Loaded flagship predictions '{mk}' from '{REF_PREDS_PATH}' for paired Wilcoxon tests.")
                break

    if ref_preds is not None:
        print(f"\n{'=' * 104}")
        print("PAIRED WILCOXON SIGNIFICANCE: FLAGSHIP Compact+ (20K) vs. FAIR STAGE 1 & STAGE 2 BASELINES")
        print(f"{'=' * 104}")
        for mk in sorted(results["models"].keys()):
            if mk in saved_preds:
                pw = paired_wilcoxon_vs_ref(splits, ref_preds, saved_preds[mk])
                results["paired_wilcoxon_vs_flagship"][mk] = pw
                u = pw["Unique_Bound_375"]
                t6 = pw["Test_60"]
                print(
                    f"  vs. {mk:<58} | Test_60: {t6['mean_delta']:+5.2f}% (p={t6['wilcoxon_p']:.2e}) | "
                    f"Unique_375: {u['mean_delta']:+5.2f}% [{u['ci95'][0]:+5.2f},{u['ci95'][1]:+5.2f}] "
                    f"({u['wins']}/{u['n']} wins, p={u['wilcoxon_p']:.2e})"
                )
        save_checkpoint(results, saved_preds)

    # --------------------------------------------------------------------------
    # Final Summary Table Printout
    # --------------------------------------------------------------------------
    print(f"\n{'=' * 116}")
    print("FINAL SUMMARY — STEP 14 FAIR PLM BASELINES, NON-LINEAR BOTTLENECK CONTROLS & 3-SEED STABILITY")
    print(f"{'=' * 116}")
    hdr = f"{'Model':<58} | {'Params':>9} | {'Test_60 AUC/PR (MCC)':>21} | {'UB31 AUC/PR':>12} | {'T315 AUC/PR':>12}"
    print(hdr)
    print("-" * len(hdr))
    for mk in sorted(results["models"].keys()):
        m = results["models"][mk]
        ps = f"{m['params']:,}" if isinstance(m["params"], int) else str(m["params"])
        print(
            f"{mk:<58} | {ps:>9} | "
            f"{m['Test_60']['auroc']:5.2f}/{m['Test_60']['auprc']:5.2f} ({m['Test_60']['mcc']:.3f}) | "
            f"{m['UBtest_31']['auroc']:5.2f}/{m['UBtest_31']['auprc']:5.2f} | "
            f"{m['Test_315']['auroc']:5.2f}/{m['Test_315']['auprc']:5.2f}"
        )

    if "summary" in results.get("multiseed_compact_plus", {}):
        s = results["multiseed_compact_plus"]["summary"]
        print("-" * len(hdr))
        print(
            f"{'3-Seed Flagship Compact+ (d=28, mean +/- std)':<58} | {'20,172':>9} | "
            f"{s['Test_60']['auroc']['mean']:5.2f}+/-{s['Test_60']['auroc']['std']:.2f} / "
            f"{s['Test_60']['auprc']['mean']:5.2f}+/-{s['Test_60']['auprc']['std']:.2f} | "
            f"{s['UBtest_31']['auroc']['mean']:5.2f}+/-{s['UBtest_31']['auroc']['std']:.2f} | "
            f"{s['Test_315']['auroc']['mean']:5.2f}+/-{s['Test_315']['auroc']['std']:.2f}"
        )
        print("\n[3-SEED DETAILED MEAN +/- STD]")
        for sp in SPLIT_NAMES:
            d = s[sp]
            print(
                f"  {sp:<10}: AUROC={d['auroc']['mean']:.2f} +/- {d['auroc']['std']:.2f}% | "
                f"AUPRC={d['auprc']['mean']:.2f} +/- {d['auprc']['std']:.2f}% | "
                f"MCC={d['mcc']['mean']:.3f} +/- {d['mcc']['std']:.3f} | "
                f"ECE10={d['ece10']['mean']:.4f} +/- {d['ece10']['std']:.4f}"
            )

    print(f"\nSTEP 14 COMPLETE in {(time.time() - t_start)/60.0:.1f} min! Saved -> '{OUT_JSON}'")


if __name__ == "__main__":
    main()
