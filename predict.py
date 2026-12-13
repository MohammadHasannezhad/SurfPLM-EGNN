#!/usr/bin/env python3
"""
SurfPLM-EGNN-Compact+ — Standalone Zero-MSA Protein Interface Prediction CLI
============================================================================
Predicts calibrated residue-level protein-protein interaction (PPI) binding
probabilities from any isolated monomeric 3D structure (PDB or mmCIF, including
experimental PDB and AlphaFold2/ESMFold predicted models) without MSAs.

Usage:
    python predict.py --pdb path/to/protein.pdb --chain A --out outputs/
    python predict.py --pdb AF-P12345-F1.pdb --chain A --out outputs/ --is-alphafold --verify-e3

Outputs:
    1. <stem>_chain<X>_predictions.csv   : Per-residue probability, binary site call, & pLDDT (if AF2)
    2. <stem>_chain<X>_surfplm.pdb       : Input chain with probabilities (0-100) encoded in B-factor for PyMOL
"""

import argparse
import csv
import math
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser, MMCIFParser, PDBIO, Select

warnings.filterwarnings("ignore")

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K",
}

Z_GEO_COLS = [1, 2, 6, 8, 10, 11, 12, 16]


# ==============================================================================
# 1. Model Definition (Exact 20,172-Parameter 4-Head JK E(3)-MPNN)
# ==============================================================================
class MultiHeadGatedE3Layer(nn.Module):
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

    def forward(self, x, edge_index, edge_attr):
        h = self.node_in(self.feat_drop(x))
        hs = []
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
            hs.append(h)
        h_rel = h - h.mean(dim=0, keepdim=True)
        h_jk = self.jk_norm(torch.cat(hs + [h_rel], dim=-1))
        return (self.skip(x) + self.out(h_jk)).squeeze(-1)


# ==============================================================================
# 2. Monomer 3D Parsing & Strictly E(3)-Invariant Feature Construction
# ==============================================================================
def parse_monomer_structure(struct_path, chain_id=None):
    ext = os.path.splitext(struct_path)[1].lower()
    parser = MMCIFParser(QUIET=True) if ext in (".cif", ".mmcif") else PDBParser(QUIET=True)
    structure = parser.get_structure("target", struct_path)
    model = next(structure.get_models())

    avail_chains = [c.id for c in model.get_chains()]
    if chain_id is None:
        chain = next(model.get_chains())
        chain_id = chain.id
    else:
        if chain_id not in model:
            raise ValueError(f"Chain '{chain_id}' not found in {struct_path}. Available chains: {avail_chains}")
        chain = model[chain_id]

    residues_meta = []
    ca_list, sc_list, cb_list, bfac_list, all_heavy = [], [], [], [], []
    seq_chars = []

    for res in chain:
        if res.id[0] != " ":
            continue
        rname = res.get_resname().strip().upper()
        if rname not in AA3TO1 or "CA" not in res:
            continue
        aa = AA3TO1[rname]
        ca = res["CA"].get_coord().astype(np.float32)
        bfac = float(res["CA"].get_bfactor())

        sc_atoms = []
        for atom in res:
            el = (atom.element or "").strip().upper()
            aname = atom.get_name().strip()
            if el == "H" or aname.startswith("H"):
                continue
            coord = atom.get_coord().astype(np.float32)
            all_heavy.append(coord)
            if aname not in ("N", "CA", "C", "O", "OXT"):
                sc_atoms.append(coord)

        sc = np.mean(sc_atoms, axis=0).astype(np.float32) if sc_atoms else ca.copy()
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

        seq_chars.append(aa)
        ca_list.append(ca)
        sc_list.append(sc)
        cb_list.append(cb)
        bfac_list.append(bfac)
        residues_meta.append((res.id[1], res.id[2].strip(), rname, aa))

    if len(seq_chars) < 5:
        raise ValueError(f"Chain '{chain_id}' has fewer than 5 resolved standard amino-acid residues.")

    return {
        "structure": structure,
        "chain_id": chain_id,
        "seq": "".join(seq_chars),
        "residues_meta": residues_meta,
        "ca": np.asarray(ca_list, dtype=np.float32),
        "sc": np.asarray(sc_list, dtype=np.float32),
        "cb": np.asarray(cb_list, dtype=np.float32),
        "bfac": np.asarray(bfac_list, dtype=np.float32),
        "all_heavy": np.asarray(all_heavy, dtype=np.float32),
    }


def extract_monomer_geometry(ca, sc, cb, all_heavy, seq, aa_phys5):
    # Compute all Euclidean distances & inner products in float64 to preserve exact E(3) invariance
    ca = np.asarray(ca, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    cb = np.asarray(cb, dtype=np.float64)
    all_heavy = np.asarray(all_heavy, dtype=np.float64)
    L = len(seq)
    dv = cb - ca
    dv_norm = np.linalg.norm(dv, axis=-1, keepdims=True)
    s_vec = dv / (dv_norm + 1e-8)
    zero_s = (dv_norm[:, 0] < 1e-5)
    if np.any(zero_s):
        s_vec[zero_s] = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    atom_tree = cKDTree(all_heavy)
    normals = np.zeros((L, 3), dtype=np.float64)
    burial = np.zeros((L, 5), dtype=np.float32)
    radii = [8.0, 10.0, 12.0, 16.0, 20.0]
    scales = [25.0, 50.0, 85.0, 180.0, 320.0]

    for i in range(L):
        for ri, (R, cR) in enumerate(zip(radii, scales)):
            nbrs = atom_tree.query_ball_point(sc[i], R)
            burial[i, ri] = math.tanh(len(nbrs) / cR)
            if ri == 2:
                if len(nbrs) >= 5:
                    cent = all_heavy[nbrs].mean(axis=0)
                    nv = sc[i] - cent
                    nnorm = float(np.linalg.norm(nv))
                    normals[i] = nv / nnorm if nnorm > 1e-6 else s_vec[i]
                else:
                    normals[i] = s_vec[i]

    geo18 = np.zeros((L, 18), dtype=np.float32)
    default_phys = np.zeros(5, dtype=np.float32)
    for i, aa in enumerate(seq):
        geo18[i, :5] = aa_phys5.get(aa, default_phys)
    geo18[:, 5:10] = burial

    diff_ca = ca[:, None, :] - ca[None, :, :]
    d_ca = np.sqrt(np.sum(diff_ca * diff_ca, axis=-1) + 1e-18)
    for i in range(L):
        m13 = (d_ca[i] <= 13.0)
        m13[i] = False
        if np.any(m13):
            dots = (ca[m13] - ca[i]) @ s_vec[i]
            geo18[i, 10] = math.tanh(float(np.sum(dots >= 0.0)) / 18.0)
            geo18[i, 11] = math.tanh(float(np.sum(dots < 0.0)) / 18.0)

        m10 = (d_ca[i] <= 10.0)
        m10[i] = False
        if np.sum(m10) >= 3:
            vecs10 = ca[m10] - ca[i]
            dists10 = d_ca[i, m10]
            kappa = float(np.mean((vecs10 @ normals[i]) / (dists10 + 1e-8)))
            geo18[i, 12] = 0.5 * math.tanh(2.5 * kappa)
            pts = ca[m10]
            pts_c = pts - pts.mean(axis=0, keepdims=True)
            cov = (pts_c.T @ pts_c) / max(1, pts.shape[0])
            evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
            geo18[i, 13] = float((evals[1] - evals[2]) / (evals[0] + 1e-8)) - 0.35

    for i in range(L):
        i_m2, i_p2 = max(0, i - 2), min(L - 1, i + 2)
        span = float(np.linalg.norm(ca[i_p2] - ca[i_m2]))
        geo18[i, 14] = float(np.clip((span - 4.5) / 9.5, 0.0, 1.0)) - 0.45
        if 0 < i < L - 1:
            v1 = ca[i] - ca[i - 1]
            v2 = ca[i + 1] - ca[i]
            geo18[i, 15] = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))

    com = ca.mean(axis=0, keepdims=True)
    r_com = np.linalg.norm(ca - com, axis=-1)
    geo18[:, 16] = (r_com / (float(np.percentile(r_com, 90)) + 1e-8) - 0.7).astype(np.float32)
    term_d = np.minimum(np.arange(L), L - 1 - np.arange(L)).astype(np.float32)
    geo18[:, 17] = np.tanh(term_d / 20.0) - 0.5
    return s_vec, normals, geo18


def gaussian_pool_3d(ca, esm, radius, sigma):
    ca64 = np.asarray(ca, dtype=np.float64)
    diff = ca64[:, None, :] - ca64[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    mask = (d2 <= radius * radius)
    np.fill_diagonal(mask, False)
    W = np.exp(-d2 / (2.0 * sigma * sigma)) * mask
    row_sum = W.sum(axis=1, keepdims=True)
    empty = (row_sum[:, 0] < 1e-8)
    out = (W / np.maximum(row_sum, 1e-8)).astype(np.float32) @ esm.astype(np.float32)
    if np.any(empty):
        out[empty] = esm[empty]
    return out.astype(np.float32)


def build_e3_graph_k20(ca, sc, s_vec, normals, esm, k=20):
    ca = np.asarray(ca, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    s_vec = np.asarray(s_vec, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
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
    sem_cos = np.sum(hi * hj, axis=-1, keepdims=True)
    sem_l2 = np.linalg.norm(hi - hj, axis=-1, keepdims=True)

    edge_attr = np.concatenate(
        [rbf_ca, rbf_sc, o1, o2, o3, o4, o5, s1, s2, sem_cos, sem_l2], axis=-1
    ).astype(np.float32)
    edge_index = np.stack([src, dst], axis=0)
    return torch.tensor(edge_index, dtype=torch.long), torch.tensor(edge_attr, dtype=torch.float32)


def assemble_x55(view_mats, projectors, fold_idx, ca, geo18, res_mask, col_perm=None):
    cols = []
    for v in ("esm", "s8", "s15", "s24", "joint"):
        X = view_mats[v]
        for mode in ("bal", "unw"):
            w, b = projectors[fold_idx][(v, mode)]
            cols.append((X @ w + b).astype(np.float32))
    s10 = np.stack(cols, axis=-1)
    L = s10.shape[0]
    eb, eu, s8b, s8u, s15b, s15u, s24b, s24u, jb, ju = [s10[:, i] for i in range(10)]

    z5 = np.stack([(v - v.mean()) / (v.std() + 1e-5) for v in (eu, s8u, s15u, jb, ju)], axis=-1)
    r2 = np.stack([
        np.argsort(np.argsort(ju)).astype(np.float32) / max(1.0, L - 1.0) - 0.5,
        np.argsort(np.argsort(jb)).astype(np.float32) / max(1.0, L - 1.0) - 0.5,
    ], axis=-1)
    c4 = np.stack([eb - s15b, eb - s24b, s8b - s24b, eu - s15u], axis=-1)

    k12 = min(12, max(1, L - 1))
    ca64 = np.asarray(ca, dtype=np.float64)
    d_ca = np.linalg.norm(ca64[:, None, :] - ca64[None, :, :], axis=-1)
    np.fill_diagonal(d_ca, np.inf)
    nbr12 = np.argsort(d_ca, axis=1)[:, :k12]
    ju_n, jb_n = ju[nbr12], jb[nbr12]
    p7 = np.stack([
        ju_n.mean(1), ju_n.max(1), ju - ju_n.mean(1), ju_n.std(1),
        jb_n.mean(1), jb_n.max(1), jb - jb_n.mean(1),
    ], axis=-1)

    z_geo = np.stack([(geo18[:, c] - geo18[:, c].mean()) / (geo18[:, c].std() + 1e-5) for c in Z_GEO_COLS], axis=-1)
    x_geo27 = np.concatenate([geo18, z_geo, (res_mask - 1.0)[:, None]], axis=-1)
    x55 = np.concatenate([s10, z5, r2, c4, p7, x_geo27], axis=-1).astype(np.float32)
    return x55[:, col_perm] if col_perm is not None else x55


# ==============================================================================
# 3. Single-Pass Frozen ESM-2 650M Embedding (Sliding Window for L > 1000)
# ==============================================================================
@torch.no_grad()
def extract_esm2_embeddings(seq, model_name, device, max_len=1000, stride=700):
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    L = len(seq)
    if L <= max_len:
        inp = {k: v.to(device) for k, v in tokenizer(seq, return_tensors="pt", add_special_tokens=True).items()}
        emb = model(**inp).last_hidden_state[0, 1:L + 1].float().cpu().numpy()
        return emb

    D = model.config.hidden_size
    acc = np.zeros((L, D), dtype=np.float32)
    cnt = np.zeros((L, 1), dtype=np.float32)
    start = 0
    while start < L:
        end = min(L, start + max_len)
        sub = seq[start:end]
        inp = {k: v.to(device) for k, v in tokenizer(sub, return_tensors="pt", add_special_tokens=True).items()}
        out = model(**inp).last_hidden_state[0, 1:len(sub) + 1].float().cpu().numpy()
        acc[start:end] += out
        cnt[start:end] += 1.0
        if end == L:
            break
        start += stride
    return acc / np.maximum(cnt, 1.0)


@torch.no_grad()
def run_5fold_inference(ca, sc, cb, all_heavy, seq, esm, ckpt, gnn_models, projectors, device):
    aa_phys5 = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["aa_phys5"].items()}
    col_perm = ckpt["col_perm"]
    res_mask = np.ones(len(seq), dtype=np.float32)

    s_vec, normals, geo18 = extract_monomer_geometry(ca, sc, cb, all_heavy, seq, aa_phys5)
    s8 = gaussian_pool_3d(ca, esm, 9.0, 5.5)
    s15 = gaussian_pool_3d(ca, esm, 16.0, 10.0)
    s24 = gaussian_pool_3d(ca, esm, 24.0, 15.0)
    view_mats = {
        "esm": esm, "s8": s8, "s15": s15, "s24": s24,
        "joint": np.concatenate([esm, s15], axis=-1),
    }
    ei, ea = build_e3_graph_k20(ca, sc, s_vec, normals, esm, k=20)
    ei, ea = ei.to(device), ea.to(device)

    fold_logits, fold_probs = [], []
    for f in range(5):
        x55 = torch.tensor(assemble_x55(view_mats, projectors, f, ca, geo18, res_mask, col_perm), dtype=torch.float32, device=device)
        z = gnn_models[f](x55, ei, ea)
        fold_logits.append(z.cpu().numpy())
        fold_probs.append(torch.sigmoid(z).cpu().numpy())
    return np.mean(fold_probs, axis=0), np.mean(fold_logits, axis=0)


class ChainSelect(Select):
    def __init__(self, target_chain_id):
        self.target_chain_id = target_chain_id

    def accept_chain(self, chain):
        return chain.id == self.target_chain_id

    def accept_residue(self, residue):
        return residue.id[0] == " "


def write_bfactor_pdb(structure, chain_id, residues_meta, probs, out_pdb_path):
    prob_map = {(resseq, icode): float(100.0 * p) for (resseq, icode, _, _), p in zip(residues_meta, probs)}
    model = next(structure.get_models())
    for res in model[chain_id]:
        if res.id[0] == " ":
            key = (res.id[1], res.id[2].strip())
            bval = prob_map.get(key, 0.0)
            for atom in res:
                atom.set_bfactor(bval)
    io = PDBIO()
    io.set_structure(model)
    io.save(out_pdb_path, ChainSelect(chain_id))


def main():
    ap = argparse.ArgumentParser(description="SurfPLM-EGNN-Compact+ Zero-MSA PPI Interface Site Predictor")
    ap.add_argument("--pdb", required=True, help="Path to monomeric PDB or mmCIF structure file")
    ap.add_argument("--chain", default=None, help="Chain ID to score (default: first chain in Model 1)")
    ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(__file__), "checkpoints", "surfplm_egnn_650m_compact_plus_5fold.pt"),
                    help="Path to portable 5-fold checkpoint (.pt)")
    ap.add_argument("--out", default="predictions_out", help="Output directory")
    ap.add_argument("--threshold", type=float, default=0.28, help="Binary classification threshold (default: 0.28 OOF MCC optimal)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device")
    ap.add_argument("--is-alphafold", action="store_true", help="Flag input B-factor as AlphaFold2 pLDDT and warn on residues with pLDDT < 70")
    ap.add_argument("--verify-e3", action="store_true", help="Run an exact O(3) reflection + 93A translation invariance audit on this target")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    print(f"[1/4] Loading portable checkpoint '{args.ckpt}' on {device}...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    projectors = {
        f: {tuple(k.rsplit("_", 1)): (w.astype(np.float32), float(b)) for k, (w, b) in ckpt["ridge_projectors_fp16"][f].items()}
        for f in range(5)
    }
    gnn_models = []
    for f in range(5):
        m = SurfPLMEGNNCompactPlus(**ckpt["arch_kwargs"]).to(device)
        m.load_state_dict(ckpt["gnn_state_dicts"][f])
        m.eval()
        gnn_models.append(m)

    print(f"[2/4] Parsing isolated monomer '{args.pdb}' (chain={args.chain or 'first'})...")
    parsed = parse_monomer_structure(args.pdb, args.chain)
    seq = parsed["seq"]
    cid = parsed["chain_id"]
    print(f"      Resolved chain '{cid}' | Length: {len(seq)} residues")

    t_esm = time.time()
    print(f"[3/4] Extracting frozen single-pass {ckpt['backbone']} embeddings (Zero MSA)...")
    esm = extract_esm2_embeddings(seq, ckpt["backbone"], device)
    print(f"      ESM-2 encoding completed in {time.time() - t_esm:.2f}s")

    t_geo = time.time()
    print("[4/4] Running 5-fold SurfPLM-EGNN-Compact+ (20,172 trainable geometric params)...")
    probs, logits = run_5fold_inference(
        parsed["ca"], parsed["sc"], parsed["cb"], parsed["all_heavy"],
        seq, esm, ckpt, gnn_models, projectors, device
    )
    print(f"      Geometric graph + 5-fold GNN completed in {1000*(time.time() - t_geo):.1f} ms")

    if args.verify_e3:
        rng = np.random.default_rng(2026)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) > 0:
            Q[:, 0] *= -1.0  # Strict improper O(3) reflection (det Q = -1)
        shift = np.array([72.5, -48.1, 33.9], dtype=np.float64)
        _, logits_rot = run_5fold_inference(
            parsed["ca"].astype(np.float64) @ Q.T + shift,
            parsed["sc"].astype(np.float64) @ Q.T + shift,
            parsed["cb"].astype(np.float64) @ Q.T + shift,
            parsed["all_heavy"].astype(np.float64) @ Q.T + shift,
            seq, esm, ckpt, gnn_models, projectors, device
        )
        max_dz = float(np.max(np.abs(logits - logits_rot)))
        print(f"      [E(3) INVARIANCE AUDIT] det(Q)=-1 reflection + 93A shift -> max |delta logit| = {max_dz:.2e} ({'PASS' if max_dz < 1e-5 else 'WARN'})")

    stem = os.path.splitext(os.path.basename(args.pdb))[0]
    csv_path = os.path.join(args.out, f"{stem}_chain{cid}_predictions.csv")
    pdb_out = os.path.join(args.out, f"{stem}_chain{cid}_surfplm.pdb")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        hdr = ["index", "resseq", "icode", "resname", "aa", "interface_prob", f"is_interface_t{args.threshold:.2f}"]
        if args.is_alphafold:
            hdr += ["plddt", "af2_reliability_flag"]
        w.writerow(hdr)
        for idx, ((resseq, icode, rname, aa), p, bf) in enumerate(zip(parsed["residues_meta"], probs, parsed["bfac"]), start=1):
            row = [idx, resseq, icode, rname, aa, f"{p:.5f}", int(p >= args.threshold)]
            if args.is_alphafold:
                flag = "HIGH" if bf >= 90 else ("CONFIDENT" if bf >= 70 else "LOW_PLDDT_CAUTION")
                row += [f"{bf:.2f}", flag]
            w.writerow(row)

    write_bfactor_pdb(parsed["structure"], cid, parsed["residues_meta"], probs, pdb_out)
    n_pos = int(np.sum(probs >= args.threshold))
    print(f"\nDONE in {time.time() - t0:.2f}s | Predicted interface residues (p >= {args.threshold:.2f}): {n_pos}/{len(seq)} ({100*n_pos/len(seq):.1f}%)")
    if args.is_alphafold:
        n_lo = int(np.sum(parsed["bfac"] < 70.0))
        print(f"AlphaFold2 pLDDT check: mean={parsed['bfac'].mean():.1f} | flexible residues (pLDDT < 70): {n_lo}/{len(seq)}")
    print(f"  CSV table : {csv_path}")
    print(f"  PyMOL PDB : {pdb_out}  (PyMOL tip: spectrum b, blue_white_red, minimum=5, maximum=75)")


if __name__ == "__main__":
    main()
