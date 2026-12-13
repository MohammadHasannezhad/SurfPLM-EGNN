"""
Step 11: Comprehensive Reviewer-Proof Validation Audit for SurfPLM-EGNN-Compact+
================================================================================
Runs in ~2-3 minutes on CPU using existing cached splits, cross-fitted 55D features,
and saved predictions in D:\QSurfPLM_650M (ZERO retraining required!).

Performs 4 critical analyses requested by strict peer review:
  1. Exact Paired Bound vs. Apo Robustness on the Matched 31 Proteins (Test_60 <-> UBtest_31)
  2. Sequence Identity & Family-Generalization Audit (Train_335 vs. all 406 test chains + cross-fold)
  3. Comprehensive Probability Calibration Suite (ECE-10/15 + Cluster CI, Brier, BSS, NLL, Slope/Intercept, Per-Protein)
  4. Multi-Scale Gaussian Pooling & Progressive Feature-Block Ablation (0, 9, 16, 24 A, Joint, Sem28, Geo27)

Output:
  - D:\QSurfPLM_650M\step11_reviewer_audit_results.json
  - Concise summary printed to stdout (paste back for manuscript v7 integration)
"""

import os
import sys
import json
import time
import math
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy import stats
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from Bio.Align import PairwiseAligner

warnings.filterwarnings("ignore")

# ==============================================================================
# Configuration (auto-detects D:\QSurfPLM_650M or current working directory)
# ==============================================================================
BASE_DIR = r"D:\QSurfPLM_650M" if os.path.isdir(r"D:\QSurfPLM_650M") else os.getcwd()
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
PREDS_PATH = os.path.join(BASE_DIR, "step9b_esm650m_predictions.pt")
X55_PATH   = os.path.join(BASE_DIR, "step9b_crossfit_x55.pt")
OUT_JSON   = os.path.join(BASE_DIR, "step11_reviewer_audit_results.json")

SPLIT_FILES = {
    "Train_335": os.path.join(SPLITS_DIR, "Train_335_esm650m.pt"),
    "Test_60":   os.path.join(SPLITS_DIR, "Test_60_esm650m.pt"),
    "UBtest_31": os.path.join(SPLITS_DIR, "UBtest_31_esm650m.pt"),
    "Test_315":  os.path.join(SPLITS_DIR, "Test_315_esm650m.pt"),
}


# ==============================================================================
# Helper Utilities
# ==============================================================================
def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float64)


def load_lightweight_splits():
    """Loads chain metadata (id, pdb_id, chain_id, seq, labels) while stripping 1280D ESM tensors."""
    splits = {}
    for name, path in SPLIT_FILES.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing split cache: {path}")
        raw = torch.load(path, map_location="cpu", weights_only=False)
        recs = raw if isinstance(raw, list) else raw.get(name, raw.get("records", raw))
        light = []
        for r in recs:
            lbl = to_np(r["labels"]).astype(np.int64)
            light.append({
                "id": str(r.get("id", f"{r.get('pdb_id','')}{r.get('chain_id','')}")),
                "pdb_id": str(r.get("pdb_id", str(r.get("id", ""))[:4])).upper(),
                "chain_id": str(r.get("chain_id", str(r.get("id", ""))[4:])),
                "seq": str(r["seq"]).upper(),
                "labels": lbl,
            })
        splits[name] = light
        del raw
    return splits


def make_pdb_grouped_folds(train_recs, n_folds=5):
    """Reproduces the exact deterministic PDB-grouped greedy-balanced 5-fold split from Step 9B."""
    groups = {}
    for idx, r in enumerate(train_recs):
        groups.setdefault(r["pdb_id"], []).append(idx)
    sorted_groups = sorted(
        groups.items(),
        key=lambda kv: (-sum(len(train_recs[i]["labels"]) for i in kv[1]), kv[0])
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


def split_flat_by_lengths(arr_1d, lengths):
    out = []
    pos = 0
    for L in lengths:
        out.append(arr_1d[pos:pos + L].astype(np.float64))
        pos += L
    assert pos == len(arr_1d), f"Length mismatch: consumed {pos} vs {len(arr_1d)}"
    return out


def normalize_prob_list(val, recs):
    """Converts either a flat concatenated array or a list of per-chain arrays into list[np.ndarray]."""
    lengths = [len(r["labels"]) for r in recs]
    tot_len = sum(lengths)
    if isinstance(val, (list, tuple)) and len(val) == len(recs):
        out = [to_np(v).reshape(-1).astype(np.float64) for v in val]
        if all(len(a) == L for a, L in zip(out, lengths)):
            return out
    arr = to_np(val).reshape(-1).astype(np.float64)
    if len(arr) == tot_len:
        return split_flat_by_lengths(arr, lengths)
    return None


def load_predictions_auto(splits):
    """Auto-discovers model keys & per-split probability arrays inside step9b_esm650m_predictions.pt."""
    raw = torch.load(PREDS_PATH, map_location="cpu", weights_only=False)
    print(f"[LOAD] step9b_esm650m_predictions.pt top keys: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")

    # Unwrap nested container if present
    container = raw
    for k in ("predictions", "preds", "models", "model_preds"):
        if isinstance(raw, dict) and k in raw and isinstance(raw[k], dict):
            container = raw[k]
            break

    split_aliases = {
        "Train_335": ["Train_335", "train_335", "oof", "OOF", "train_oof", "oof_probs", "p_oof", "train"],
        "Test_60":   ["Test_60", "test_60", "t60", "T60", "p_t60", "test60", "t60_probs"],
        "UBtest_31": ["UBtest_31", "ubtest_31", "ub31", "UB31", "p_ub31", "ub_probs"],
        "Test_315":  ["Test_315", "test_315", "t315", "T315", "p_t315", "test315", "t315_probs"],
    }

    models = {}
    for m_key, m_val in container.items():
        if not isinstance(m_val, dict):
            continue
        parsed = {}
        for sp_name, aliases in split_aliases.items():
            # First try explicit alias match
            found = None
            for al in aliases:
                if al in m_val:
                    cand = normalize_prob_list(m_val[al], splits[sp_name])
                    if cand is not None:
                        found = cand
                        break
            # Fallback: scan subkeys containing probs/preds matching total length
            if found is None:
                for sk, sv in m_val.items():
                    if any(tag in sk.lower() for tag in ("y", "label", "true", "thr", "tau", "id")):
                        continue
                    try:
                        cand = normalize_prob_list(sv, splits[sp_name])
                        if cand is not None:
                            found = cand
                            break
                    except Exception:
                        continue
            if found is not None:
                parsed[sp_name] = found
        if "Test_60" in parsed and "Test_315" in parsed:
            models[m_key] = parsed

    # Identify canonical roles
    def find_model(patterns):
        for pat in patterns:
            for mk in models:
                if pat.lower() in mk.lower():
                    return mk
        return None

    role_map = {
        "linear":  find_model(["Bottleneck Linear", "Linear (56p)", "1. Bottleneck"]),
        "no3d":    find_model(["No-3D-Geo", "No-3D", "2. Compact+"]),
        "d28":     find_model(["d=28", "3. SurfPLM"]),
        "d36":     find_model(["d=36", "4. SurfPLM"]),
        "ens":     find_model(["Ens", "5. SurfPLM", "3+4"]),
    }

    # Build 0.5/0.5 ensemble on the fly if not explicitly saved
    if role_map["ens"] is None and role_map["d28"] and role_map["d36"]:
        ens_name = "5. SurfPLM-EGNN-Compact+ Ens (3+4, 52K)"
        models[ens_name] = {}
        for sp in ("Train_335", "Test_60", "UBtest_31", "Test_315"):
            if sp in models[role_map["d28"]] and sp in models[role_map["d36"]]:
                models[ens_name][sp] = [
                    0.5 * (a + b)
                    for a, b in zip(models[role_map["d28"]][sp], models[role_map["d36"]][sp])
                ]
        role_map["ens"] = ens_name

    print(f"[LOAD] Discovered {len(models)} models -> role mapping:")
    for rk, mk in role_map.items():
        if mk is not None:
            sp_avail = sorted(models[mk].keys())
            p60 = np.concatenate(models[mk]["Test_60"])
            y60 = np.concatenate([r["labels"] for r in splits["Test_60"]])
            print(f"   {rk:<7} -> {mk:<45} | Test_60 AUROC={100*roc_auc_score(y60, p60):.2f}% | splits={sp_avail}")
    return models, role_map


def safe_wilcoxon(a, b):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(np.abs(diff) < 1e-12):
        return 0.0, 1.0
    stat, p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(stat), float(p)


def bootstrap_mean_ci(vals, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def per_protein_aucs(recs, probs_list):
    aucs, prs = [], []
    for r, p in zip(recs, probs_list):
        y = r["labels"]
        if len(np.unique(y)) == 2:
            aucs.append(100.0 * roc_auc_score(y, p))
            prs.append(100.0 * average_precision_score(y, p))
        else:
            aucs.append(np.nan)
            prs.append(np.nan)
    return np.asarray(aucs), np.asarray(prs)


# ==============================================================================
# AUDIT 1: Exact Paired Bound vs. Apo Analysis (Matched 31 Proteins)
# ==============================================================================
def run_audit1_bound_vs_apo(splits, models, role_map):
    print("\n" + "=" * 110)
    print("AUDIT 1: EXACT PAIRED BOUND vs. APO ANALYSIS ON THE MATCHED 31 PROTEINS (Test_60 <-> UBtest_31)")
    print("=" * 110)

    t60 = splits["Test_60"]
    ub31 = splits["UBtest_31"]

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    matched_pairs = []
    used_t60 = set()
    for u_idx, u_rec in enumerate(ub31):
        best_j, best_pid, best_aln = -1, -1.0, None
        for b_idx, b_rec in enumerate(t60):
            aln = aligner.align(u_rec["seq"], b_rec["seq"])[0]
            matches = 0
            for (u0, u1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
                for d in range(min(u1 - u0, b1 - b0)):
                    if u_rec["seq"][u0 + d] == b_rec["seq"][b0 + d]:
                        matches += 1
            pid = 100.0 * matches / min(len(u_rec["seq"]), len(b_rec["seq"]))
            if pid > best_pid:
                best_pid = pid
                best_j = b_idx
                best_aln = aln
        used_t60.add(best_j)
        matched_pairs.append((u_idx, best_j, best_pid, best_aln))

    pids = [x[2] for x in matched_pairs]
    print(f"  Matched {len(matched_pairs)}/31 UBtest_31 chains to {len(used_t60)} unique Test_60 bound chains.")
    print(f"  Pair Sequence Identity: min={min(pids):.2f}% | median={np.median(pids):.2f}% | max={max(pids):.2f}%")

    # Check residue-level alignment & label concordance
    aligned_b_y, aligned_u_y = [], []
    aligned_maps = []
    for u_idx, b_idx, pid, aln in matched_pairs:
        u_pos, b_pos = [], []
        for (u0, u1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
            for d in range(min(u1 - u0, b1 - b0)):
                u_pos.append(u0 + d)
                b_pos.append(b0 + d)
        u_pos = np.asarray(u_pos, dtype=np.int64)
        b_pos = np.asarray(b_pos, dtype=np.int64)
        aligned_maps.append((u_idx, b_idx, u_pos, b_pos))
        aligned_u_y.append(ub31[u_idx]["labels"][u_pos])
        aligned_b_y.append(t60[b_idx]["labels"][b_pos])

    y_b_all31 = np.concatenate([t60[b_idx]["labels"] for _, b_idx, _, _ in matched_pairs])
    y_u_all31 = np.concatenate([ub31[u_idx]["labels"] for u_idx, _, _, _ in matched_pairs])
    y_b_aln = np.concatenate(aligned_b_y)
    y_u_aln = np.concatenate(aligned_u_y)
    label_agree = 100.0 * np.mean(y_b_aln == y_u_aln)
    print(f"  Matched 31 Bound Chains : {len(y_b_all31)} res | Interface prevalence = {100*y_b_all31.mean():.2f}%")
    print(f"  Matched 31 Apo Chains   : {len(y_u_all31)} res | Interface prevalence = {100*y_u_all31.mean():.2f}%")
    print(f"  Aligned Residues        : {len(y_b_aln)} pairs | Exact Bound-Apo label agreement = {label_agree:.2f}%")

    out = {
        "n_pairs": len(matched_pairs),
        "n_unique_bound_matches": len(used_t60),
        "pair_seq_id_min": float(min(pids)),
        "pair_seq_id_median": float(np.median(pids)),
        "pair_seq_id_max": float(max(pids)),
        "bound31_n_res": int(len(y_b_all31)),
        "bound31_pos_rate": float(100.0 * y_b_all31.mean()),
        "apo31_n_res": int(len(y_u_all31)),
        "apo31_pos_rate": float(100.0 * y_u_all31.mean()),
        "aligned_n_res": int(len(y_b_aln)),
        "aligned_label_agreement_pct": float(label_agree),
        "models": {},
    }

    print("\n  Model Comparison on the EXACT SAME 31 Proteins (Bound-31 vs. Unbound Apo-31):")
    hdr = f"  {'Model':<32} | {'B31 Pool AUC/PR':>15} | {'Apo31 Pool AUC/PR':>17} | {'Paired dAUC [95% CI]':>24} | {'Wilcox p':>8} | {'Res r / rho':>13} | {'|dp|':>6}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for role in ("linear", "no3d", "d28", "ens"):
        mk = role_map.get(role)
        if mk is None or "UBtest_31" not in models[mk]:
            continue
        p_t60 = models[mk]["Test_60"]
        p_ub31 = models[mk]["UBtest_31"]

        # Pooled metrics on matched 31 bound vs matched 31 apo
        pb_pool = np.concatenate([p_t60[b_idx] for _, b_idx, _, _ in matched_pairs])
        pu_pool = np.concatenate([p_ub31[u_idx] for u_idx, _, _, _ in matched_pairs])
        b_auc = 100.0 * roc_auc_score(y_b_all31, pb_pool)
        b_pr  = 100.0 * average_precision_score(y_b_all31, pb_pool)
        u_auc = 100.0 * roc_auc_score(y_u_all31, pu_pool)
        u_pr  = 100.0 * average_precision_score(y_u_all31, pu_pool)
        b_mcc = float(matthews_corrcoef(y_b_all31, (pb_pool >= 0.28).astype(int)))
        u_mcc = float(matthews_corrcoef(y_u_all31, (pu_pool >= 0.28).astype(int)))

        # Per-protein paired metrics on matched 31
        pp_b_auc, pp_u_auc, pp_b_pr, pp_u_pr = [], [], [], []
        pb_aln_list, pu_aln_list = [], []
        for u_idx, b_idx, u_pos, b_pos in aligned_maps:
            yb = t60[b_idx]["labels"]
            yu = ub31[u_idx]["labels"]
            pb = p_t60[b_idx]
            pu = p_ub31[u_idx]
            if len(np.unique(yb)) == 2 and len(np.unique(yu)) == 2:
                pp_b_auc.append(100.0 * roc_auc_score(yb, pb))
                pp_u_auc.append(100.0 * roc_auc_score(yu, pu))
                pp_b_pr.append(100.0 * average_precision_score(yb, pb))
                pp_u_pr.append(100.0 * average_precision_score(yu, pu))
            pb_aln_list.append(pb[b_pos])
            pu_aln_list.append(pu[u_pos])

        pp_b_auc = np.asarray(pp_b_auc)
        pp_u_auc = np.asarray(pp_u_auc)
        diff_auc = pp_u_auc - pp_b_auc
        dm, dlo, dhi = bootstrap_mean_ci(diff_auc, n_boot=2000, seed=42)
        _, p_wilc = safe_wilcoxon(pp_u_auc, pp_b_auc)

        diff_pr = np.asarray(pp_u_pr) - np.asarray(pp_b_pr)
        dm_pr, dlo_pr, dhi_pr = bootstrap_mean_ci(diff_pr, n_boot=2000, seed=42)
        _, p_wilc_pr = safe_wilcoxon(pp_u_pr, pp_b_pr)

        pb_aln = np.concatenate(pb_aln_list)
        pu_aln = np.concatenate(pu_aln_list)
        r_pear = float(stats.pearsonr(pb_aln, pu_aln)[0])
        r_spear = float(stats.spearmanr(pb_aln, pu_aln)[0])
        mae_p = float(np.mean(np.abs(pb_aln - pu_aln)))

        short_nm = mk[:32]
        print(
            f"  {short_nm:<32} | {b_auc:6.2f}%/{b_pr:5.2f}%  | {u_auc:6.2f}%/{u_pr:5.2f}%    | "
            f"{dm:+5.2f}% [{dlo:+5.2f},{dhi:+5.2f}] | {p_wilc:8.4f} | {r_pear:5.3f} / {r_spear:5.3f} | {mae_p:6.4f}"
        )

        out["models"][role] = {
            "name": mk,
            "bound31_pooled_auroc": b_auc,
            "bound31_pooled_auprc": b_pr,
            "bound31_mcc_028": b_mcc,
            "apo31_pooled_auroc": u_auc,
            "apo31_pooled_auprc": u_pr,
            "apo31_mcc_028": u_mcc,
            "bound31_mean_per_prot_auroc": float(pp_b_auc.mean()),
            "apo31_mean_per_prot_auroc": float(pp_u_auc.mean()),
            "paired_delta_auroc_apo_minus_bound": dm,
            "paired_delta_auroc_ci95": [dlo, dhi],
            "paired_wilcoxon_p_auroc": p_wilc,
            "apo_gt_bound_count": int(np.sum(diff_auc > 0)),
            "n_valid_pairs": int(len(diff_auc)),
            "paired_delta_auprc_apo_minus_bound": dm_pr,
            "paired_delta_auprc_ci95": [dlo_pr, dhi_pr],
            "paired_wilcoxon_p_auprc": p_wilc_pr,
            "aligned_prob_pearson_r": r_pear,
            "aligned_prob_spearman_rho": r_spear,
            "aligned_prob_mae": mae_p,
        }

    return out


# ==============================================================================
# AUDIT 2: Sequence Identity & Family-Separation Generalization Audit
# ==============================================================================
def compute_max_seq_identity_matrix(query_seqs, ref_seqs, exclude_same_group=None, query_groups=None, ref_groups=None, top_k=45):
    """
    Computes exact maximum global sequence identity of each query chain against ref_seqs.
    Uses 2-mer + 3-mer + AA-composition prefilter -> exact Bio.Align.PairwiseAligner global
    alignment on top_k candidates (or ALL refs when len(ref_seqs) <= top_k).
    Returns two arrays:
      - max_pid_min: exact_matches / min(L_q, L_r) * 100  (conservative upper bound)
      - max_pid_aln: exact_matches / alignment_len * 100  (standard global identity)
    """
    aa_idx = {a: i for i, a in enumerate("ACDEFGHIKLMNPQRSTVWY")}

    def seq_sig(s):
        k2 = set(s[i:i+2] for i in range(max(0, len(s) - 1)))
        k3 = set(s[i:i+3] for i in range(max(0, len(s) - 2)))
        comp = np.zeros(20, dtype=np.float32)
        for ch in s:
            if ch in aa_idx:
                comp[aa_idx[ch]] += 1.0
        comp /= (np.linalg.norm(comp) + 1e-8)
        return k2, k3, comp

    ref_sigs = [seq_sig(s) for s in ref_seqs]
    ref_comp = np.stack([x[2] for x in ref_sigs], axis=0)  # [N_ref, 20]

    def process_one(q_idx):
        qs = query_seqs[q_idx]
        qk2, qk3, qcomp = seq_sig(qs)
        cos_sim = ref_comp @ qcomp

        # Rank candidates by combined 3-mer overlap + 2-mer Jaccard + AA composition
        cand_scores = []
        qg = query_groups[q_idx] if query_groups is not None else None
        for r_idx, (rk2, rk3, _) in enumerate(ref_sigs):
            if exclude_same_group and ref_groups[r_idx] == qg:
                continue
            ov3 = len(qk3 & rk3) / max(1, min(len(qk3), len(rk3)))
            ov2 = len(qk2 & rk2) / max(1, len(qk2 | rk2))
            sc = 3.0 * ov3 + 1.5 * ov2 + 0.5 * float(cos_sim[r_idx])
            cand_scores.append((sc, r_idx))

        cand_scores.sort(reverse=True)
        top_refs = [r_idx for _, r_idx in cand_scores[:top_k]]

        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5

        best_min = 0.0
        best_aln = 0.0
        best_ref = -1
        for r_idx in top_refs:
            rs = ref_seqs[r_idx]
            aln = aligner.align(qs, rs)[0]
            matches = 0
            for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
                for d in range(min(a1 - a0, b1 - b0)):
                    if qs[a0 + d] == rs[b0 + d]:
                        matches += 1
            pid_min = 100.0 * matches / max(1, min(len(qs), len(rs)))
            aln_len = aln.shape[1]
            pid_aln = 100.0 * matches / max(1, aln_len)
            if pid_min > best_min:
                best_min = pid_min
                best_ref = r_idx
            if pid_aln > best_aln:
                best_aln = pid_aln
        return best_min, best_aln, best_ref

    max_workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        res = list(ex.map(process_one, range(len(query_seqs))))

    pid_min = np.array([x[0] for x in res], dtype=np.float64)
    pid_aln = np.array([x[1] for x in res], dtype=np.float64)
    return pid_min, pid_aln


def run_audit2_seq_identity(splits, models, role_map):
    print("\n" + "=" * 110)
    print("AUDIT 2: SEQUENCE IDENTITY & FAMILY-GENERALIZATION AUDIT (Train_335 vs. 406 Test Chains + Cross-Fold)")
    print("=" * 110)
    t0 = time.time()

    tr_recs = splits["Train_335"]
    tr_seqs = [r["seq"] for r in tr_recs]
    fold_of_chain, fold_counts = make_pdb_grouped_folds(tr_recs, n_folds=5)
    print(f"  Verified Train_335 PDB-grouped 5-fold counts: {fold_counts}")

    out = {"splits": {}, "pooled_bound_strata": {}, "train_cross_fold": {}}
    d28_key = role_map["d28"]
    no3d_key = role_map["no3d"]
    lin_key = role_map["linear"]

    # 1. Test splits vs Train_335
    all_bound_recs = []
    all_bound_pids_min = []
    all_bound_pids_aln = []
    all_bound_p_d28, all_bound_p_no3d, all_bound_p_lin = [], [], []

    for sp_name in ("Test_60", "UBtest_31", "Test_315"):
        recs = splits[sp_name]
        q_seqs = [r["seq"] for r in recs]
        pid_min, pid_aln = compute_max_seq_identity_matrix(q_seqs, tr_seqs, top_k=50)

        p_d28 = models[d28_key][sp_name]
        aucs_d28, _ = per_protein_aucs(recs, p_d28)
        valid = ~np.isnan(aucs_d28)
        rho_min, p_rho_min = stats.spearmanr(pid_min[valid], aucs_d28[valid])
        rho_aln, p_rho_aln = stats.spearmanr(pid_aln[valid], aucs_d28[valid])

        n_lt20 = int(np.sum(pid_aln < 20.0))
        n_lt25 = int(np.sum(pid_aln < 25.0))
        n_lt30 = int(np.sum(pid_aln < 30.0))
        n_ge30 = int(np.sum(pid_aln >= 30.0))

        # Strictly low-homology (<25% global identity) pooled metrics
        idx_lo = np.where(pid_aln < 25.0)[0]
        if len(idx_lo) > 0:
            y_lo = np.concatenate([recs[i]["labels"] for i in idx_lo])
            p_lo = np.concatenate([p_d28[i] for i in idx_lo])
            lo_auc = 100.0 * roc_auc_score(y_lo, p_lo)
            lo_pr  = 100.0 * average_precision_score(y_lo, p_lo)
        else:
            lo_auc = lo_pr = float("nan")

        print(
            f"  [{sp_name:<9} vs Train_335] Global PID_aln: med={np.median(pid_aln):4.1f}% p95={np.percentile(pid_aln,95):4.1f}% max={pid_aln.max():4.1f}% "
            f"| <25%: {n_lt25}/{len(recs)} (AUROC={lo_auc:.2f}%, AUPRC={lo_pr:.2f}%) | >=30%: {n_ge30} "
            f"| Corr(PID,AUC) rho={rho_aln:+.3f} (p={p_rho_aln:.3f})"
        )

        out["splits"][sp_name] = {
            "n_chains": len(recs),
            "pid_aln_median": float(np.median(pid_aln)),
            "pid_aln_p95": float(np.percentile(pid_aln, 95)),
            "pid_aln_max": float(pid_aln.max()),
            "pid_min_median": float(np.median(pid_min)),
            "pid_min_p95": float(np.percentile(pid_min, 95)),
            "pid_min_max": float(pid_min.max()),
            "count_aln_lt20": n_lt20,
            "count_aln_lt25": n_lt25,
            "count_aln_lt30": n_lt30,
            "count_aln_ge30": n_ge30,
            "strict_lt25_auroc": lo_auc,
            "strict_lt25_auprc": lo_pr,
            "spearman_pid_aln_vs_auroc": float(rho_aln),
            "spearman_pid_aln_p": float(p_rho_aln),
            "spearman_pid_min_vs_auroc": float(rho_min),
            "spearman_pid_min_p": float(p_rho_min),
        }

        if sp_name in ("Test_60", "Test_315"):
            all_bound_recs.extend(recs)
            all_bound_pids_min.append(pid_min)
            all_bound_pids_aln.append(pid_aln)
            all_bound_p_d28.extend(p_d28)
            all_bound_p_no3d.extend(models[no3d_key][sp_name])
            all_bound_p_lin.extend(models[lin_key][sp_name])

    # 2. Stratified performance across sequence-identity bins on pooled 375 bound chains
    bp_aln = np.concatenate(all_bound_pids_aln)
    bp_min = np.concatenate(all_bound_pids_min)
    aucs_375, _ = per_protein_aucs(all_bound_recs, all_bound_p_d28)
    valid_375 = ~np.isnan(aucs_375)
    rho_375, p_375 = stats.spearmanr(bp_aln[valid_375], aucs_375[valid_375])
    print(f"\n  Pooled Bound Test (N=375, Test_60 + Test_315): Spearman(max_PID_aln, AUROC) = {rho_375:+.4f} (p={p_375:.4f})")

    bins = [
        ("<18% (Zero-Homolog)",      bp_aln < 18.0),
        ("18-22% (Twilight Zone)",   (bp_aln >= 18.0) & (bp_aln < 22.0)),
        ("22-26% (Low Identity)",    (bp_aln >= 22.0) & (bp_aln < 26.0)),
        (">=26% (Borderline)",       bp_aln >= 26.0),
        ("Strict <25% (All Unseen)", bp_aln < 25.0),
        ("Strict <30% (All Unseen)", bp_aln < 30.0),
    ]
    print(f"  {'Seq-ID Stratum (Global PID_aln)':<28} | {'Chains':>6} | {'Res':>7} | {'Compact+ AUC/PR':>16} | {'No-3D AUC/PR':>14} | {'Linear AUC/PR':>14}")
    print("  " + "-" * 98)
    for b_name, mask in bins:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue
        yy = np.concatenate([all_bound_recs[i]["labels"] for i in idxs])
        p1 = np.concatenate([all_bound_p_d28[i] for i in idxs])
        p2 = np.concatenate([all_bound_p_no3d[i] for i in idxs])
        p3 = np.concatenate([all_bound_p_lin[i] for i in idxs])
        a1, pr1 = 100 * roc_auc_score(yy, p1), 100 * average_precision_score(yy, p1)
        a2, pr2 = 100 * roc_auc_score(yy, p2), 100 * average_precision_score(yy, p2)
        a3, pr3 = 100 * roc_auc_score(yy, p3), 100 * average_precision_score(yy, p3)
        print(f"  {b_name:<28} | {len(idxs):6d} | {len(yy):7d} | {a1:6.2f}% / {pr1:5.2f}% | {a2:5.2f}% / {pr2:5.2f}% | {a3:5.2f}% / {pr3:5.2f}%")
        out["pooled_bound_strata"][b_name] = {
            "n_chains": int(len(idxs)),
            "n_res": int(len(yy)),
            "d28_auroc": a1, "d28_auprc": pr1,
            "no3d_auroc": a2, "no3d_auprc": pr2,
            "linear_auroc": a3, "linear_auprc": pr3,
        }
    out["pooled_375_spearman_rho"] = float(rho_375)
    out["pooled_375_spearman_p"] = float(p_375)

    # 3. Cross-fold sequence identity audit inside Train_335
    tr_cf_min, tr_cf_aln = compute_max_seq_identity_matrix(
        tr_seqs, tr_seqs,
        exclude_same_group=True, query_groups=fold_of_chain, ref_groups=fold_of_chain, top_k=45
    )
    n_tr_ge30 = int(np.sum(tr_cf_aln >= 30.0))
    n_tr_lt25 = int(np.sum(tr_cf_aln < 25.0))
    print(
        f"\n  [Train_335 Cross-Fold Audit] PID_aln across different PDB-grouped folds: "
        f"med={np.median(tr_cf_aln):.1f}% | p95={np.percentile(tr_cf_aln,95):.1f}% | max={tr_cf_aln.max():.1f}% | "
        f"<25%: {n_tr_lt25}/335 | >=30%: {n_tr_ge30}/335"
    )
    out["train_cross_fold"] = {
        "pid_aln_median": float(np.median(tr_cf_aln)),
        "pid_aln_p95": float(np.percentile(tr_cf_aln, 95)),
        "pid_aln_max": float(tr_cf_aln.max()),
        "count_lt25": n_tr_lt25,
        "count_ge30": n_tr_ge30,
    }
    if "Train_335" in models[d28_key]:
        p_oof = models[d28_key]["Train_335"]
        idx_tr_lo = np.where(tr_cf_aln < 25.0)[0]
        y_lo = np.concatenate([tr_recs[i]["labels"] for i in idx_tr_lo])
        p_lo = np.concatenate([p_oof[i] for i in idx_tr_lo])
        oof_lo_auc = 100.0 * roc_auc_score(y_lo, p_lo)
        oof_lo_pr  = 100.0 * average_precision_score(y_lo, p_lo)
        print(f"  [Train_335 OOF strictly on <25% cross-fold chains ({len(idx_tr_lo)}/335)] AUROC={oof_lo_auc:.2f}% | AUPRC={oof_lo_pr:.2f}%")
        out["train_cross_fold"]["oof_strict_lt25_auroc"] = oof_lo_auc
        out["train_cross_fold"]["oof_strict_lt25_auprc"] = oof_lo_pr

    print(f"  [Audit 2 elapsed: {time.time() - t0:.1f}s]")
    return out


# ==============================================================================
# AUDIT 3: Comprehensive Probability Calibration Suite
# ==============================================================================
def compute_ece(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_calibration_slope_intercept(y_true, y_prob):
    p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    z = logit(p_clip).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500)
    lr.fit(z, y_true.astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def cluster_bootstrap_ece_ci(y_list, p_list, n_bins=10, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_prot = len(y_list)
    # Pre-aggregate per-protein bin statistics for instant exact cluster bootstrap!
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    cnts = np.zeros((n_prot, n_bins), dtype=np.float64)
    sum_y = np.zeros((n_prot, n_bins), dtype=np.float64)
    sum_p = np.zeros((n_prot, n_bins), dtype=np.float64)
    for i, (y, p) in enumerate(zip(y_list, p_list)):
        idx_b = np.clip(np.digitize(p, bin_edges[1:-1], right=False), 0, n_bins - 1)
        for b in range(n_bins):
            m = (idx_b == b)
            c = int(np.sum(m))
            if c > 0:
                cnts[i, b] = c
                sum_y[i, b] = float(y[m].sum())
                sum_p[i, b] = float(p[m].sum())

    eces = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        samp = rng.integers(0, n_prot, size=n_prot)
        c_b = cnts[samp].sum(axis=0)
        sy_b = sum_y[samp].sum(axis=0)
        sp_b = sum_p[samp].sum(axis=0)
        tot = c_b.sum()
        eces[k] = float(np.sum(np.abs(sy_b - sp_b)) / max(1.0, tot))
    return float(np.percentile(eces, 2.5)), float(np.percentile(eces, 97.5))


def run_audit3_calibration(splits, models, role_map):
    print("\n" + "=" * 110)
    print("AUDIT 3: COMPREHENSIVE PROBABILITY CALIBRATION SUITE (ECE-10/15 + Cluster CI, Brier, BSS, NLL, Slope/Int)")
    print("=" * 110)

    eval_sets = {
        "Test_60": splits["Test_60"],
        "UBtest_31": splits["UBtest_31"],
        "Test_315": splits["Test_315"],
        "Pooled_Bound_375": splits["Test_60"] + splits["Test_315"],
    }

    out = {}
    hdr = f"  {'Dataset':<17} | {'Model':<11} | {'ECE10 [Cluster 95% CI]':>23} | {'ECE15':>6} | {'Brier':>6} | {'BSS':>6} | {'NLL':>6} | {'Slope':>5} | {'Int':>6} | {'Med ppECE5':>10}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for ds_name, recs in eval_sets.items():
        out[ds_name] = {}
        y_list = [r["labels"] for r in recs]
        y_all = np.concatenate(y_list)
        base_rate = float(y_all.mean())
        brier_clim = base_rate * (1.0 - base_rate)

        for role in ("linear", "no3d", "d28", "ens"):
            mk = role_map.get(role)
            if mk is None:
                continue
            if ds_name == "Pooled_Bound_375":
                p_list = models[mk]["Test_60"] + models[mk]["Test_315"]
            else:
                if ds_name not in models[mk]:
                    continue
                p_list = models[mk][ds_name]

            p_all = np.concatenate(p_list)
            ece10 = compute_ece(y_all, p_all, n_bins=10)
            ece15 = compute_ece(y_all, p_all, n_bins=15)
            ci_lo, ci_hi = cluster_bootstrap_ece_ci(y_list, p_list, n_bins=10, n_boot=2000, seed=42)
            brier = float(brier_score_loss(y_all, p_all))
            bss = float(1.0 - brier / brier_clim)
            nll = float(log_loss(y_all, np.clip(p_all, 1e-7, 1.0 - 1e-7)))
            slope, intercept = compute_calibration_slope_intercept(y_all, p_all)

            # Per-protein 5-bin ECE & Brier
            pp_ece5 = [compute_ece(y, p, n_bins=5) for y, p in zip(y_list, p_list)]
            pp_brier = [float(brier_score_loss(y, p)) for y, p in zip(y_list, p_list)]

            print(
                f"  {ds_name:<17} | {role:<11} | {ece10:6.4f} [{ci_lo:6.4f},{ci_hi:6.4f}] | "
                f"{ece15:6.4f} | {brier:6.4f} | {bss:6.3f} | {nll:6.4f} | {slope:5.3f} | {intercept:+6.3f} | "
                f"{np.median(pp_ece5):10.4f}"
            )
            out[ds_name][role] = {
                "ece10": ece10,
                "ece10_cluster_ci95": [ci_lo, ci_hi],
                "ece15": ece15,
                "brier": brier,
                "brier_skill_score": bss,
                "nll": nll,
                "cal_slope": slope,
                "cal_intercept": intercept,
                "per_protein_ece5_median": float(np.median(pp_ece5)),
                "per_protein_ece5_iqr": [float(np.percentile(pp_ece5, 25)), float(np.percentile(pp_ece5, 75))],
                "per_protein_brier_median": float(np.median(pp_brier)),
            }

    return out


# ==============================================================================
# AUDIT 4: Multi-Scale Gaussian Pooling & Feature-Block Ablation
# ==============================================================================
def extract_x55_split_matrices(x55_obj, splits):
    """
    Auto-discovers how step9b_crossfit_x55.pt stores the 55D features across splits and folds.
    Returns dict: split_name -> np.ndarray [N_res, 55] (OOF for Train_335; 5-fold mean for test splits).
    """
    print(f"  [X55] Top-level keys in step9b_crossfit_x55.pt: {list(x55_obj.keys()) if isinstance(x55_obj, dict) else type(x55_obj)}")
    out_mats = {}

    # Case A: standard fold-indexed structure e.g. 'train_oof' or 'folds' list of 5 dicts
    # Let's inspect all keys and shapes safely
    def get_total_and_dim(obj):
        if isinstance(obj, torch.Tensor):
            return obj.shape
        if isinstance(obj, np.ndarray):
            return obj.shape
        if isinstance(obj, list) and len(obj) > 0:
            first = obj[0]
            if isinstance(first, (torch.Tensor, np.ndarray)):
                if first.ndim == 2:
                    return (sum(a.shape[0] for a in obj), first.shape[1])
        return None

    for k, v in x55_obj.items():
        if isinstance(v, list) and len(v) > 0:
            if isinstance(v[0], list) and len(v[0]) > 0 and isinstance(v[0][0], (torch.Tensor, np.ndarray)):
                print(f"    key '{k}': list[{len(v)}] of list[{len(v[0])}] of {tuple(v[0][0].shape)}")
            elif isinstance(v[0], (torch.Tensor, np.ndarray)):
                print(f"    key '{k}': list[{len(v)}] of {tuple(v[0].shape)}")
            elif isinstance(v[0], dict):
                print(f"    key '{k}': list[{len(v)}] of dict keys={list(v[0].keys())}")
        elif isinstance(v, dict):
            print(f"    key '{k}': dict keys={list(v.keys())[:8]}")
        elif isinstance(v, (torch.Tensor, np.ndarray)):
            print(f"    key '{k}': tensor shape={tuple(v.shape)}")

    # Helper to concatenate list of chain tensors [L_i, 55]
    def concat_chains(lst):
        return np.concatenate([to_np(a).astype(np.float64) for a in lst], axis=0)

    # Try matching Train_335 OOF (66366 x 55) and test splits (5 folds x chains x 55, averaged across 5 folds)
    target_n = {sp: sum(len(r["labels"]) for r in splits[sp]) for sp in splits}
    fold_of_chain, _ = make_pdb_grouped_folds(splits["Train_335"], n_folds=5)

    # Pattern 1: dict with split keys ('Train_335'/'train', 'Test_60'/'t60', etc.)
    sp_hints = {
        "Train_335": ["train_oof", "oof", "train", "tr_x55", "Train_335"],
        "Test_60":   ["t60", "Test_60", "test_60", "test60"],
        "UBtest_31": ["ub31", "UBtest_31", "ubtest_31"],
        "Test_315":  ["t315", "Test_315", "test_315", "test315"],
    }

    # Check if x55_obj has 'fold_x55' or 'folds' (list of 5 dicts or tuples)
    if "folds" in x55_obj and isinstance(x55_obj["folds"], list) and len(x55_obj["folds"]) == 5:
        f0 = x55_obj["folds"][0]
        if isinstance(f0, dict):
            # Reconstruct Train_335 OOF from outer validation folds + average test splits over 5 folds
            for sp, hints in sp_hints.items():
                matched_k = next((h for h in hints if h in f0), None)
                if matched_k is None:
                    continue
                if sp == "Train_335":
                    # Check if each fold stores all 335 chains (val chains at fold_of_chain==f)
                    if len(f0[matched_k]) == len(splits["Train_335"]):
                        oof_chains = [None] * len(splits["Train_335"])
                        for f in range(5):
                            for i in range(len(splits["Train_335"])):
                                if fold_of_chain[i] == f:
                                    oof_chains[i] = to_np(x55_obj["folds"][f][matched_k][i])
                        out_mats[sp] = np.concatenate(oof_chains, axis=0)
                else:
                    fold_mats = [concat_chains(x55_obj["folds"][f][matched_k]) for f in range(5)]
                    out_mats[sp] = np.mean(fold_mats, axis=0)

    # Pattern 2: top-level keys per split (each either list[5] of list[N_chains] OR list[N_chains])
    for sp, hints in sp_hints.items():
        if sp in out_mats:
            continue
        for k, v in x55_obj.items():
            if not any(h.lower() in k.lower() for h in hints):
                continue
            if isinstance(v, list) and len(v) == 5 and isinstance(v[0], list):
                if len(v[0]) == len(splits[sp]):
                    if sp == "Train_335":
                        oof_chains = [None] * len(splits["Train_335"])
                        for f in range(5):
                            for i in range(len(splits["Train_335"])):
                                if fold_of_chain[i] == f:
                                    oof_chains[i] = to_np(v[f][i])
                        out_mats[sp] = np.concatenate(oof_chains, axis=0)
                    else:
                        out_mats[sp] = np.mean([concat_chains(v[f]) for f in range(5)], axis=0)
                    break
            elif isinstance(v, list) and len(v) == len(splits[sp]):
                mat = concat_chains(v)
                if mat.shape[0] == target_n[sp] and mat.shape[1] == 55:
                    out_mats[sp] = mat
                    break
            elif isinstance(v, (torch.Tensor, np.ndarray)) and v.ndim == 2 and v.shape[0] == target_n[sp] and v.shape[1] == 55:
                out_mats[sp] = to_np(v)
                break

    # Pattern 3: outer-fold dict like x55_obj[0]..x55_obj[4] or x55_obj["x55_tr"]
    if len(out_mats) < 4 and all(f in x55_obj for f in range(5)):
        f0 = x55_obj[0]
        if isinstance(f0, dict):
            for sp, hints in sp_hints.items():
                if sp in out_mats:
                    continue
                for sk, sv in f0.items():
                    if any(h.lower() in sk.lower() for h in hints) and isinstance(sv, list) and len(sv) == len(splits[sp]):
                        if sp == "Train_335":
                            oof_chains = [None] * len(splits["Train_335"])
                            for f in range(5):
                                for i in range(len(splits["Train_335"])):
                                    if fold_of_chain[i] == f:
                                        oof_chains[i] = to_np(x55_obj[f][sk][i])
                            out_mats[sp] = np.concatenate(oof_chains, axis=0)
                        else:
                            out_mats[sp] = np.mean([concat_chains(x55_obj[f][sk]) for f in range(5)], axis=0)
                        break

    return out_mats


def run_audit4_multiscale_ablation(splits, models, role_map):
    print("\n" + "=" * 110)
    print("AUDIT 4: MULTI-SCALE GAUSSIAN POOLING & FEATURE-BLOCK ABLATION (0, 9, 16, 24 A, Joint, Sem28, Geo27)")
    print("=" * 110)

    if not os.path.isfile(X55_PATH):
        print(f"  [WARN] '{X55_PATH}' not found; skipping Audit 4.")
        return {}

    x55_obj = torch.load(X55_PATH, map_location="cpu", weights_only=False)
    mats = extract_x55_split_matrices(x55_obj, splits)
    del x55_obj

    if not all(sp in mats for sp in ("Train_335", "Test_60", "UBtest_31", "Test_315")):
        print(f"  [WARN] Could not auto-extract all 4 x55 matrices (found: {list(mats.keys())}).")
        print("  Please paste the printed [X55] key structure above so we can map it directly.")
        return {"extracted_keys": list(mats.keys())}

    y_tr = np.concatenate([r["labels"] for r in splits["Train_335"]])
    y_60 = np.concatenate([r["labels"] for r in splits["Test_60"]])
    y_ub = np.concatenate([r["labels"] for r in splits["UBtest_31"]])
    y_315 = np.concatenate([r["labels"] for r in splits["Test_315"]])

    X_tr, X_60, X_ub, X_315 = mats["Train_335"], mats["Test_60"], mats["UBtest_31"], mats["Test_315"]

    # Standard column ordering in step9b (0..9 = 5 views x 2 modes: bal, unw)
    # Verify whether pairs (0,1), (2,3), (4,5), (6,7), (8,9) are strongly correlated (>0.95) -> confirms (bal, unw) interleaved!
    pair_corrs = [float(np.corrcoef(X_60[:, 2*i], X_60[:, 2*i+1])[0, 1]) for i in range(5)]
    offset5_corrs = [float(np.corrcoef(X_60[:, i], X_60[:, i+5])[0, 1]) for i in range(5)]
    interleaved = np.mean(pair_corrs) > np.mean(offset5_corrs)
    print(f"  [VERIFY] Column layout auto-detect: interleaved (bal,unw) mean r={np.mean(pair_corrs):.3f} vs block mean r={np.mean(offset5_corrs):.3f} -> {'INTERLEAVED' if interleaved else 'BLOCK'}")

    view_names = [
        ("esm (0 A)",         0),
        ("s8 (9 A)",          1),
        ("s15 (16 A)",        2),
        ("s24 (24 A)",        3),
        ("joint ([0,16] A)",  4),
    ]
    if interleaved:
        view_cols = {nm: [2*i, 2*i+1] for nm, i in view_names}
    else:
        view_cols = {nm: [i, i+5] for nm, i in view_names}

    out = {"individual_scales": {}, "progressive_ladder": {}}

    print("\n  A. Individual Zero-Leakage Spatial Scales (Single-Scale Ridge Score, No Graph):")
    hdr = f"  {'Spatial Scale View':<20} | {'Mode':<4} | {'OOF AUC/PR':>13} | {'T60 AUC/PR':>13} | {'UB31 AUC/PR':>13} | {'T315 AUC/PR':>13}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for nm, _ in view_names:
        c_bal, c_unw = view_cols[nm]
        for mode_nm, col in (("bal", c_bal), ("unw", c_unw)):
            r_oof = (100*roc_auc_score(y_tr, X_tr[:, col]), 100*average_precision_score(y_tr, X_tr[:, col]))
            r_60  = (100*roc_auc_score(y_60, X_60[:, col]), 100*average_precision_score(y_60, X_60[:, col]))
            r_ub  = (100*roc_auc_score(y_ub, X_ub[:, col]), 100*average_precision_score(y_ub, X_ub[:, col]))
            r_315 = (100*roc_auc_score(y_315, X_315[:, col]), 100*average_precision_score(y_315, X_315[:, col]))
            print(
                f"  {nm:<20} | {mode_nm:<4} | {r_oof[0]:5.2f}/{r_oof[1]:5.2f}   | {r_60[0]:5.2f}/{r_60[1]:5.2f}   | "
                f"{r_ub[0]:5.2f}/{r_ub[1]:5.2f}   | {r_315[0]:5.2f}/{r_315[1]:5.2f}"
            )
            out["individual_scales"][f"{nm}_{mode_nm}"] = {
                "oof": list(r_oof), "test60": list(r_60), "ub31": list(r_ub), "test315": list(r_315)
            }

    print("\n  B. Progressive Cumulative Bottleneck Ladder (L2 Logistic Fitted Strictly on Train_335 OOF):")
    c0 = view_cols["esm (0 A)"]
    c1 = view_cols["s8 (9 A)"]
    c2 = view_cols["s15 (16 A)"]
    c3 = view_cols["s24 (24 A)"]
    cj = view_cols["joint ([0,16] A)"]

    steps = [
        ("1. Scale 0 A only (2D)",                    c0),
        ("2. + Scale 9 A (4D)",                       c0 + c1),
        ("3. + Scale 16 A (6D)",                      c0 + c1 + c2),
        ("4. + Scale 24 A (8D)",                      c0 + c1 + c2 + c3),
        ("5. + Joint [0,16] A (10D)",                 c0 + c1 + c2 + c3 + cj),
        ("6. + Monomer-Rel & k=12 Patch (28D X_sem)", list(range(28))),
        ("7. Only Monomer 3D Geo (27D X_geo)",        list(range(28, 55))),
        ("8. Full 55D Bottleneck Linear (No Graph)",  list(range(55))),
    ]

    hdr2 = f"  {'Feature Subset':<44} | {'T60 AUC/PR':>13} | {'UB31 AUC/PR':>13} | {'T315 AUC/PR':>13}"
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for st_name, cols in steps:
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit(X_tr[:, cols], y_tr)
        p60  = clf.predict_proba(X_60[:, cols])[:, 1]
        pub  = clf.predict_proba(X_ub[:, cols])[:, 1]
        p315 = clf.predict_proba(X_315[:, cols])[:, 1]
        r_60  = (100*roc_auc_score(y_60, p60), 100*average_precision_score(y_60, p60))
        r_ub  = (100*roc_auc_score(y_ub, pub), 100*average_precision_score(y_ub, pub))
        r_315 = (100*roc_auc_score(y_315, p315), 100*average_precision_score(y_315, p315))
        print(f"  {st_name:<44} | {r_60[0]:5.2f}/{r_60[1]:5.2f}   | {r_ub[0]:5.2f}/{r_ub[1]:5.2f}   | {r_315[0]:5.2f}/{r_315[1]:5.2f}")
        out["progressive_ladder"][st_name] = {
            "n_dim": len(cols),
            "test60": list(r_60),
            "ub31": list(r_ub),
            "test315": list(r_315),
        }

    # Append final GNN row for direct side-by-side reference
    d28_key = role_map["d28"]
    p60_g = np.concatenate(models[d28_key]["Test_60"])
    pub_g = np.concatenate(models[d28_key]["UBtest_31"])
    p315_g = np.concatenate(models[d28_key]["Test_315"])
    print(
        f"  {'9. + 3-Layer 4H-JK E(3)-MPNN (20,172p)':<44} | "
        f"{100*roc_auc_score(y_60, p60_g):5.2f}/{100*average_precision_score(y_60, p60_g):5.2f}   | "
        f"{100*roc_auc_score(y_ub, pub_g):5.2f}/{100*average_precision_score(y_ub, pub_g):5.2f}   | "
        f"{100*roc_auc_score(y_315, p315_g):5.2f}/{100*average_precision_score(y_315, p315_g):5.2f}"
    )

    return out


# ==============================================================================
# Main Entry Point
# ==============================================================================
def main():
    t_all = time.time()
    print("=" * 110)
    print(f"STEP 11: REVIEWER-PROOF VALIDATION AUDIT (BASE_DIR = {BASE_DIR})")
    print("=" * 110)

    splits = load_lightweight_splits()
    models, role_map = load_predictions_auto(splits)

    results = {}
    results["audit1_bound_vs_apo_31"] = run_audit1_bound_vs_apo(splits, models, role_map)
    results["audit2_seq_identity"] = run_audit2_seq_identity(splits, models, role_map)
    results["audit3_calibration"] = run_audit3_calibration(splits, models, role_map)
    results["audit4_multiscale_ablation"] = run_audit4_multiscale_ablation(splits, models, role_map)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 110)
    print(f"DONE! Saved all 4 reviewer audits to '{OUT_JSON}' in {time.time() - t_all:.1f}s.")
    print("=" * 110)


if __name__ == "__main__":
    main()
