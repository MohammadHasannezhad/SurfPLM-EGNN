r"""
Step 13: JCIM Associate Editor Statistical & Homology Verification Audit
========================================================================
Runs in ~5-10 seconds on CPU using existing cached outputs in D:\QSurfPLM_650M
(ZERO retraining, ZERO API calls, ZERO ESM-2 re-extraction!).

Resolves all 3 quantitative Associate Editor checks for JCIM v9:
  1. Target-Sequence Independence Audit (375 Unique Target Sequences vs. 406 Structural Observations):
       - Separate paired Wilcoxon tests on Test_60 (N=60), UBtest_31 (N=31), Test_315 (N=315)
       - Strictly independent pooled 375 unique bound targets (Test_60 + Test_315)
       - Target-clustered 406-observation analysis (375 independent clusters, pairing Bound & Apo
         conformations of the same target sequence) with 2,000-replicate cluster bootstrap 95% CIs
  2. Strict Double-Annotated CATH + Pfam Homology Audit:
       - Explicitly partitions Bound_375 (N=375) by annotation completeness:
           (a) Double-annotated (BOTH CATH & Pfam present) -> Strict Unseen vs Shared
           (b) Single-annotated (CATH-only or Pfam-only) -> Unseen vs Shared
           (c) Unannotated in both CATH and Pfam (excluded from Strict Unseen)
       - Eliminates any ambiguity that missing annotations were treated as "unseen".
  3. AlphaFold2 Paired Statistical Estimand Audit & Metadata Verification:
       - Computes Mean dAUROC [95% bootstrap CI], Median dAUROC [95% bootstrap CI],
         Hodges-Lehmann pseudomedian [95% CI], paired t-test p, Wilcoxon p, IQR,
         and win/loss counts across the 59 matched Test_60 chains.
       - Reads AlphaFold DB version & download date directly from cached PDB headers.

Output:
  - D:\QSurfPLM_650M\step13_jcim_editor_results.json
"""

import os
import json
import time
import glob
import warnings

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
from Bio.Align import PairwiseAligner

warnings.filterwarnings("ignore")

BASE_DIR = r"D:\QSurfPLM_650M" if os.path.isdir(r"D:\QSurfPLM_650M") else os.getcwd()
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
PREDS_PATH = os.path.join(BASE_DIR, "step9b_esm650m_predictions.pt")
SIFTS_CACHE = os.path.join(BASE_DIR, "sifts_cath_pfam_cache.json")
AF2_JSON = os.path.join(BASE_DIR, "step12b_alphafold2_results.json")
AF2_DIR = os.path.join(BASE_DIR, "af2_pdb_cache")
OUT_JSON = os.path.join(BASE_DIR, "step13_jcim_editor_results.json")

SPLIT_FILES = {
    "Train_335": os.path.join(SPLITS_DIR, "Train_335_esm650m.pt"),
    "Test_60":   os.path.join(SPLITS_DIR, "Test_60_esm650m.pt"),
    "UBtest_31": os.path.join(SPLITS_DIR, "UBtest_31_esm650m.pt"),
    "Test_315":  os.path.join(SPLITS_DIR, "Test_315_esm650m.pt"),
}


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float64)


def load_lightweight_splits():
    splits = {}
    for name, path in SPLIT_FILES.items():
        raw = torch.load(path, map_location="cpu", weights_only=False)
        recs = raw if isinstance(raw, list) else raw.get(name, raw.get("records", raw))
        light = []
        for r in recs:
            cid = str(r.get("id", f"{r.get('pdb_id','')}{r.get('chain_id','')}"))
            light.append({
                "id": cid,
                "pdb_id": str(r.get("pdb_id", cid[:4])).strip().upper(),
                "chain_id": str(r.get("chain_id", cid[4:])).strip(),
                "seq": str(r["seq"]).upper(),
                "labels": to_np(r["labels"]).astype(np.int64),
            })
        splits[name] = light
        del raw
    return splits


def split_flat(arr, lengths):
    out, pos = [], 0
    for L in lengths:
        out.append(arr[pos:pos + L].astype(np.float64))
        pos += L
    return out


def norm_probs(val, recs):
    lengths = [len(r["labels"]) for r in recs]
    tot = sum(lengths)
    if isinstance(val, (list, tuple)) and len(val) == len(recs):
        out = [to_np(v).reshape(-1).astype(np.float64) for v in val]
        if all(len(a) == L for a, L in zip(out, lengths)):
            return out
    arr = to_np(val).reshape(-1).astype(np.float64)
    if len(arr) == tot:
        return split_flat(arr, lengths)
    return None


def load_preds(splits):
    raw = torch.load(PREDS_PATH, map_location="cpu", weights_only=False)
    container = raw
    for k in ("predictions", "preds", "models", "model_preds"):
        if isinstance(raw, dict) and k in raw and isinstance(raw[k], dict):
            container = raw[k]
            break
    aliases = {
        "Train_335": ["Train_335", "train_335", "oof", "OOF", "train_oof"],
        "Test_60":   ["Test_60", "test_60", "t60", "T60"],
        "UBtest_31": ["UBtest_31", "ubtest_31", "ub31", "UB31"],
        "Test_315":  ["Test_315", "test_315", "t315", "T315"],
    }
    models = {}
    for mk, mv in container.items():
        if not isinstance(mv, dict):
            continue
        parsed = {}
        for sp, als in aliases.items():
            found = None
            for al in als:
                if al in mv:
                    c = norm_probs(mv[al], splits[sp])
                    if c is not None:
                        found = c
                        break
            if found is None:
                for sk, sv in mv.items():
                    if any(t in sk.lower() for t in ("y", "label", "true", "thr", "tau", "id")):
                        continue
                    try:
                        c = norm_probs(sv, splits[sp])
                        if c is not None:
                            found = c
                            break
                    except Exception:
                        continue
            if found is not None:
                parsed[sp] = found
        if "Test_60" in parsed and "Test_315" in parsed:
            models[mk] = parsed

    def find(pats):
        for p in pats:
            for mk in models:
                if p.lower() in mk.lower():
                    return mk
        return None

    return models, {
        "linear": find(["Bottleneck Linear", "1. Bottleneck"]),
        "no3d":   find(["No-3D-Geo", "2. Compact+"]),
        "d28":    find(["d=28", "3. SurfPLM"]),
    }


def pp_aucs(recs, probs):
    vals = []
    for r, p in zip(recs, probs):
        y = r["labels"]
        vals.append(100.0 * roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan)
    return np.asarray(vals, dtype=np.float64)


def boot_ci(vals, stat_fn=np.mean, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = stat_fn(arr[idx], axis=1)
    return float(stat_fn(arr)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def hodges_lehmann_ci(diffs, n_boot=2000, seed=42):
    """Exact Hodges-Lehmann pseudomedian (the location estimand tested by Wilcoxon signed-rank)."""
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    i_idx, j_idx = np.triu_indices(n)
    walsh = 0.5 * (arr[i_idx] + arr[j_idx])
    hl = float(np.median(walsh))

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s = arr[rng.integers(0, n, size=n)]
        boots[b] = np.median(0.5 * (s[i_idx] + s[j_idx]))
    return hl, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ==============================================================================
# CHECK 1: Target-Sequence Independence Audit (375 Unique Targets vs 406 Obs)
# ==============================================================================
def run_check1_independence(splits, models, roles):
    print("\n" + "=" * 112)
    print("CHECK 1: TARGET-SEQUENCE INDEPENDENCE AUDIT (375 UNIQUE TARGETS vs. 406 STRUCTURAL OBSERVATIONS)")
    print("=" * 112)

    d28, no3d, lin = roles["d28"], roles["no3d"], roles["linear"]

    # Map each UBtest_31 chain to its exact Test_60 target sequence (0..59)
    t60, ub31, t315 = splits["Test_60"], splits["UBtest_31"], splits["Test_315"]
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    ub_to_t60 = {}
    for u_i, ur in enumerate(ub31):
        best_j, best_sc = -1, -1e9
        for b_j, br in enumerate(t60):
            sc = aligner.score(ur["seq"], br["seq"])
            if sc > best_sc:
                best_sc, best_j = sc, b_j
        ub_to_t60[u_i] = best_j

    out = {}
    for ref_label, ref_key in [("vs_No3D", no3d), ("vs_Linear", lin)]:
        print(f"\n  --- Flagship Compact+ (20K) {ref_label} ---")
        a_t60 = pp_aucs(t60, models[d28]["Test_60"]) - pp_aucs(t60, models[ref_key]["Test_60"])
        a_ub  = pp_aucs(ub31, models[d28]["UBtest_31"]) - pp_aucs(ub31, models[ref_key]["UBtest_31"])
        a_315 = pp_aucs(t315, models[d28]["Test_315"]) - pp_aucs(t315, models[ref_key]["Test_315"])

        # Strictly independent 375 unique bound targets (Test_60 + Test_315)
        d_375 = np.concatenate([a_t60, a_315])

        # Target-clustered 375 clusters across all 406 observations:
        # For the 31 matched targets, cluster value = mean(Bound_diff, Apo_diff); for other 344, single obs.
        # Also run target-cluster bootstrap over all 406 observations (resampling the 375 target clusters)!
        clusters_obs = [[a_t60[i]] for i in range(60)] + [[a_315[j]] for j in range(315)]
        for u_i, b_j in ub_to_t60.items():
            clusters_obs[b_j].append(a_ub[u_i])
        cluster_means_375 = np.array([float(np.nanmean(c)) for c in clusters_obs], dtype=np.float64)

        # Target-cluster bootstrap for pooled 406-observation mean
        rng = np.random.default_rng(42)
        b406 = np.empty(2000, dtype=np.float64)
        for b in range(2000):
            samp_c = rng.integers(0, len(clusters_obs), size=len(clusters_obs))
            flat = [v for ci in samp_c for v in clusters_obs[ci] if not np.isnan(v)]
            b406[b] = np.mean(flat)
        d_406 = np.concatenate([a_t60, a_ub, a_315])
        m406 = float(np.nanmean(d_406))
        ci406_lo, ci406_hi = float(np.percentile(b406, 2.5)), float(np.percentile(b406, 97.5))

        res_ref = {}
        for cohort_name, vec in [
            ("Test_60 (N=60)", a_t60),
            ("UBtest_31 (N=31)", a_ub),
            ("Test_315 (N=315)", a_315),
            ("Unique_Bound_375 (N=375)", d_375),
            ("Target_Clustered_375 (406 obs -> 375 clusters)", cluster_means_375),
        ]:
            v = vec[~np.isnan(vec)]
            mean_d, mlo, mhi = boot_ci(v, np.mean)
            med_d, mdlo, mdhi = boot_ci(v, np.median)
            _, pw = stats.wilcoxon(v, zero_method="wilcox", alternative="two-sided")
            wins = int(np.sum(v > 0))
            print(
                f"  {cohort_name:<46} | Mean={mean_d:+5.2f}% [{mlo:+5.2f},{mhi:+5.2f}] | "
                f"Med={med_d:+5.2f}% [{mdlo:+5.2f},{mdhi:+5.2f}] | Wins={wins}/{len(v)} ({100*wins/len(v):.1f}%) | p={pw:.3e}"
            )
            res_ref[cohort_name] = {
                "n": int(len(v)),
                "mean": mean_d, "mean_ci95": [mlo, mhi],
                "median": med_d, "median_ci95": [mdlo, mdhi],
                "wins": wins, "win_pct": float(100.0 * wins / len(v)),
                "wilcoxon_p": float(pw),
            }

        wins406 = int(np.sum(d_406[~np.isnan(d_406)] > 0))
        print(
            f"  {'All_406_Obs (Cluster-Boot CI over 375 targets)':<46} | Mean={m406:+5.2f}% [{ci406_lo:+5.2f},{ci406_hi:+5.2f}] | "
            f"Wins={wins406}/{int(np.sum(~np.isnan(d_406)))} ({100*wins406/np.sum(~np.isnan(d_406)):.1f}%) | Cluster p={res_ref['Target_Clustered_375 (406 obs -> 375 clusters)']['wilcoxon_p']:.3e}"
        )
        res_ref["All_406_Obs_ClusterBoot"] = {
            "n_obs": int(np.sum(~np.isnan(d_406))),
            "n_clusters": 375,
            "mean": m406,
            "cluster_boot_ci95": [ci406_lo, ci406_hi],
            "wins": wins406,
            "target_clustered_wilcoxon_p": res_ref["Target_Clustered_375 (406 obs -> 375 clusters)"]["wilcoxon_p"],
        }
        out[ref_label] = res_ref
    return out


# ==============================================================================
# CHECK 2: Strict Double-Annotated CATH & Pfam Audit
# ==============================================================================
def get_domains(rec, sifts):
    ent = sifts.get(rec["pdb_id"], {})
    ch = rec["chain_id"]

    def lk(d):
        if ch in d: return set(d[ch])
        if ch.upper() in d: return set(d[ch.upper()])
        for k, v in d.items():
            if k.upper() == ch.upper(): return set(v)
        return set()

    cath_h = lk(ent.get("cath", {}))
    cath_t = {".".join(c.split(".")[:3]) for c in cath_h if len(c.split(".")) >= 3}
    pfam = lk(ent.get("pfam", {}))
    return cath_h, cath_t, pfam


def eval_idx(recs, idxs, p1, p2):
    if not idxs:
        return None
    y = np.concatenate([recs[i]["labels"] for i in idxs])
    a1 = np.concatenate([p1[i] for i in idxs])
    a2 = np.concatenate([p2[i] for i in idxs])
    pp1 = [100.0 * roc_auc_score(recs[i]["labels"], p1[i]) for i in idxs if len(np.unique(recs[i]["labels"])) == 2]
    return {
        "n_chains": len(idxs),
        "n_res": int(len(y)),
        "d28_auroc": float(100.0 * roc_auc_score(y, a1)),
        "d28_auprc": float(100.0 * average_precision_score(y, a1)),
        "no3d_auroc": float(100.0 * roc_auc_score(y, a2)),
        "no3d_auprc": float(100.0 * average_precision_score(y, a2)),
        "pp_mean": float(np.mean(pp1)) if pp1 else float("nan"),
        "pp_list": pp1,
    }


def run_check2_double_annotated_cath_pfam(splits, models, roles):
    print("\n" + "=" * 112)
    print("CHECK 2: STRICT DOUBLE-ANNOTATED CATH + PFAM HOMOLOGY AUDIT (ANNOTATION COMPLETENESS BREAKDOWN)")
    print("=" * 112)

    with open(SIFTS_CACHE, "r", encoding="utf-8") as f:
        sifts = json.load(f)

    tr_h, tr_t, tr_pf = set(), set(), set()
    for r in splits["Train_335"]:
        ch, ct, pf = get_domains(r, sifts)
        tr_h |= ch; tr_t |= ct; tr_pf |= pf

    recs = splits["Test_60"] + splits["Test_315"]
    d28, no3d = roles["d28"], roles["no3d"]
    p1 = models[d28]["Test_60"] + models[d28]["Test_315"]
    p2 = models[no3d]["Test_60"] + models[no3d]["Test_315"]

    both_ann, cath_only, pfam_only, neither_ann = [], [], [], []
    both_unseen_h_pf, both_unseen_t_pf, both_shared_any = [], [], []
    single_unseen = []
    atleast1_unseen = []

    for i, r in enumerate(recs):
        ch, ct, pf = get_domains(r, sifts)
        has_c, has_p = bool(ch), bool(pf)
        u_h = len(ch & tr_h) == 0
        u_t = len(ct & tr_t) == 0
        u_p = len(pf & tr_pf) == 0

        if has_c and has_p:
            both_ann.append(i)
            if u_h and u_p:
                both_unseen_h_pf.append(i)
            else:
                both_shared_any.append(i)
            if u_t and u_p:
                both_unseen_t_pf.append(i)
        elif has_c and not has_p:
            cath_only.append(i)
            if u_h:
                single_unseen.append(i)
        elif has_p and not has_c:
            pfam_only.append(i)
            if u_p:
                single_unseen.append(i)
        else:
            neither_ann.append(i)

        if (has_c or has_p) and u_h and u_p:
            atleast1_unseen.append(i)

    print(
        f"  Bound_375 Annotation Completeness (N=375): "
        f"BOTH CATH & Pfam = {len(both_ann)} | CATH-only = {len(cath_only)} | "
        f"Pfam-only = {len(pfam_only)} | NEITHER (unannotated) = {len(neither_ann)}"
    )
    assert len(both_ann) + len(cath_only) + len(pfam_only) + len(neither_ann) == 375
    assert len(atleast1_unseen) == len(both_unseen_h_pf) + len(single_unseen)

    strata = [
        ("Double-Annotated: Unseen CATH-H & Unseen Pfam",  both_unseen_h_pf),
        ("Double-Annotated: Unseen CATH-T & Unseen Pfam",  both_unseen_t_pf),
        ("Double-Annotated: Shared CATH-H or Shared Pfam", both_shared_any),
        ("Single-Annotated (CATH or Pfam only): Unseen",   single_unseen),
        ("At-Least-1 Annotated: Unseen (Previous 213)",    atleast1_unseen),
        ("Unannotated in BOTH CATH & Pfam (Excluded)",     neither_ann),
    ]

    hdr = f"  {'Annotation & Homology Stratum':<48} | {'Chains':>6} | {'Res':>6} | {'Compact+ AUC/PR':>15} | {'No-3D AUC/PR':>14} | {'d3D AUC/PR':>12}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    out = {
        "annotation_counts": {
            "both_cath_and_pfam": len(both_ann),
            "cath_only": len(cath_only),
            "pfam_only": len(pfam_only),
            "neither_unannotated": len(neither_ann),
        },
        "strata": {},
    }
    st_cache = {}
    for name, idxs in strata:
        st = eval_idx(recs, idxs, p1, p2)
        st_cache[name] = st
        if st is None:
            continue
        da = st["d28_auroc"] - st["no3d_auroc"]
        dp = st["d28_auprc"] - st["no3d_auprc"]
        print(
            f"  {name:<48} | {st['n_chains']:6d} | {st['n_res']:6d} | "
            f"{st['d28_auroc']:6.2f}% / {st['d28_auprc']:5.2f}% | "
            f"{st['no3d_auroc']:5.2f}% / {st['no3d_auprc']:5.2f}% | "
            f"{da:+5.2f} / {dp:+5.2f}"
        )
        out["strata"][name] = {k: v for k, v in st.items() if k != "pp_list"}

    # Mann-Whitney U inside Double-Annotated subset: Unseen (CATH-H & Pfam) vs Shared (CATH-H or Pfam)
    u_st = st_cache["Double-Annotated: Unseen CATH-H & Unseen Pfam"]
    s_st = st_cache["Double-Annotated: Shared CATH-H or Shared Pfam"]
    _, p_mw = stats.mannwhitneyu(u_st["pp_list"], s_st["pp_list"], alternative="two-sided")
    diff_pp = u_st["pp_mean"] - s_st["pp_mean"]
    print(
        f"\n  [MW-U Double-Annotated Strict Unseen vs Shared] "
        f"Unseen (n={u_st['n_chains']}): {u_st['pp_mean']:.2f}% vs Shared (n={s_st['n_chains']}): {s_st['pp_mean']:.2f}% "
        f"(Delta={diff_pp:+.2f}%, p={p_mw:.4f})"
    )
    out["mw_double_annotated_unseen_vs_shared"] = {
        "unseen_pp_mean": u_st["pp_mean"],
        "shared_pp_mean": s_st["pp_mean"],
        "delta": float(diff_pp),
        "mannwhitney_p": float(p_mw),
    }
    return out


# ==============================================================================
# CHECK 3: AlphaFold2 Statistical Estimand Audit & AFDB Version Inspection
# ==============================================================================
def run_check3_alphafold2_stats():
    print("\n" + "=" * 112)
    print("CHECK 3: ALPHAFOLD2 STATISTICAL ESTIMAND AUDIT (MEAN vs MEDIAN vs HODGES-LEHMANN) & AFDB METADATA")
    print("=" * 112)

    with open(AF2_JSON, "r", encoding="utf-8") as f:
        af2 = json.load(f)

    chains = af2["per_chain_summary"]
    exp_a = np.array([c["auc_exp"] for c in chains], dtype=np.float64)
    af_a  = np.array([c["auc_af"] for c in chains], dtype=np.float64)
    diffs = af_a - exp_a

    mean_d, mlo, mhi = boot_ci(diffs, np.mean, n_boot=2000, seed=42)
    med_d, mdlo, mdhi = boot_ci(diffs, np.median, n_boot=2000, seed=42)
    hl_d, hllo, hlhi = hodges_lehmann_ci(diffs, n_boot=2000, seed=42)
    _, p_wilc = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    _, p_ttest = stats.ttest_rel(af_a, exp_a)

    n_neg = int(np.sum(diffs < 0))
    n_pos = int(np.sum(diffs > 0))
    q25, q75 = float(np.percentile(diffs, 25)), float(np.percentile(diffs, 75))
    skew = float(stats.skew(diffs))
    min_d, max_d = float(diffs.min()), float(diffs.max())

    # Inspect AFDB version & download date from cached PDB headers
    af_pdbs = sorted(glob.glob(os.path.join(AF2_DIR, "AF-*.pdb")))
    versions, header_dates = set(), []
    for fp in af_pdbs[:10]:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(30):
                ln = f.readline()
                if not ln: break
                if "ALPHAFOLD" in ln.upper() or "MODEL_V" in ln.upper() or "VERSION" in ln.upper() or ln.startswith("HEADER"):
                    if "V4" in ln.upper() or "MODEL V4" in ln.upper(): versions.add("v4")
                    if "V6" in ln.upper() or "MODEL V6" in ln.upper(): versions.add("v6")
                    if ln.startswith("HEADER") or "ALPHAFOLD" in ln.upper():
                        header_dates.append(ln.strip())
    mtime_str = time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(af_pdbs[0]))) if af_pdbs else "N/A"

    print(f"  Matched Test_60 chains: N = {len(diffs)}")
    print(f"  Mean dAUROC (AF2 - Exp)           : {mean_d:+.2f}%  [Bootstrap 95% CI: {mlo:+.2f}%, {mhi:+.2f}%]  (Paired t-test p = {p_ttest:.4f})")
    print(f"  Median dAUROC (AF2 - Exp)         : {med_d:+.2f}%  [Bootstrap 95% CI: {mdlo:+.2f}%, {mdhi:+.2f}%]  (IQR: [{q25:+.2f}%, {q75:+.2f}%])")
    print(f"  Hodges-Lehmann Pseudomedian       : {hl_d:+.2f}%  [Bootstrap 95% CI: {hllo:+.2f}%, {hlhi:+.2f}%]  (Wilcoxon p = {p_wilc:.4f})")
    print(f"  Directionality & Shape            : AF2 < Exp: {n_neg}/{len(diffs)} ({100*n_neg/len(diffs):.1f}%) | AF2 > Exp: {n_pos}/{len(diffs)} | min={min_d:+.2f}%, max={max_d:+.2f}%, skew={skew:+.2f}")
    print(f"  Cached AF2 PDB files              : {len(af_pdbs)} files | Downloaded: {mtime_str} | Detected versions: {sorted(versions) or 'check header below'}")
    if header_dates:
        print(f"  Sample AF2 PDB header line        : {header_dates[0]}")
        if len(header_dates) > 1:
            print(f"  Sample AF2 PDB remark line        : {header_dates[1]}")

    # Identify top positive/negative outliers explaining mean vs rank discrepancy
    order_idx = np.argsort(diffs)
    print("  Largest negative shifts (AF2 - Exp):", [(chains[i]["id"], round(chains[i]["rmsd"], 2), round(diffs[i], 2)) for i in order_idx[:3]])
    print("  Largest positive shifts (AF2 - Exp):", [(chains[i]["id"], round(chains[i]["rmsd"], 2), round(diffs[i], 2)) for i in order_idx[-3:][::-1]])

    return {
        "n_chains": int(len(diffs)),
        "mean_delta": mean_d, "mean_ci95": [mlo, mhi], "paired_ttest_p": float(p_ttest),
        "median_delta": med_d, "median_ci95": [mdlo, mdhi], "iqr": [q25, q75],
        "hodges_lehmann": hl_d, "hodges_lehmann_ci95": [hllo, hlhi], "wilcoxon_p": float(p_wilc),
        "af2_lt_exp_count": n_neg, "af2_gt_exp_count": n_pos,
        "min_delta": min_d, "max_delta": max_d, "skewness": skew,
        "download_date": mtime_str, "detected_versions": sorted(versions),
        "sample_headers": header_dates[:3],
    }


def main():
    t0 = time.time()
    print("=" * 112)
    print(f"STEP 13: JCIM ASSOCIATE EDITOR STATISTICAL & HOMOLOGY VERIFICATION AUDIT ({BASE_DIR})")
    print("=" * 112)

    splits = load_lightweight_splits()
    models, roles = load_preds(splits)

    res = {
        "check1_independence": run_check1_independence(splits, models, roles),
        "check2_double_annotated_cath_pfam": run_check2_double_annotated_cath_pfam(splits, models, roles),
        "check3_alphafold2_estimands": run_check3_alphafold2_stats(),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n" + "=" * 112)
    print(f"STEP 13 COMPLETE in {time.time() - t0:.1f}s! Saved -> '{OUT_JSON}'")
    print("=" * 112)


if __name__ == "__main__":
    main()
