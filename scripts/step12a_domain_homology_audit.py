r"""
Step 12A: Domain-Level, Fold-Level & Local Smith-Waterman Homology Audit
========================================================================
Addresses peer-review critique on remote/domain-level homology beyond global
sequence identity. Runs in ~2-3 minutes on CPU (ZERO retraining required!).

Performs two independent structural/domain homology audits across all 741 chains
(Train_335 vs. Test_60, UBtest_31, Test_315):
  1. Official EBI PDBe SIFTS Structural Domain & Fold Audit:
       - CATH Fold / Topology (T-level, e.g. 3.40.50)
       - CATH Homologous Superfamily (H-level, e.g. 3.40.50.300)
       - Pfam Domain Family (e.g. PF00069)
     Evaluates SurfPLM-EGNN-Compact+ (20K), No-3D-Geo (20K), and Linear (56p)
     strictly on chains with UNSEEN CATH Folds, UNSEEN CATH Superfamilies, and
     UNSEEN Pfam Families vs. Shared Families (with Mann-Whitney U tests).
  2. Local Smith-Waterman (BLOSUM62, gap -11/-1) Domain Homology Audit:
       - Detects conserved local domains (>=30 aligned residues) inside multi-domain
         chains that global sequence identity can dilute.
       - Reports Spearman correlation between max local BLOSUM62 SW score / local
         domain identity and per-protein AUROC, plus stratified performance.

Outputs:
  - D:\QSurfPLM_650M\sifts_cath_pfam_cache.json (cached EBI SIFTS API responses)
  - D:\QSurfPLM_650M\step12a_domain_homology_results.json
"""

import os
import json
import time
import warnings
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
from Bio.Align import PairwiseAligner, substitution_matrices

warnings.filterwarnings("ignore")

BASE_DIR = r"D:\QSurfPLM_650M" if os.path.isdir(r"D:\QSurfPLM_650M") else os.getcwd()
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
PREDS_PATH = os.path.join(BASE_DIR, "step9b_esm650m_predictions.pt")
SIFTS_CACHE_PATH = os.path.join(BASE_DIR, "sifts_cath_pfam_cache.json")
OUT_JSON = os.path.join(BASE_DIR, "step12a_domain_homology_results.json")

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
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing split file: {path}")
        raw = torch.load(path, map_location="cpu", weights_only=False)
        recs = raw if isinstance(raw, list) else raw.get(name, raw.get("records", raw))
        light = []
        for r in recs:
            cid_full = str(r.get("id", f"{r.get('pdb_id','')}{r.get('chain_id','')}"))
            pdb_id = str(r.get("pdb_id", cid_full[:4])).strip().upper()
            chain_id = str(r.get("chain_id", cid_full[4:])).strip()
            light.append({
                "id": cid_full,
                "pdb_id": pdb_id,
                "chain_id": chain_id,
                "seq": str(r["seq"]).upper(),
                "labels": to_np(r["labels"]).astype(np.int64),
            })
        splits[name] = light
        del raw
    return splits


def split_flat_by_lengths(arr_1d, lengths):
    out, pos = [], 0
    for L in lengths:
        out.append(arr_1d[pos:pos + L].astype(np.float64))
        pos += L
    return out


def normalize_prob_list(val, recs):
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
    raw = torch.load(PREDS_PATH, map_location="cpu", weights_only=False)
    print(f"  [LOAD] step9b_esm650m_predictions.pt top keys: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")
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
            found = None
            for al in aliases:
                if al in m_val:
                    cand = normalize_prob_list(m_val[al], splits[sp_name])
                    if cand is not None:
                        found = cand
                        break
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

    def find_model(pats):
        for p in pats:
            for mk in models:
                if p.lower() in mk.lower():
                    return mk
        return None

    role_map = {
        "linear": find_model(["Bottleneck Linear", "Linear (56p)", "1. Bottleneck"]),
        "no3d":   find_model(["No-3D-Geo", "No-3D", "2. Compact+"]),
        "d28":    find_model(["d=28", "3. SurfPLM"]),
        "d36":    find_model(["d=36", "4. SurfPLM"]),
        "ens":    find_model(["Ens", "5. SurfPLM", "3+4"]),
    }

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

    assert role_map["d28"] is not None, f"Failed to map d28 model! Discovered models: {list(models.keys())}"
    print(f"  [LOAD] Discovered {len(models)} models -> d28='{role_map['d28']}', no3d='{role_map['no3d']}', linear='{role_map['linear']}'")
    return models, role_map


def fetch_json_url(url, timeout=15, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SurfPLM-EGNN-Audit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {}
            time.sleep(0.6 * (attempt + 1))
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return {}


def fetch_sifts_for_pdb(pdb_id):
    p_lo = pdb_id.lower()
    cath_raw = fetch_json_url(f"https://www.ebi.ac.uk/pdbe/api/mappings/cath/{p_lo}")
    pfam_raw = fetch_json_url(f"https://www.ebi.ac.uk/pdbe/api/mappings/pfam/{p_lo}")

    # Parse chain -> set of CATH H-level IDs & Pfam IDs
    cath_by_chain = {}
    pfam_by_chain = {}

    if p_lo in cath_raw and "CATH" in cath_raw[p_lo]:
        for cath_id, info in cath_raw[p_lo]["CATH"].items():
            for seg in info.get("mappings", []):
                for ch_field in ("chain_id", "struct_asym_id"):
                    ch = seg.get(ch_field)
                    if ch:
                        cath_by_chain.setdefault(str(ch), set()).add(str(cath_id))

    if p_lo in pfam_raw and "Pfam" in pfam_raw[p_lo]:
        for pfam_id, info in pfam_raw[p_lo]["Pfam"].items():
            for seg in info.get("mappings", []):
                for ch_field in ("chain_id", "struct_asym_id"):
                    ch = seg.get(ch_field)
                    if ch:
                        pfam_by_chain.setdefault(str(ch), set()).add(str(pfam_id))

    return pdb_id.upper(), {
        "cath": {k: sorted(v) for k, v in cath_by_chain.items()},
        "pfam": {k: sorted(v) for k, v in pfam_by_chain.items()},
    }


def load_or_fetch_sifts(splits):
    cache = {}
    if os.path.isfile(SIFTS_CACHE_PATH):
        with open(SIFTS_CACHE_PATH, "r", encoding="utf-8") as f:
            cache = json.load(f)

    all_pdbs = sorted({r["pdb_id"] for sp in splits.values() for r in sp})
    missing = [p for p in all_pdbs if p not in cache]
    print(f"  [SIFTS] Total unique PDB entries: {len(all_pdbs)} | Cached: {len(all_pdbs) - len(missing)} | To fetch: {len(missing)}")

    if missing:
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=10) as ex:
            for pdb_id, rec in ex.map(fetch_sifts_for_pdb, missing):
                cache[pdb_id] = rec
                done += 1
                if done % 80 == 0 or done == len(missing):
                    print(f"    Fetched EBI PDBe SIFTS CATH/Pfam: {done}/{len(missing)} ({time.time() - t0:.1f}s)")
        with open(SIFTS_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=1)
        print(f"  [SIFTS] Saved cache -> '{SIFTS_CACHE_PATH}'")
    return cache


def get_chain_domains(rec, sifts_cache):
    entry = sifts_cache.get(rec["pdb_id"], {})
    ch = rec["chain_id"]

    def lookup(d):
        if ch in d:
            return set(d[ch])
        if ch.upper() in d:
            return set(d[ch.upper()])
        for k, v in d.items():
            if k.upper() == ch.upper():
                return set(v)
        return set()

    cath_h = lookup(entry.get("cath", {}))
    cath_t = {".".join(c.split(".")[:3]) for c in cath_h if len(c.split(".")) >= 3}
    pfam = lookup(entry.get("pfam", {}))
    return cath_h, cath_t, pfam


def eval_subset(recs, idxs, p_d28, p_no3d, p_lin):
    if len(idxs) == 0:
        return None
    y_all = np.concatenate([recs[i]["labels"] for i in idxs])
    a1_p = np.concatenate([p_d28[i] for i in idxs])
    a2_p = np.concatenate([p_no3d[i] for i in idxs])
    a3_p = np.concatenate([p_lin[i] for i in idxs])

    pp_aucs = []
    for i in idxs:
        yi = recs[i]["labels"]
        if len(np.unique(yi)) == 2:
            pp_aucs.append(100.0 * roc_auc_score(yi, p_d28[i]))

    return {
        "n_chains": int(len(idxs)),
        "n_res": int(len(y_all)),
        "d28_auroc": float(100.0 * roc_auc_score(y_all, a1_p)),
        "d28_auprc": float(100.0 * average_precision_score(y_all, a1_p)),
        "d28_mcc": float(matthews_corrcoef(y_all, (a1_p >= 0.28).astype(int))),
        "d28_pp_auroc_mean": float(np.mean(pp_aucs)) if pp_aucs else float("nan"),
        "d28_pp_aucs": pp_aucs,
        "no3d_auroc": float(100.0 * roc_auc_score(y_all, a2_p)),
        "no3d_auprc": float(100.0 * average_precision_score(y_all, a2_p)),
        "lin_auroc": float(100.0 * roc_auc_score(y_all, a3_p)),
        "lin_auprc": float(100.0 * average_precision_score(y_all, a3_p)),
    }


def run_cath_pfam_audit(splits, models, role_map):
    print("\n" + "=" * 114)
    print("PART 1: STRUCTURAL DOMAIN & FOLD HOMOLOGY AUDIT VIA OFFICIAL EBI PDBe SIFTS (CATH T/H-LEVEL + PFAM)")
    print("=" * 114)
    sifts_cache = load_or_fetch_sifts(splits)

    tr_cath_h, tr_cath_t, tr_pfam = set(), set(), set()
    tr_has_cath, tr_has_pfam = 0, 0
    for r in splits["Train_335"]:
        ch, ct, pf = get_chain_domains(r, sifts_cache)
        if ch:
            tr_has_cath += 1
            tr_cath_h |= ch
            tr_cath_t |= ct
        if pf:
            tr_has_pfam += 1
            tr_pfam |= pf

    print(
        f"  Train_335 SIFTS coverage: CATH={tr_has_cath}/335 ({len(tr_cath_t)} unique folds, {len(tr_cath_h)} superfamilies) "
        f"| Pfam={tr_has_pfam}/335 ({len(tr_pfam)} unique families)"
    )

    d28_k, no3d_k, lin_k = role_map["d28"], role_map["no3d"], role_map["linear"]
    eval_cohorts = {
        "Test_60":          (splits["Test_60"], models[d28_k]["Test_60"], models[no3d_k]["Test_60"], models[lin_k]["Test_60"]),
        "UBtest_31":        (splits["UBtest_31"], models[d28_k]["UBtest_31"], models[no3d_k]["UBtest_31"], models[lin_k]["UBtest_31"]),
        "Test_315":         (splits["Test_315"], models[d28_k]["Test_315"], models[no3d_k]["Test_315"], models[lin_k]["Test_315"]),
        "Pooled_Bound_375": (
            splits["Test_60"] + splits["Test_315"],
            models[d28_k]["Test_60"] + models[d28_k]["Test_315"],
            models[no3d_k]["Test_60"] + models[no3d_k]["Test_315"],
            models[lin_k]["Test_60"] + models[lin_k]["Test_315"],
        ),
    }

    out = {
        "train_coverage": {
            "cath_chains": tr_has_cath,
            "unique_cath_folds_T": len(tr_cath_t),
            "unique_cath_superfamilies_H": len(tr_cath_h),
            "pfam_chains": tr_has_pfam,
            "unique_pfam_families": len(tr_pfam),
        },
        "cohorts": {},
    }

    for cname, (recs, p1, p2, p3) in eval_cohorts.items():
        idx_unseen_t, idx_shared_t = [], []
        idx_unseen_h, idx_shared_h = [], []
        idx_unseen_pf, idx_shared_pf = [], []
        idx_unseen_both = []  # Annotated in CATH or Pfam and ZERO overlap in BOTH CATH-H and Pfam

        for i, r in enumerate(recs):
            ch, ct, pf = get_chain_domains(r, sifts_cache)
            if ct:
                if len(ct & tr_cath_t) == 0:
                    idx_unseen_t.append(i)
                else:
                    idx_shared_t.append(i)
            if ch:
                if len(ch & tr_cath_h) == 0:
                    idx_unseen_h.append(i)
                else:
                    idx_shared_h.append(i)
            if pf:
                if len(pf & tr_pfam) == 0:
                    idx_unseen_pf.append(i)
                else:
                    idx_shared_pf.append(i)
            if (ch or pf) and (len(ch & tr_cath_h) == 0) and (len(pf & tr_pfam) == 0):
                idx_unseen_both.append(i)

        print(f"\n  --- {cname} (N={len(recs)} chains | CATH annotated: {len(idx_unseen_h)+len(idx_shared_h)} | Pfam annotated: {len(idx_unseen_pf)+len(idx_shared_pf)}) ---")
        hdr = f"  {'Structural / Domain Homology Stratum':<40} | {'Chains':>6} | {'Res':>6} | {'Compact+ AUC/PR':>15} | {'No-3D AUC/PR':>14} | {'d3D AUC/PR':>13}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        strata_defs = [
            ("Unseen CATH Fold (T-level)",              idx_unseen_t),
            ("Shared CATH Fold (T-level)",              idx_shared_t),
            ("Unseen CATH Superfamily (H-level)",       idx_unseen_h),
            ("Shared CATH Superfamily (H-level)",       idx_shared_h),
            ("Unseen Pfam Domain Family",               idx_unseen_pf),
            ("Shared Pfam Domain Family",               idx_shared_pf),
            ("Strict Unseen (No CATH-H & No Pfam hit)", idx_unseen_both),
        ]

        c_res = {}
        for s_name, idxs in strata_defs:
            st = eval_subset(recs, idxs, p1, p2, p3)
            if st is None:
                continue
            d_auc = st["d28_auroc"] - st["no3d_auroc"]
            d_pr = st["d28_auprc"] - st["no3d_auprc"]
            print(
                f"  {s_name:<40} | {st['n_chains']:6d} | {st['n_res']:6d} | "
                f"{st['d28_auroc']:6.2f}% / {st['d28_auprc']:5.2f}% | "
                f"{st['no3d_auroc']:5.2f}% / {st['no3d_auprc']:5.2f}% | "
                f"{d_auc:+5.2f} / {d_pr:+5.2f}"
            )
            st_save = {k: v for k, v in st.items() if k != "d28_pp_aucs"}
            c_res[s_name] = st_save

        # Mann-Whitney U tests: Unseen vs Shared per-protein AUROCs
        mw_tests = {}
        for label, u_idx, s_idx in [
            ("CATH_Fold_T", idx_unseen_t, idx_shared_t),
            ("CATH_Superfamily_H", idx_unseen_h, idx_shared_h),
            ("Pfam_Family", idx_unseen_pf, idx_shared_pf),
        ]:
            u_st = eval_subset(recs, u_idx, p1, p2, p3)
            s_st = eval_subset(recs, s_idx, p1, p2, p3)
            if u_st and s_st and len(u_st["d28_pp_aucs"]) >= 5 and len(s_st["d28_pp_aucs"]) >= 5:
                _, p_mw = stats.mannwhitneyu(u_st["d28_pp_aucs"], s_st["d28_pp_aucs"], alternative="two-sided")
                mw_tests[label] = {
                    "unseen_pp_mean": u_st["d28_pp_auroc_mean"],
                    "shared_pp_mean": s_st["d28_pp_auroc_mean"],
                    "diff_unseen_minus_shared": float(u_st["d28_pp_auroc_mean"] - s_st["d28_pp_auroc_mean"]),
                    "mannwhitney_p": float(p_mw),
                }
                print(
                    f"    [MW-U {label:<18}] Per-prot mean AUROC: Unseen={u_st['d28_pp_auroc_mean']:.2f}% vs "
                    f"Shared={s_st['d28_pp_auroc_mean']:.2f}% (Delta={u_st['d28_pp_auroc_mean']-s_st['d28_pp_auroc_mean']:+.2f}%, p={p_mw:.4f})"
                )
        c_res["mannwhitney_unseen_vs_shared"] = mw_tests
        out["cohorts"][cname] = c_res

    return out


def run_local_sw_audit(splits, models, role_map):
    print("\n" + "=" * 114)
    print("PART 2: LOCAL SMITH-WATERMAN (BLOSUM62, GAP -11/-1) DOMAIN-LEVEL HOMOLOGY AUDIT")
    print("=" * 114)
    t0 = time.time()

    tr_seqs = [r["seq"] for r in splits["Train_335"]]
    blosum62 = substitution_matrices.load("BLOSUM62")
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")

    def clean_seq(s):
        return "".join(ch if ch in valid_aa else "X" for ch in s)

    tr_clean = [clean_seq(s) for s in tr_seqs]
    tr_k3 = [set(s[i:i+3] for i in range(max(0, len(s)-2))) for s in tr_clean]
    tr_k2 = [set(s[i:i+2] for i in range(max(0, len(s)-1))) for s in tr_clean]

    def score_query_list(q_seqs):
        q_clean = [clean_seq(s) for s in q_seqs]

        def one_q(qi):
            qs = q_clean[qi]
            qk3 = set(qs[i:i+3] for i in range(max(0, len(qs)-2)))
            qk2 = set(qs[i:i+2] for i in range(max(0, len(qs)-1)))
            # Prefilter top 60 candidates by 3-mer + 2-mer overlap
            cands = []
            for ri in range(len(tr_clean)):
                ov3 = len(qk3 & tr_k3[ri]) / max(1, min(len(qk3), len(tr_k3[ri])))
                ov2 = len(qk2 & tr_k2[ri]) / max(1, min(len(qk2), len(tr_k2[ri])))
                cands.append((3.0 * ov3 + ov2, ri))
            cands.sort(reverse=True)
            top_refs = [ri for _, ri in cands[:60]]

            aligner = PairwiseAligner()
            aligner.mode = "local"
            aligner.substitution_matrix = blosum62
            aligner.open_gap_score = -11.0
            aligner.extend_gap_score = -1.0

            max_sw = 0.0
            max_dom_pid = 0.0  # Max local identity among domain hits with aligned len >= 30 aa
            max_dom_len = 0
            for ri in top_refs:
                rs = tr_clean[ri]
                sc = float(aligner.score(qs, rs))
                if sc > max_sw:
                    max_sw = sc
                if sc >= 45.0:
                    aln = aligner.align(qs, rs)[0]
                    matches, aln_len = 0, 0
                    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
                        seg_len = min(a1 - a0, b1 - b0)
                        aln_len += seg_len
                        for d in range(seg_len):
                            if qs[a0 + d] == rs[b0 + d]:
                                matches += 1
                    if aln_len >= 30:
                        loc_pid = 100.0 * matches / aln_len
                        if loc_pid > max_dom_pid:
                            max_dom_pid = loc_pid
                            max_dom_len = aln_len
            return max_sw, max_dom_pid, max_dom_len

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            res = list(ex.map(one_q, range(len(q_clean))))
        return (
            np.array([x[0] for x in res], dtype=np.float64),
            np.array([x[1] for x in res], dtype=np.float64),
            np.array([x[2] for x in res], dtype=np.int64),
        )

    d28_k, no3d_k, lin_k = role_map["d28"], role_map["no3d"], role_map["linear"]
    recs_375 = splits["Test_60"] + splits["Test_315"]
    p1_375 = models[d28_k]["Test_60"] + models[d28_k]["Test_315"]
    p2_375 = models[no3d_k]["Test_60"] + models[no3d_k]["Test_315"]
    p3_375 = models[lin_k]["Test_60"] + models[lin_k]["Test_315"]

    sw_375, dompid_375, domlen_375 = score_query_list([r["seq"] for r in recs_375])
    pp_aucs = np.array([
        100.0 * roc_auc_score(r["labels"], p) if len(np.unique(r["labels"])) == 2 else np.nan
        for r, p in zip(recs_375, p1_375)
    ])
    valid = ~np.isnan(pp_aucs)
    rho_sw, p_sw = stats.spearmanr(sw_375[valid], pp_aucs[valid])
    rho_dp, p_dp = stats.spearmanr(dompid_375[valid], pp_aucs[valid])

    print(f"  Pooled Bound Test (N=375): Max Local BLOSUM62 SW score median={np.median(sw_375):.1f}, p90={np.percentile(sw_375,90):.1f}, max={sw_375.max():.1f}")
    print(f"  Spearman(Max Local SW Score, AUROC) = {rho_sw:+.4f} (p={p_sw:.4f}) | Spearman(Local >=30aa PID, AUROC) = {rho_dp:+.4f} (p={p_dp:.4f})")

    bins = [
        ("No Local Hit >=30aa (Remote Domain)", dompid_375 == 0.0),
        ("Local Hit >=30aa, <30% Identity",     (dompid_375 > 0.0) & (dompid_375 < 30.0)),
        ("Local Hit >=30aa, >=30% Identity",    dompid_375 >= 30.0),
        ("Low Local SW Score (<70)",            sw_375 < 70.0),
        ("Moderate Local SW Score (70-110)",    (sw_375 >= 70.0) & (sw_375 < 110.0)),
        ("High Local SW Score (>=110)",         sw_375 >= 110.0),
    ]
    out = {
        "sw_median": float(np.median(sw_375)),
        "sw_p90": float(np.percentile(sw_375, 90)),
        "sw_max": float(sw_375.max()),
        "spearman_sw_vs_auroc": float(rho_sw),
        "spearman_sw_p": float(p_sw),
        "spearman_dompid_vs_auroc": float(rho_dp),
        "spearman_dompid_p": float(p_dp),
        "strata": {},
    }

    print(f"\n  {'Local BLOSUM62 Domain Stratum':<38} | {'Chains':>6} | {'Res':>6} | {'Compact+ AUC/PR':>15} | {'No-3D AUC/PR':>14} | {'d3D AUC/PR':>13}")
    print("  " + "-" * 108)
    for bname, mask in bins:
        idxs = np.where(mask)[0].tolist()
        st = eval_subset(recs_375, idxs, p1_375, p2_375, p3_375)
        if st is None:
            continue
        d_auc = st["d28_auroc"] - st["no3d_auroc"]
        d_pr = st["d28_auprc"] - st["no3d_auprc"]
        print(
            f"  {bname:<38} | {st['n_chains']:6d} | {st['n_res']:6d} | "
            f"{st['d28_auroc']:6.2f}% / {st['d28_auprc']:5.2f}% | "
            f"{st['no3d_auroc']:5.2f}% / {st['no3d_auprc']:5.2f}% | "
            f"{d_auc:+5.2f} / {d_pr:+5.2f}"
        )
        out["strata"][bname] = {k: v for k, v in st.items() if k != "d28_pp_aucs"}

    print(f"  [Local SW Audit elapsed: {time.time() - t0:.1f}s]")
    return out


def main():
    t_all = time.time()
    print("=" * 114)
    print(f"STEP 12A: STRUCTURAL DOMAIN (CATH/PFAM) & LOCAL SMITH-WATERMAN HOMOLOGY AUDIT ({BASE_DIR})")
    print("=" * 114)

    splits = load_lightweight_splits()
    models, role_map = load_predictions_auto(splits)

    res = {
        "cath_pfam_audit": run_cath_pfam_audit(splits, models, role_map),
        "local_sw_blosum62_audit": run_local_sw_audit(splits, models, role_map),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\n" + "=" * 114)
    print(f"STEP 12A COMPLETE in {time.time() - t_all:.1f}s! Saved -> '{OUT_JSON}'")
    print("=" * 114)


if __name__ == "__main__":
    main()
