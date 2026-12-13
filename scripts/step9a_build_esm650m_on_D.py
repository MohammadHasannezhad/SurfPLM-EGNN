import os

# Force ALL HuggingFace downloads & caches onto Drive D: BEFORE importing transformers
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re
import gc
import gzip
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import torch
from scipy.spatial import cKDTree
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser
from transformers import AutoTokenizer, AutoModel

# ==============================================================================
# Paths & Configuration (All New Outputs Stored on Drive D:)
# ==============================================================================
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
WORK_DIR = r"D:\QSurfPLM_650M"
FASTA_DIR = os.path.join(WORK_DIR, "fasta")
PDB_DIR = os.path.join(WORK_DIR, "pdb_cache")
SPLIT_DIR = os.path.join(WORK_DIR, "splits")

# Existing read-only caches on C: (zero writes to C:)
PREV_150M_CACHE = r"C:\Users\Faradars\Desktop\QSurfPLM\graphppis_benchmark_esm150m.pt"
EXISTING_PDB_DIRS = (
    PDB_DIR,
    r"C:\Users\Faradars\Desktop\QSurfPLM\graphppis_pdb_cache",
    r"C:\Users\Faradars\Desktop\Qmasif-Last-Version\pdb_cache",
    r"C:\Users\Faradars\Desktop\Qmasif-Last-Version\pdb_cache_ext",
)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K", "SEP": "S", "TPO": "T", "PTR": "Y",
}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}

CHARGE_1 = {"R": 1.0, "K": 1.0, "H": 0.25, "D": -1.0, "E": -1.0}
HYDRO_KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
IFACE_PROP = {
    "W": 1.00, "Y": 0.90, "F": 0.85, "M": 0.82, "I": 0.78, "R": 0.76, "H": 0.74,
    "L": 0.72, "V": 0.68, "C": 0.65, "N": 0.52, "Q": 0.50, "T": 0.48, "S": 0.44,
    "P": 0.42, "A": 0.36, "G": 0.34, "D": 0.26, "E": 0.22, "K": 0.18,
}
HBOND_CAP = {
    "R": 1.00, "Q": 0.67, "N": 0.67, "H": 0.67, "D": 0.67, "E": 0.67,
    "Y": 0.33, "W": 0.33, "S": 0.33, "T": 0.33, "K": 0.33, "C": 0.33,
}
AROMATIC = {"W": 1.0, "Y": 1.0, "F": 1.0, "H": 0.5}


# ==============================================================================
# 1. Download Official Test_315.fa & Missing RCSB Structures (Stored on D:)
# ==============================================================================
def fetch_url_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SurfPLM-EGNN/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_test315_fasta() -> str:
    os.makedirs(FASTA_DIR, exist_ok=True)
    out_p = os.path.join(FASTA_DIR, "Test_315.fa")
    if os.path.isfile(out_p) and os.path.getsize(out_p) > 500:
        print(f"[FASTA] Using existing '{out_p}'.")
        return out_p

    urls = [
        "https://raw.githubusercontent.com/biomed-AI/GraphPPIS/master/Dataset/Test_315.fa",
        "https://raw.githubusercontent.com/biomed-AI/GraphPPIS/main/Dataset/Test_315.fa",
    ]
    for url in urls:
        try:
            data = fetch_url_bytes(url, timeout=30)
            if len(data) > 500:
                with open(out_p, "wb") as f:
                    f.write(data)
                print(f"[FASTA] Downloaded Test_315 -> '{out_p}'")
                return out_p
        except Exception:
            continue
    raise RuntimeError("Could not download Test_315.fa from biomed-AI/GraphPPIS/Dataset.")


def parse_graphppis_fasta(fasta_path: str):
    with open(fasta_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    entries = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith(">"):
            i += 1
            continue
        raw_id = lines[i][1:].split()[0].strip()
        seq = lines[i + 1].strip().upper()
        lab_str = lines[i + 2].strip()
        i += 3

        assert len(seq) == len(lab_str), f"Length mismatch in {raw_id}: seq={len(seq)} vs lab={len(lab_str)}"
        labels = np.array([int(ch) for ch in lab_str], dtype=np.int8)

        m = re.match(r"^([A-Za-z0-9]{4})[_\-:]?([A-Za-z0-9]+)$", raw_id)
        if m:
            pdb_id, chain_id = m.group(1).upper(), m.group(2)
        else:
            parts = re.split(r"[_\-:]", raw_id)
            pdb_id = parts[0][:4].upper()
            chain_id = parts[1] if len(parts) > 1 else parts[0][4:]

        entries.append({
            "raw_id": raw_id,
            "pdb_id": pdb_id,
            "chain_id": chain_id,
            "seq": seq,
            "labels": labels,
        })
    return entries


def find_existing_structure(pdb_id: str, prefer_cif: bool = False):
    pdb_up = pdb_id.upper()
    exts = ("cif", "pdb") if prefer_cif else ("pdb", "cif")
    for d in EXISTING_PDB_DIRS:
        if not os.path.isdir(d):
            continue
        for ext in exts:
            for nm in (f"{pdb_up}.{ext}", f"{pdb_up.lower()}.{ext}"):
                p = os.path.join(d, nm)
                if os.path.isfile(p) and os.path.getsize(p) > 500:
                    return p
    return None


def download_structure(pdb_id: str, force_cif: bool = False):
    os.makedirs(PDB_DIR, exist_ok=True)
    pdb_up = pdb_id.upper()
    if not force_cif:
        ex = find_existing_structure(pdb_up, prefer_cif=False)
        if ex is not None:
            return ex
    else:
        cif_local = os.path.join(PDB_DIR, f"{pdb_up}.cif")
        if os.path.isfile(cif_local) and os.path.getsize(cif_local) > 500:
            return cif_local

    # 1. Standard RCSB download (.pdb then .cif, or .cif only if force_cif)
    targets = [("cif", f"https://files.rcsb.org/download/{pdb_up}.cif")]
    if not force_cif:
        targets.insert(0, ("pdb", f"https://files.rcsb.org/download/{pdb_up}.pdb"))

    for ext, url in targets:
        try:
            data = fetch_url_bytes(url, timeout=30)
            if len(data) > 500:
                out_p = os.path.join(PDB_DIR, f"{pdb_up}.{ext}")
                with open(out_p, "wb") as f:
                    f.write(data)
                return out_p
        except Exception:
            continue

    # 2. Obsolete PDB archive fallback
    if not force_cif:
        try:
            mid = pdb_up[1:3].lower()
            url_obs = f"https://files.rcsb.org/pub/pdb/data/structures/obsolete/pdb/{mid}/pdb{pdb_up.lower()}.ent.gz"
            raw_gz = fetch_url_bytes(url_obs, timeout=30)
            data = gzip.decompress(raw_gz)
            if len(data) > 500:
                out_p = os.path.join(PDB_DIR, f"{pdb_up}.pdb")
                with open(out_p, "wb") as f:
                    f.write(data)
                return out_p
        except Exception:
            pass
    return None


def download_all_structures(entries):
    unique_pdbs = sorted(set(e["pdb_id"] for e in entries))
    t0 = time.time()
    path_map, failed = {}, []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(download_structure, pid, False): pid for pid in unique_pdbs}
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            res = fut.result()
            if res is None:
                failed.append(pid)
            else:
                path_map[pid] = res
            done += 1
            if done % 60 == 0 or done == len(unique_pdbs):
                print(f"  [RCSB Test_315] Ready: {done}/{len(unique_pdbs)} | failed: {len(failed)} | elapsed: {time.time() - t0:.1f}s")
    return path_map, failed


# ==============================================================================
# 2. Monomer Chain Parsing & Exact Step-6 18D Geometric Feature Computation
# ==============================================================================
def parse_chain_from_pdb(pdb_path: str, target_chain: str):
    chains = {}
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            if line[16] not in (" ", "A", "1"):
                continue
            resname = line[17:20].strip().upper()
            if resname not in AA3TO1:
                continue
            if line.startswith("HETATM") and resname not in ("MSE", "SEC", "PYL", "SEP", "TPO", "PTR"):
                continue
            atom_name = line[12:16].strip()
            elem = line[76:78].strip().upper() if len(line) >= 78 else ""
            if elem == "H" or atom_name.startswith("H") or (len(atom_name) >= 2 and atom_name[0].isdigit() and atom_name[1] == "H"):
                continue
            ch_id = line[21]
            try:
                res_key = (int(line[22:26]), line[26])
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float32)
            except ValueError:
                continue
            if ch_id not in chains:
                chains[ch_id] = {}
            if res_key not in chains[ch_id]:
                chains[ch_id][res_key] = {"aa": AA3TO1[resname], "atoms": [], "sc_atoms": [], "N": None, "CA": None, "C": None, "CB": None}
            rec = chains[ch_id][res_key]
            rec["atoms"].append(xyz)
            if atom_name in ("N", "CA", "C", "CB"):
                rec[atom_name] = xyz
            if atom_name not in BACKBONE_ATOMS:
                rec["sc_atoms"].append(xyz)

    chosen = target_chain if target_chain in chains else None
    if chosen is None:
        for k in chains:
            if k.upper() == target_chain.upper():
                chosen = k
                break
    if chosen is None and len(chains) == 1:
        chosen = list(chains.keys())[0]
    if chosen is None:
        return None

    res_map = chains[chosen]
    seq_chars, cas, ctrs, cbs, all_atoms = [], [], [], [], []
    for rk in sorted(res_map.keys()):
        r = res_map[rk]
        if not r["atoms"]:
            continue
        ca = r["CA"] if r["CA"] is not None else np.mean(r["atoms"], axis=0)
        ctr = ca if (r["aa"] == "G" or len(r["sc_atoms"]) == 0) else np.mean(r["sc_atoms"], axis=0)
        if r["CB"] is not None:
            cb = r["CB"]
        elif r["N"] is not None and r["C"] is not None:
            b, c = ca - r["N"], r["C"] - ca
            a = np.cross(b, c)
            cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca
        else:
            cb = ctr
        seq_chars.append(r["aa"])
        cas.append(ca)
        ctrs.append(ctr)
        cbs.append(cb)
        all_atoms.extend(r["atoms"])

    if not seq_chars:
        return None
    return {
        "seq": "".join(seq_chars),
        "cas": np.asarray(cas, dtype=np.float32),
        "ctrs": np.asarray(ctrs, dtype=np.float32),
        "cbs": np.asarray(cbs, dtype=np.float32),
        "all_atoms": np.asarray(all_atoms, dtype=np.float32),
    }


def parse_chain_from_cif(cif_path: str, target_chain: str):
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("s", cif_path)
    model = next(structure.get_models())
    avail = {ch.id: ch for ch in model.get_chains()}
    ch = avail.get(target_chain)
    if ch is None:
        for k, v in avail.items():
            if k.upper() == target_chain.upper():
                ch = v
                break
    if ch is None and len(avail) == 1:
        ch = next(iter(avail.values()))
    if ch is None:
        return None

    seq_chars, cas, ctrs, cbs, all_atoms = [], [], [], [], []
    for res in ch.get_residues():
        resname = res.get_resname().strip().upper()
        if resname not in AA3TO1:
            continue
        atoms, sc_atoms = [], []
        n_xyz = ca_xyz = c_xyz = cb_xyz = None
        for atom in res.get_atoms():
            el = (atom.element or "").strip().upper()
            an = atom.get_name().strip()
            if el == "H" or an.startswith("H"):
                continue
            xyz = atom.get_coord().astype(np.float32)
            atoms.append(xyz)
            if an == "N":
                n_xyz = xyz
            elif an == "CA":
                ca_xyz = xyz
            elif an == "C":
                c_xyz = xyz
            elif an == "CB":
                cb_xyz = xyz
            if an not in BACKBONE_ATOMS:
                sc_atoms.append(xyz)
        if not atoms:
            continue
        aa = AA3TO1[resname]
        ca = ca_xyz if ca_xyz is not None else np.mean(atoms, axis=0)
        ctr = ca if (aa == "G" or len(sc_atoms) == 0) else np.mean(sc_atoms, axis=0)
        if cb_xyz is not None:
            cb = cb_xyz
        elif n_xyz is not None and c_xyz is not None:
            b, c = ca - n_xyz, c_xyz - ca
            a = np.cross(b, c)
            cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca
        else:
            cb = ctr
        seq_chars.append(aa)
        cas.append(ca)
        ctrs.append(ctr)
        cbs.append(cb)
        all_atoms.extend(atoms)

    if not seq_chars:
        return None
    return {
        "seq": "".join(seq_chars),
        "cas": np.asarray(cas, dtype=np.float32),
        "ctrs": np.asarray(ctrs, dtype=np.float32),
        "cbs": np.asarray(cbs, dtype=np.float32),
        "all_atoms": np.asarray(all_atoms, dtype=np.float32),
    }


def align_fasta_to_structure(fasta_seq: str, struct_data: dict):
    L = len(fasta_seq)
    s_seq = struct_data["seq"]
    if fasta_seq == s_seq:
        mapping = np.arange(L, dtype=np.int64)
    else:
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 3.0
        aligner.mismatch_score = -2.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5
        aln = aligner.align(fasta_seq, s_seq)[0]
        mapping = np.full(L, -1, dtype=np.int64)
        for (f_s, f_e), (p_s, p_e) in zip(aln.aligned[0], aln.aligned[1]):
            span = min(f_e - f_s, p_e - p_s)
            for d in range(span):
                mapping[f_s + d] = p_s + d

    resolved = (mapping >= 0)
    res_frac = float(np.mean(resolved))

    def fill_coords(arr_src):
        out = np.zeros((L, 3), dtype=np.float32)
        valid_idx = np.where(resolved)[0]
        if len(valid_idx) == 0:
            return out
        out[valid_idx] = arr_src[mapping[valid_idx]]
        for i in range(L):
            if not resolved[i]:
                pos_r = np.searchsorted(valid_idx, i)
                if pos_r == 0:
                    out[i] = out[valid_idx[0]]
                elif pos_r >= len(valid_idx):
                    out[i] = out[valid_idx[-1]]
                else:
                    il, ir = valid_idx[pos_r - 1], valid_idx[pos_r]
                    w = (i - il) / float(ir - il)
                    out[i] = (1.0 - w) * out[il] + w * out[ir]
        return out

    return fill_coords(struct_data["cas"]), fill_coords(struct_data["ctrs"]), fill_coords(struct_data["cbs"]), resolved.astype(np.float32), res_frac


def compute_monomer_18d_features_and_vectors(seq: str, cas: np.ndarray, ctrs: np.ndarray, cbs: np.ndarray, all_atoms: np.ndarray):
    L = len(seq)
    atom_tree = cKDTree(all_atoms)
    ca_tree = cKDTree(cas)

    q = np.array([CHARGE_1.get(a, 0.0) for a in seq], dtype=np.float32)
    h = np.array([(HYDRO_KD.get(a, 0.0) + 4.5) / 9.0 for a in seq], dtype=np.float32)
    prop = np.array([IFACE_PROP.get(a, 0.45) for a in seq], dtype=np.float32)
    hb = np.array([HBOND_CAP.get(a, 0.0) for a in seq], dtype=np.float32)
    aro = np.array([AROMATIC.get(a, 0.0) for a in seq], dtype=np.float32)

    radii_scales = [(8.0, 25.0), (10.0, 50.0), (12.0, 85.0), (16.0, 180.0), (20.0, 320.0)]
    burials = np.stack([
        np.tanh(np.array([len(atom_tree.query_ball_point(c, rad)) for c in ctrs], dtype=np.float32) / norm_c)
        for rad, norm_c in radii_scales
    ], axis=-1)

    normals = np.zeros((L, 3), dtype=np.float32)
    sc_vecs = cbs - cas
    sc_norms = np.linalg.norm(sc_vecs, axis=1, keepdims=True)
    sc_unit = np.where(sc_norms > 1e-4, sc_vecs / np.maximum(sc_norms, 1e-4), np.array([[1.0, 0.0, 0.0]], dtype=np.float32))

    hse_up = np.zeros(L, dtype=np.float32)
    hse_dn = np.zeros(L, dtype=np.float32)
    curv = np.full(L, 0.5, dtype=np.float32)
    plan = np.full(L, 0.35, dtype=np.float32)

    for i in range(L):
        nbr_a = atom_tree.query_ball_point(ctrs[i], 12.0)
        if len(nbr_a) >= 5:
            v = ctrs[i] - all_atoms[nbr_a].mean(axis=0)
            normals[i] = v / (float(np.linalg.norm(v)) + 1e-6)
        else:
            normals[i] = sc_unit[i]

        nbr_ca = [j for j in ca_tree.query_ball_point(cas[i], 13.0) if j != i]
        if nbr_ca:
            dv = cas[nbr_ca] - cas[i]
            proj = dv @ sc_unit[i]
            hse_up[i] = np.tanh(float(np.sum(proj >= 0.0)) / 18.0)
            hse_dn[i] = np.tanh(float(np.sum(proj < 0.0)) / 18.0)
            d_ca = np.linalg.norm(dv, axis=1)
            in10 = d_ca <= 10.0
            if np.sum(in10) >= 3:
                dv10 = dv[in10]
                d10 = d_ca[in10] + 1e-6
                kappa = float(np.mean((dv10 @ normals[i]) / d10))
                curv[i] = float(0.5 + 0.5 * np.tanh(2.5 * kappa))
                pts = np.vstack([dv10, np.zeros((1, 3), dtype=np.float32)])
                pts_c = pts - pts.mean(axis=0, keepdims=True)
                cov = (pts_c.T @ pts_c) / len(pts)
                ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
                plan[i] = float((ev[1] - ev[2]) / (ev[0] + 1e-6))

    ss_d4 = np.full(L, 0.45, dtype=np.float32)
    bend_cos = np.zeros(L, dtype=np.float32)
    for i in range(1, L - 1):
        v1, v2 = cas[i] - cas[i - 1], cas[i + 1] - cas[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-4 and n2 > 1e-4:
            bend_cos[i] = float(np.dot(v1, v2) / (n1 * n2))
        if 2 <= i < L - 2:
            d4 = float(np.linalg.norm(cas[i + 2] - cas[i - 2]))
            ss_d4[i] = float(np.clip((d4 - 4.5) / 9.5, 0.0, 1.0))

    com = cas.mean(axis=0, keepdims=True)
    r_com = np.linalg.norm(cas - com, axis=1)
    r_rel = r_com / (float(np.percentile(r_com, 90.0)) + 1e-5)
    seq_term = np.tanh(np.minimum(np.arange(L), (L - 1) - np.arange(L)).astype(np.float32) / 20.0)

    feats18 = np.column_stack([
        q, h - 0.5, prop - 0.5, hb - 0.3, aro,
        burials, hse_up, hse_dn,
        curv - 0.5, plan - 0.35,
        ss_d4 - 0.45, bend_cos,
        r_rel - 0.7, seq_term - 0.5,
    ]).astype(np.float32)
    return feats18, normals.astype(np.float32), sc_unit.astype(np.float32)


def build_test315_geometry_records():
    geo_cache = os.path.join(SPLIT_DIR, "Test_315_geo.pt")
    if os.path.isfile(geo_cache):
        recs = torch.load(geo_cache, map_location="cpu", weights_only=False)
        print(f"[GEO] Loaded cached Test_315 geometry ({len(recs)} chains) from '{geo_cache}'.")
        return recs

    fa_path = download_test315_fasta()
    entries = parse_graphppis_fasta(fa_path)
    tot_r = sum(len(x["labels"]) for x in entries)
    tot_p = sum(int(x["labels"].sum()) for x in entries)
    print(f"  [PARSED] Test_315   | Chains: {len(entries):3d} | Residues: {tot_r:6d} | Positives: {tot_p:5d} ({100.0 * tot_p / tot_r:.2f}%)")

    path_map, failed = download_all_structures(entries)
    if failed:
        print(f"  [WARN] Initial RCSB download failed for {len(failed)} PDBs: {failed[:10]}")

    t0 = time.time()
    records, skipped, low_cov = [], [], []
    for idx, e in enumerate(entries, start=1):
        spath = path_map.get(e["pdb_id"])
        if spath is None:
            skipped.append((e["raw_id"], "no_structure"))
            continue

        sdata = parse_chain_from_pdb(spath, e["chain_id"]) if spath.endswith(".pdb") else parse_chain_from_cif(spath, e["chain_id"])
        # Automatic .cif fallback if chain missing from .pdb (common for large complexes)
        if sdata is None and spath.endswith(".pdb"):
            cif_p = download_structure(e["pdb_id"], force_cif=True)
            if cif_p is not None:
                sdata = parse_chain_from_cif(cif_p, e["chain_id"])
        if sdata is None:
            skipped.append((e["raw_id"], "chain_not_found"))
            continue

        cas, ctrs, cbs, resolved, res_frac = align_fasta_to_structure(e["seq"], sdata)
        if res_frac < 0.70:
            low_cov.append((e["raw_id"], round(res_frac, 3)))

        feats18, normals, sc_unit = compute_monomer_18d_features_and_vectors(
            e["seq"], cas, ctrs, cbs, sdata["all_atoms"]
        )
        records.append({
            "id": e["raw_id"],
            "pdb_id": e["pdb_id"],
            "chain_id": e["chain_id"],
            "seq": e["seq"],
            "labels": torch.tensor(e["labels"], dtype=torch.int8),
            "cas": torch.tensor(cas, dtype=torch.float32),
            "ctrs": torch.tensor(ctrs, dtype=torch.float32),
            "normals": torch.tensor(normals, dtype=torch.float32),
            "sc_unit": torch.tensor(sc_unit, dtype=torch.float32),
            "resolved": torch.tensor(resolved, dtype=torch.float32),
            "feats18": torch.tensor(feats18, dtype=torch.float32),
        })
        if idx % 60 == 0 or idx == len(entries):
            print(f"  [GEO Test_315] {idx:03d}/{len(entries)} parsed | elapsed: {time.time() - t0:.1f}s")

    print(f"  [GEO Test_315] DONE | Chains: {len(records)}/{len(entries)} | Skipped: {len(skipped)} | <70% cov: {len(low_cov)}")
    if skipped:
        print(f"    Skipped: {skipped[:15]}")
    torch.save(records, geo_cache)
    return records


# ==============================================================================
# 3. Memory-Safe ESM-2 650M Extraction with Auto-Resume Checkpointing Every 50
# ==============================================================================
def embed_esm2_650m(seq: str, tokenizer, model, device, max_len: int = 800) -> np.ndarray:
    clean_seq = "".join(c if c in VALID_AA else "X" for c in seq.upper())
    L = len(clean_seq)
    with torch.inference_mode():
        if L <= max_len:
            inp = tokenizer(clean_seq, return_tensors="pt", add_special_tokens=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            out = model(**inp).last_hidden_state[0][1:L + 1].to(torch.float16).cpu().numpy()
            assert out.shape[0] == L
            return out

        stride = 550
        D = model.config.hidden_size
        acc = np.zeros((L, D), dtype=np.float32)
        cnt = np.zeros((L, 1), dtype=np.float32)
        st = 0
        while st < L:
            en = min(L, st + max_len)
            sub = clean_seq[st:en]
            inp = tokenizer(sub, return_tensors="pt", add_special_tokens=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            acc[st:en] += model(**inp).last_hidden_state[0][1:len(sub) + 1].float().cpu().numpy()
            cnt[st:en] += 1.0
            if en == L:
                break
            st += stride
        return (acc / np.maximum(cnt, 1.0)).astype(np.float16)


def atomic_torch_save(obj, target_path: str):
    tmp_path = target_path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def embed_split_with_resume(split_name: str, geo_records, tokenizer, model, device, ckpt_every: int = 50):
    final_path = os.path.join(SPLIT_DIR, f"{split_name}_esm650m.pt")
    partial_path = os.path.join(SPLIT_DIR, f"{split_name}_esm650m.partial.pt")

    if os.path.isfile(final_path):
        mb = os.path.getsize(final_path) / (1024 * 1024)
        print(f"  [{split_name:<9}] Already complete -> '{final_path}' ({mb:.1f} MB). Skipping!")
        return

    done_records = []
    if os.path.isfile(partial_path):
        done_records = torch.load(partial_path, map_location="cpu", weights_only=False)
        print(f"  [{split_name:<9}] Resuming from checkpoint: {len(done_records)}/{len(geo_records)} chains done.")

    start_i = len(done_records)
    t0 = time.time()
    n_tot = len(geo_records)

    for idx in range(start_i, n_tot):
        rec = dict(geo_records[idx])
        esm_fp16 = embed_esm2_650m(rec["seq"], tokenizer, model, device)
        rec["esm"] = torch.from_numpy(esm_fp16).contiguous()
        done_records.append(rec)

        done_cnt = idx + 1
        if done_cnt % 15 == 0 or done_cnt == n_tot:
            elapsed = time.time() - t0
            rate = (done_cnt - start_i) / max(elapsed, 1e-3)
            eta_m = (n_tot - done_cnt) / max(rate, 1e-4) / 60.0
            print(f"  [{split_name:<9}] {done_cnt:03d}/{n_tot} ({rec['id']}) | {elapsed:6.1f}s | ETA: {eta_m:4.1f} min")

        if done_cnt % ckpt_every == 0 and done_cnt < n_tot:
            atomic_torch_save(done_records, partial_path)
            gc.collect()

    payload = {
        "split_name": split_name,
        "esm_model_name": MODEL_NAME,
        "esm_dim": int(model.config.hidden_size),
        "records": done_records,
    }
    atomic_torch_save(payload, final_path)
    if os.path.isfile(partial_path):
        os.remove(partial_path)

    mb = os.path.getsize(final_path) / (1024 * 1024)
    n_res = sum(len(r["labels"]) for r in done_records)
    n_pos = sum(int(r["labels"].sum().item()) for r in done_records)
    print(f"  ✅ [{split_name:<9}] SAVED '{final_path}' ({mb:.1f} MB) | Chains: {len(done_records)} | Res: {n_res} (Pos {100.0 * n_pos / max(1, n_res):.2f}%)")

    del done_records, payload
    gc.collect()


def main():
    t_all = time.time()
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)

    print("=" * 116)
    print(f"STEP 9A (DRIVE D:): BUILDING ESM-2 650M BENCHMARK (Train_335 / Test_60 / UBtest_31 / Test_315)")
    print(f"  HF_HOME  = {os.environ['HF_HOME']}")
    print(f"  WORK_DIR = {WORK_DIR}")
    print("=" * 116)

    # 1. Load exact aligned geometries for Train_335, Test_60, UBtest_31 from Step 6 cache (strip old 150M esm immediately)
    if not os.path.isfile(PREV_150M_CACHE):
        raise FileNotFoundError(f"Expected Step 6 cache at '{PREV_150M_CACHE}'")

    print(f"\n[1/3] Loading exact Step-6 geometries for Train_335, Test_60, UBtest_31 (zero writes to C:)...")
    raw_150 = torch.load(PREV_150M_CACHE, map_location="cpu", weights_only=False)
    split_geos = {}
    for sp in ("Train_335", "Test_60", "UBtest_31"):
        cleaned = []
        for r in raw_150[sp]:
            rc = {k: v for k, v in r.items() if k != "esm"}
            cleaned.append(rc)
        split_geos[sp] = cleaned
        print(f"  [REUSED] {sp:<10} | Chains: {len(cleaned):3d} | Residues: {sum(len(x['labels']) for x in cleaned)}")
    del raw_150
    gc.collect()

    # 2. Download & compute 18D monomer geometry for official Test_315 on Drive D:
    print("\n[2/3] Preparing official Test_315 benchmark (FASTA + RCSB structures + 18D monomer geometry on D:)...")
    split_geos["Test_315"] = build_test315_geometry_records()
    gc.collect()

    # 3. Check if all 4 splits are already embedded before loading the 2.6 GB model
    pending = [sp for sp in ("Test_60", "UBtest_31", "Train_335", "Test_315")
               if not os.path.isfile(os.path.join(SPLIT_DIR, f"{sp}_esm650m.pt"))]

    if not pending:
        print("\n[3/3] All 4 ESM-2 650M splits are already cached on D:!")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n[3/3] Loading {MODEL_NAME} into '{os.environ['HF_HOME']}' on {device} (~2.6 GB download on first run)...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
        print(f"  [MODEL] Loaded {MODEL_NAME} | Hidden dim: {model.config.hidden_size}")

        # Process smaller evaluation splits first so you see progress immediately, then Train_335 & Test_315
        for sp in pending:
            print(f"\n[EMBED] Extracting ESM-2 650M for {sp} ({len(split_geos[sp])} chains)...")
            embed_split_with_resume(sp, split_geos[sp], tokenizer, model, device, ckpt_every=50)
            split_geos[sp] = None
            gc.collect()

    print("\n" + "=" * 116)
    print(f"✅ STEP 9A COMPLETE in {(time.time() - t_all) / 60.0:.1f} min! All 4 splits ready in '{SPLIT_DIR}'")
    for sp in ("Train_335", "Test_60", "UBtest_31", "Test_315"):
        p = os.path.join(SPLIT_DIR, f"{sp}_esm650m.pt")
        mb = os.path.getsize(p) / (1024 * 1024) if os.path.isfile(p) else 0.0
        print(f"   - {sp:<10}: {p} ({mb:.1f} MB)")
    print("   Next: Step 9B — Train & Evaluate SurfPLM-EGNN-Compact+ (ESM-2 650M) on Test_60, UBtest_31 & Test_315!")
    print("=" * 116)


if __name__ == "__main__":
    main()
