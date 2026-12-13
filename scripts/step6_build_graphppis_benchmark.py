import os
import re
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
# Configuration
# ==============================================================================
MODEL_NAME = "facebook/esm2_t30_150M_UR50D"
FASTA_DIR = "graphppis_fasta"
PDB_DIR = "graphppis_pdb_cache"
OUT_CACHE = "graphppis_benchmark_esm150m.pt"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K", "SEP": "S", "TPO": "T", "PTR": "Y",
}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}

# Physicochemical residue scales (strictly sequence/monomer-only, zero MSA)
CHARGE_1 = {
    "ARG": 1.0, "LYS": 1.0, "HIS": 0.25, "ASP": -1.0, "GLU": -1.0,
    "R": 1.0, "K": 1.0, "H": 0.25, "D": -1.0, "E": -1.0,
}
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
# 1. Auto-Download Official GraphPPIS FASTA Benchmark Splits
# ==============================================================================
def fetch_url_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SurfPLM-EGNN/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_graphppis_fastas():
    os.makedirs(FASTA_DIR, exist_ok=True)
    needed = {
        "Train_335": ["Train_335.fa", "Train_335.fasta"],
        "Test_60":   ["Test_60.fa", "Test_60.fasta"],
        "UBtest_31": ["UBtest_31.fa", "UBtest_31.fasta", "UBtest_31-6.fa"],
    }

    # Check if already downloaded locally
    local_paths = {}
    for split, names in needed.items():
        for nm in names:
            p = os.path.join(FASTA_DIR, nm)
            if os.path.isfile(p) and os.path.getsize(p) > 500:
                local_paths[split] = p
                break
    if len(local_paths) == len(needed):
        print(f"[FASTA] Using existing cached GraphPPIS files in '{FASTA_DIR}/'.")
        return local_paths

    # Query GitHub directory listing for exact filenames in biomed-AI/GraphPPIS/Dataset
    repo_files = {}
    for branch in ("master", "main"):
        api_url = f"https://api.github.com/repos/biomed-AI/GraphPPIS/contents/Dataset?ref={branch}"
        try:
            listing = json.loads(fetch_url_bytes(api_url, timeout=20).decode("utf-8"))
            for item in listing:
                if item.get("download_url"):
                    repo_files[item["name"]] = item["download_url"]
            if repo_files:
                print(f"[FASTA] Found {len(repo_files)} files in biomed-AI/GraphPPIS/Dataset ({branch}): {sorted(repo_files.keys())}")
                break
        except Exception:
            continue

    # Direct raw URL fallbacks if GitHub API rate-limits
    fallback_bases = [
        "https://raw.githubusercontent.com/biomed-AI/GraphPPIS/master/Dataset/",
        "https://raw.githubusercontent.com/biomed-AI/GraphPPIS/main/Dataset/",
    ]

    for split, candidates in needed.items():
        if split in local_paths:
            continue
        downloaded = False
        # First check exact/prefix match from repo_files
        for cand in candidates:
            if cand in repo_files:
                data = fetch_url_bytes(repo_files[cand], timeout=30)
                out_p = os.path.join(FASTA_DIR, cand)
                with open(out_p, "wb") as f:
                    f.write(data)
                local_paths[split] = out_p
                downloaded = True
                break
        if not downloaded:
            for rname, rurl in repo_files.items():
                if rname.lower().startswith(split.lower()) and (rname.endswith(".fa") or rname.endswith(".fasta")):
                    data = fetch_url_bytes(rurl, timeout=30)
                    out_p = os.path.join(FASTA_DIR, rname)
                    with open(out_p, "wb") as f:
                        f.write(data)
                    local_paths[split] = out_p
                    downloaded = True
                    break
        if not downloaded:
            for base in fallback_bases:
                for cand in candidates:
                    try:
                        data = fetch_url_bytes(base + cand, timeout=30)
                        if len(data) > 500:
                            out_p = os.path.join(FASTA_DIR, cand)
                            with open(out_p, "wb") as f:
                                f.write(data)
                            local_paths[split] = out_p
                            downloaded = True
                            break
                    except Exception:
                        continue
                if downloaded:
                    break
        if not downloaded:
            raise RuntimeError(f"Could not download {split} from biomed-AI/GraphPPIS/Dataset.")
        print(f"  [FASTA] Downloaded {split} -> {local_paths[split]}")

    return local_paths


def parse_graphppis_fasta(fasta_path: str):
    """
    Parses 3-line GraphPPIS FASTA format:
      >PDB_CHAIN  (or >PDBCHAIN)
      SEQUENCE
      010010...
    """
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
        labels = np.array([int(ch) for ch in lab_str], dtype=np.int64)

        # Parse PDB code (4 chars) and chain ID (case preserved)
        m = re.match(r"^([A-Za-z0-9]{4})[_\-:]?([A-Za-z0-9]+)$", raw_id)
        if not m:
            raise ValueError(f"Unrecognized GraphPPIS ID format: {raw_id}")
        pdb_id = m.group(1).upper()
        chain_id = m.group(2)

        entries.append({
            "raw_id": raw_id,
            "pdb_id": pdb_id,
            "chain_id": chain_id,
            "seq": seq,
            "labels": labels,
        })
    return entries


# ==============================================================================
# 2. Parallel RCSB Structure Downloader (.pdb with .cif fallback)
# ==============================================================================
def ensure_structure_file(pdb_id: str):
    pdb_up = pdb_id.upper()
    pdb_path = os.path.join(PDB_DIR, f"{pdb_up}.pdb")
    cif_path = os.path.join(PDB_DIR, f"{pdb_up}.cif")
    if os.path.isfile(pdb_path) and os.path.getsize(pdb_path) > 500:
        return pdb_path
    if os.path.isfile(cif_path) and os.path.getsize(cif_path) > 500:
        return cif_path

    # Reuse Paper 1 PDB caches if already present on disk
    for extra_dir in (
        r"C:\Users\Faradars\Desktop\Qmasif-Last-Version\pdb_cache",
        r"C:\Users\Faradars\Desktop\Qmasif-Last-Version\pdb_cache_ext",
    ):
        for cand in (f"{pdb_up}.pdb", f"{pdb_up.lower()}.pdb"):
            p = os.path.join(extra_dir, cand)
            if os.path.isfile(p) and os.path.getsize(p) > 500:
                return p

    # Try RCSB PDB format first
    for ext, url in (
        ("pdb", f"https://files.rcsb.org/download/{pdb_up}.pdb"),
        ("cif", f"https://files.rcsb.org/download/{pdb_up}.cif"),
    ):
        try:
            data = fetch_url_bytes(url, timeout=30)
            if len(data) > 500:
                out_p = os.path.join(PDB_DIR, f"{pdb_up}.{ext}")
                with open(out_p, "wb") as f:
                    f.write(data)
                return out_p
        except Exception:
            continue
    return None


def download_all_structures(all_entries):
    os.makedirs(PDB_DIR, exist_ok=True)
    unique_pdbs = sorted(set(e["pdb_id"] for e in all_entries))
    t0 = time.time()
    path_map = {}
    failed = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        fut_to_pdb = {ex.submit(ensure_structure_file, pid): pid for pid in unique_pdbs}
        done_cnt = 0
        for fut in as_completed(fut_to_pdb):
            pid = fut_to_pdb[fut]
            res = fut.result()
            if res is None:
                failed.append(pid)
            else:
                path_map[pid] = res
            done_cnt += 1
            if done_cnt % 60 == 0 or done_cnt == len(unique_pdbs):
                print(f"  [RCSB] Structures ready: {done_cnt}/{len(unique_pdbs)} | failed: {len(failed)} | elapsed: {time.time() - t0:.1f}s")
    return path_map, failed


# ==============================================================================
# 3. Single-Chain Parser (.pdb & .cif) + Exact Sequence-to-Structure Alignment
# ==============================================================================
def parse_chain_from_pdb(pdb_path: str, target_chain: str):
    """
    Parses ONLY the requested monomer chain from Model 1 of a .pdb file (zero partner atoms).
    """
    def read_chains():
        chains = {}
        with open(pdb_path, "r", errors="ignore") as f:
            for line in f:
                if line.startswith("ENDMDL"):
                    break
                if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                    continue
                alt = line[16]
                if alt not in (" ", "A", "1"):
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
                res_key = (int(line[22:26]), line[26])
                try:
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
        return chains

    chains = read_chains()
    chosen_key = None
    if target_chain in chains:
        chosen_key = target_chain
    else:
        for k in chains:
            if k.upper() == target_chain.upper():
                chosen_key = k
                break
    if chosen_key is None and len(chains) == 1:
        chosen_key = list(chains.keys())[0]
    if chosen_key is None:
        return None

    res_map = chains[chosen_key]
    keys = sorted(res_map.keys())
    seq_chars, cas, ctrs, cbs, all_atoms = [], [], [], [], []
    for rk in keys:
        r = res_map[rk]
        if len(r["atoms"]) == 0:
            continue
        ca = r["CA"] if r["CA"] is not None else np.mean(r["atoms"], axis=0)
        ctr = ca if (r["aa"] == "G" or len(r["sc_atoms"]) == 0) else np.mean(r["sc_atoms"], axis=0)
        # Impute virtual CB if missing (e.g., GLY) using standard tetrahedral backbone geometry
        if r["CB"] is not None:
            cb = r["CB"]
        elif r["N"] is not None and r["C"] is not None:
            b = ca - r["N"]
            c = r["C"] - ca
            a = np.cross(b, c)
            cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca
        else:
            cb = ctr
        seq_chars.append(r["aa"])
        cas.append(ca)
        ctrs.append(ctr)
        cbs.append(cb)
        all_atoms.extend(r["atoms"])

    if len(seq_chars) == 0:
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
            b = ca - n_xyz
            c = c_xyz - ca
            a = np.cross(b, c)
            cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca
        else:
            cb = ctr
        seq_chars.append(aa)
        cas.append(ca)
        ctrs.append(ctr)
        cbs.append(cb)
        all_atoms.extend(atoms)

    if len(seq_chars) == 0:
        return None
    return {
        "seq": "".join(seq_chars),
        "cas": np.asarray(cas, dtype=np.float32),
        "ctrs": np.asarray(ctrs, dtype=np.float32),
        "cbs": np.asarray(cbs, dtype=np.float32),
        "all_atoms": np.asarray(all_atoms, dtype=np.float32),
    }


def align_fasta_to_structure(fasta_seq: str, struct_data: dict):
    """
    Maps every residue 0..L-1 in the official GraphPPIS FASTA sequence onto its exact PDB residue index.
    Unmodeled residues (missing density in crystal) are linearly interpolated and flagged via is_resolved=0.
    """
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
        # Interpolate any missing residues cleanly from nearest resolved sequence neighbors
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

    cas = fill_coords(struct_data["cas"])
    ctrs = fill_coords(struct_data["ctrs"])
    cbs = fill_coords(struct_data["cbs"])
    return cas, ctrs, cbs, resolved.astype(np.float32), res_frac


# ==============================================================================
# 4. Rich 18-Channel Monomer-Only Biophysical & 3D Geometric Features (No MSA/DSSP)
# ==============================================================================
def compute_monomer_18d_features_and_vectors(seq: str, cas: np.ndarray, ctrs: np.ndarray, cbs: np.ndarray, all_atoms: np.ndarray, resolved: np.ndarray):
    """
    Computes strictly E(3)-invariant 18-dim node features + O(3)-equivariant unit vectors (outward normal & CB-CA):
      0..4  : physicochemical (charge, hydro_kd, iface_prop, hbond_cap, aromatic)
      5..9  : multi-scale heavy-atom burial at 8A, 10A, 12A, 16A, 20A (continuous RSA/depth profile)
      10..11: Half-Sphere Exposure HSE-up & HSE-down within 13A (distinguishes pockets, flat patches, tips, core!)
      12..13: signed 10A surface curvature & 10A PCA planarity
      14..15: local backbone geometry (CA(i-2)<->CA(i+2) SS proxy, CA bend angle cos)
      16..17: inverse distance to monomer COM (exposure radius) & relative sequence terminus distance
    """
    L = len(seq)
    atom_tree = cKDTree(all_atoms)
    ca_tree = cKDTree(cas)

    # 1. Physicochemical scalars [L, 5]
    q = np.array([CHARGE_1.get(a, 0.0) for a in seq], dtype=np.float32)
    h = np.array([(HYDRO_KD.get(a, 0.0) + 4.5) / 9.0 for a in seq], dtype=np.float32)
    prop = np.array([IFACE_PROP.get(a, 0.45) for a in seq], dtype=np.float32)
    hb = np.array([HBOND_CAP.get(a, 0.0) for a in seq], dtype=np.float32)
    aro = np.array([AROMATIC.get(a, 0.0) for a in seq], dtype=np.float32)

    # 2. Multi-scale heavy-atom burial counts normalized by expected sphere scale [L, 5]
    radii_scales = [(8.0, 25.0), (10.0, 50.0), (12.0, 85.0), (16.0, 180.0), (20.0, 320.0)]
    burials = []
    for rad, norm_c in radii_scales:
        cnt = np.array([len(atom_tree.query_ball_point(c, rad)) for c in ctrs], dtype=np.float32)
        burials.append(np.tanh(cnt / norm_c))
    burials = np.stack(burials, axis=-1)  # [L, 5]

    # 3. O(3)-equivariant outward surface normals & sidechain orientation vectors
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

        # Half-Sphere Exposure (13A CA neighbors split by plane perpendicular to sc_unit / outward normal)
        nbr_ca = ca_tree.query_ball_point(cas[i], 13.0)
        nbr_ca = [j for j in nbr_ca if j != i]
        if nbr_ca:
            dv = cas[nbr_ca] - cas[i]
            proj = dv @ sc_unit[i]
            hse_up[i] = np.tanh(float(np.sum(proj >= 0.0)) / 18.0)
            hse_dn[i] = np.tanh(float(np.sum(proj < 0.0)) / 18.0)

            # Signed 10A local curvature + PCA planarity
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

    # 4. Backbone local geometry (secondary structure proxy & bend angle)
    ss_d4 = np.full(L, 0.45, dtype=np.float32)
    bend_cos = np.zeros(L, dtype=np.float32)
    for i in range(1, L - 1):
        v1 = cas[i] - cas[i - 1]
        v2 = cas[i + 1] - cas[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-4 and n2 > 1e-4:
            bend_cos[i] = float(np.dot(v1, v2) / (n1 * n2))
        if 2 <= i < L - 2:
            d4 = float(np.linalg.norm(cas[i + 2] - cas[i - 2]))
            ss_d4[i] = float(np.clip((d4 - 4.5) / 9.5, 0.0, 1.0))

    # 5. Global monomer radial position & sequence terminus proximity
    com = cas.mean(axis=0, keepdims=True)
    r_com = np.linalg.norm(cas - com, axis=1)
    r_rel = r_com / (float(np.percentile(r_com, 90.0)) + 1e-5)
    seq_term = np.minimum(np.arange(L), (L - 1) - np.arange(L)).astype(np.float32)
    seq_term = np.tanh(seq_term / 20.0)

    feats18 = np.column_stack([
        q, h - 0.5, prop - 0.5, hb - 0.3, aro,
        burials,
        hse_up, hse_dn,
        curv - 0.5, plan - 0.35,
        ss_d4 - 0.45, bend_cos,
        r_rel - 0.7, seq_term - 0.5,
    ]).astype(np.float32)

    return feats18, normals.astype(np.float32), sc_unit.astype(np.float32)


@torch.no_grad()
def embed_esm2(seq: str, tokenizer, model, device, max_len: int = 1000) -> np.ndarray:
    L = len(seq)
    if L <= max_len:
        inp = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        out = model(**inp).last_hidden_state[0][1:L + 1].float().cpu().numpy()
        return out
    stride = 700
    D = model.config.hidden_size
    acc = np.zeros((L, D), dtype=np.float32)
    cnt = np.zeros((L, 1), dtype=np.float32)
    st = 0
    while st < L:
        en = min(L, st + max_len)
        sub = seq[st:en]
        inp = tokenizer(sub, return_tensors="pt", add_special_tokens=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        acc[st:en] += model(**inp).last_hidden_state[0][1:len(sub) + 1].float().cpu().numpy()
        cnt[st:en] += 1.0
        if en == L:
            break
        st += stride
    return acc / np.maximum(cnt, 1.0)


def process_split(split_name, entries, path_map, tokenizer, model, device):
    records = []
    skipped = []
    low_cov = []
    t0 = time.time()

    for idx, e in enumerate(entries, start=1):
        spath = path_map.get(e["pdb_id"])
        if spath is None:
            skipped.append((e["raw_id"], "no_structure"))
            continue
        sdata = parse_chain_from_pdb(spath, e["chain_id"]) if spath.endswith(".pdb") else parse_chain_from_cif(spath, e["chain_id"])
        if sdata is None:
            skipped.append((e["raw_id"], "chain_not_found"))
            continue

        cas, ctrs, cbs, resolved, res_frac = align_fasta_to_structure(e["seq"], sdata)
        if res_frac < 0.70:
            low_cov.append((e["raw_id"], round(res_frac, 3)))

        feats18, normals, sc_unit = compute_monomer_18d_features_and_vectors(
            e["seq"], cas, ctrs, cbs, sdata["all_atoms"], resolved
        )
        esm = embed_esm2(e["seq"], tokenizer, model, device)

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
            "esm": torch.tensor(esm, dtype=torch.float16),
        })

        if idx % 30 == 0 or idx == len(entries):
            print(f"  [{split_name}] {idx:03d}/{len(entries)} processed ({e['raw_id']}) | elapsed: {time.time() - t0:.1f}s")

    n_res = sum(len(r["labels"]) for r in records)
    n_pos = sum(int(r["labels"].sum().item()) for r in records)
    print(f"  [{split_name}] DONE | Chains: {len(records)}/{len(entries)} | Residues: {n_res} (Pos: {n_pos}, {100.0 * n_pos / max(1, n_res):.2f}%) | Skipped: {len(skipped)} | <70% cov: {len(low_cov)}")
    if skipped:
        print(f"    Skipped details: {skipped[:10]}")
    return records


def main():
    t_all = time.time()
    print("=" * 110)
    print(f"STEP 6: BUILDING OFFICIAL GraphPPIS BENCHMARK (Train_335 / Test_60 / UBtest_31) + {MODEL_NAME}")
    print("=" * 110)

    fasta_paths = download_graphppis_fastas()
    splits_entries = {sp: parse_graphppis_fasta(p) for sp, p in fasta_paths.items()}
    for sp, ent in splits_entries.items():
        tot_r = sum(len(x["labels"]) for x in ent)
        tot_p = sum(int(x["labels"].sum()) for x in ent)
        print(f"  [PARSED] {sp:<10} | Chains: {len(ent):3d} | Residues: {tot_r:6d} | Positives: {tot_p:5d} ({100.0 * tot_p / tot_r:.2f}%)")

    print("\n[RCSB] Downloading/verifying all unique PDB structures in parallel...")
    all_ent = [x for lst in splits_entries.values() for x in lst]
    path_map, failed = download_all_structures(all_ent)
    if failed:
        print(f"  [WARN] Failed PDB downloads ({len(failed)}): {failed[:15]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[MODEL] Loading cached {MODEL_NAME} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    payload = {
        "esm_model_name": MODEL_NAME,
        "esm_dim": int(model.config.hidden_size),
    }
    for sp in ("Train_335", "Test_60", "UBtest_31"):
        print(f"\n[BUILD] Processing {sp}...")
        payload[sp] = process_split(sp, splits_entries[sp], path_map, tokenizer, model, device)

    torch.save(payload, OUT_CACHE)
    mb = os.path.getsize(OUT_CACHE) / (1024 * 1024)
    print("\n" + "=" * 110)
    print(f"✅ SAVED OFFICIAL BENCHMARK CACHE: '{OUT_CACHE}' ({mb:.1f} MB) in {time.time() - t_all:.1f}s!")
    print("   Next: Step 7 — Train & Evaluate SurfPLM-EGNN on Train_335 -> Test_60 & UBtest_31!")
    print("=" * 110)


if __name__ == "__main__":
    main()