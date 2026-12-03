"""Build two-state human/mammalian Nav cryo-EM table (Inactivated 6J8E/7DTD/8FHD/7W9K/6J8G vs Open 7FBS + Blocker 8THG)."""

from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

PDB_GLOBAL_RESOLUTION_A: dict[str, float] = {
    "6J8E": 3.00,  # Human Nav1.2 (SCN2A) fast-inactivated (Pan et al., Science 2019, EMD-9781)
    "7DTD": 3.30,  # Human Nav1.1 (SCN1A) fast-inactivated (Pan et al., Nature 2021)
    "8FHD": 3.10,  # Human Nav1.6 (SCN8A) fast-inactivated (Fan et al., Nat Commun 2023)
    "7W9K": 2.20,  # Human Nav1.7 (SCN9A) 2.2 A resolving CTD EF-hand latch (Huang et al., PNAS 2022)
    "6J8G": 3.20,  # Human Nav1.7 (SCN9A) toxin-bound (Shen et al., Science 2019)
    "7FBS": 3.40,  # Open-pore Nav1.5-QQQ (IFM->QQQ open gate, Jiang et al., Cell 2021)
    "8THG": 2.90,  # Human Nav1.7 bound to persistent-Na+ blocker Riluzole (Huang et al., PNAS 2023)
}


def load_uniprot_sequences() -> dict[str, str]:
    target_uids = {"Q99250", "P35498", "Q9UQD0", "Q15858", "P15389"}
    seqs: dict[str, str] = {}
    for shard in (
        "data/train-00000-of-00001-20760e7ed8f9d083.parquet",
        "data/test-00000-of-00001-8ac8dbd0650934e1.parquet",
    ):
        p = hf_hub_download("wesleywt/uniprot_sprot", shard, repo_type="dataset")
        t = pq.read_table(p)
        for i in range(t.num_rows):
            uid = t["uniprot_id"][i].as_py()
            if uid in target_uids:
                seqs[uid] = t["sequences"][i].as_py()
    return seqs


def parse_pdb_ca_chain(
    pdb_gz_path: Path, chain_id: str = "A"
) -> dict[int, tuple[str, np.ndarray, float]]:
    """Return mapping `1_based_resnum -> (aa1, xyz_ca, b_factor)`."""
    residues: dict[int, tuple[str, np.ndarray, float]] = {}
    with gzip.open(pdb_gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if (
                line.startswith("ATOM  ")
                and line[21] == chain_id
                and line[12:16].strip() == "CA"
            ):
                altloc = line[16]
                if altloc not in (" ", "A"):
                    continue
                rnum = int(line[22:26])
                aa = AA3_TO_1.get(line[17:20].strip(), "X")
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
                bfac = float(line[60:66])
                residues[rnum] = (aa, xyz, bfac)
    return residues


def parse_pdb_hetatm_centroid(pdb_gz_path: Path, resname: str) -> np.ndarray:
    """Extract heavy-atom centroid for ligand `resname` in `pdb_gz_path`."""
    pts: list[list[float]] = []
    with gzip.open(pdb_gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("HETATM") and line[17:20].strip() == resname:
                pts.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not pts:
        raise ValueError(f"Ligand {resname} not found in {pdb_gz_path}")
    return np.mean(np.array(pts, dtype=np.float64), axis=0)


def global_needleman_wunsch(seq_a: str, seq_b: str) -> dict[int, int]:
    """Align `seq_a` (1-indexed) to `seq_b` (1-indexed) via banded Needleman-Wunsch."""
    n, m = len(seq_a), len(seq_b)
    band = max(220, abs(n - m) + 90)
    neg_inf = -10**9
    match_sc, mismatch_sc, gap_sc = 3, -1, -2

    dp = [[neg_inf] * (m + 1) for _ in range(n + 1)]
    trace = [bytearray(m + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for i in range(1, min(n, band) + 1):
        dp[i][0] = i * gap_sc
        trace[i][0] = 2
    for j in range(1, min(m, band) + 1):
        dp[0][j] = j * gap_sc
        trace[0][j] = 3

    for i in range(1, n + 1):
        ca = seq_a[i - 1]
        center_j = int((i * m) // max(1, n))
        j_lo = max(1, center_j - band)
        j_hi = min(m, center_j + band)
        row_cur = dp[i]
        row_prev = dp[i - 1]
        tr_cur = trace[i]
        for j in range(j_lo, j_hi + 1):
            sc = match_sc if ca == seq_b[j - 1] else mismatch_sc
            d_diag = row_prev[j - 1] + sc
            d_up = row_prev[j] + gap_sc
            d_left = row_cur[j - 1] + gap_sc
            if d_diag >= d_up and d_diag >= d_left:
                row_cur[j] = d_diag
                tr_cur[j] = 1
            elif d_up >= d_left:
                row_cur[j] = d_up
                tr_cur[j] = 2
            else:
                row_cur[j] = d_left
                tr_cur[j] = 3

    mapping: dict[int, int] = {}
    i, j = n, m
    while i > 0 or j > 0:
        t = trace[i][j]
        if t == 1:
            mapping[i] = j
            i -= 1
            j -= 1
        elif t == 2:
            i -= 1
        elif t == 3:
            j -= 1
        else:
            break
    return mapping


def kabsch_superpose(
    mobile_xyz: np.ndarray, target_xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute rigid-body rotation `R` and translation `t` mapping `mobile_xyz -> target_xyz`."""
    c_mob = mobile_xyz.mean(axis=0)
    c_tgt = target_xyz.mean(axis=0)
    p = mobile_xyz - c_mob
    q = target_xyz - c_tgt
    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    trans = c_tgt - c_mob @ rot.T
    fitted = mobile_xyz @ rot.T + trans
    rmsd = float(np.sqrt(np.mean(np.sum((fitted - target_xyz) ** 2, axis=1))))
    return rot, trans, rmsd


def estimate_local_resolution_a(global_res_a: float, b_factor: float) -> float:
    """Convert global cryo-EM FSC resolution + atomic B-factor ($B = 8\\pi^2 u^2$) into local resolution (A)."""
    u_rms = math.sqrt(max(0.0, b_factor) / (8.0 * math.pi * math.pi))
    u_core = math.sqrt(20.0 / (8.0 * math.pi * math.pi))
    local_res = global_res_a + 2.355 * max(0.0, u_rms - u_core)
    return round(local_res, 3)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pdb_dir = root / ".pdb_cache"
    seqs = load_uniprot_sequences()
    q99250 = seqs["Q99250"]  # Human Nav1.2 (SCN2A, 2005 aa)

    ca_6j8e = parse_pdb_ca_chain(pdb_dir / "6J8E.pdb.gz", "A")
    ca_7dtd = parse_pdb_ca_chain(pdb_dir / "7DTD.pdb.gz", "A")
    ca_8fhd = parse_pdb_ca_chain(pdb_dir / "8FHD.pdb.gz", "A")
    ca_7w9k = parse_pdb_ca_chain(pdb_dir / "7W9K.pdb.gz", "A")
    ca_6j8g = parse_pdb_ca_chain(pdb_dir / "6J8G.pdb.gz", "A")
    ca_7fbs = parse_pdb_ca_chain(pdb_dir / "7FBS.pdb.gz", "A")
    ca_8thg = parse_pdb_ca_chain(pdb_dir / "8THG.pdb.gz", "A")
    rlz_8thg_raw = parse_pdb_hetatm_centroid(pdb_dir / "8THG.pdb.gz", "657")

    map_12_11 = global_needleman_wunsch(q99250, seqs["P35498"])
    map_12_16 = global_needleman_wunsch(q99250, seqs["Q9UQD0"])
    map_12_17 = global_needleman_wunsch(q99250, seqs["Q15858"])
    map_12_15 = global_needleman_wunsch(q99250, seqs["P15389"])

    def fit_to_6j8e(
        paralog_ca: dict[int, tuple[str, np.ndarray, float]],
        map_12_to_p: dict[int, int],
        label: str,
    ) -> tuple[dict[int, tuple[np.ndarray, float]], np.ndarray, np.ndarray, float]:
        mob_pts, tgt_pts = [], []
        for r12, rp in map_12_to_p.items():
            if r12 in ca_6j8e and rp in paralog_ca and ca_6j8e[r12][2] < 42.0:
                mob_pts.append(paralog_ca[rp][1])
                tgt_pts.append(ca_6j8e[r12][1])
        rot, trans, rmsd = kabsch_superpose(np.array(mob_pts), np.array(tgt_pts))
        print(f"Superposed {label:<28} -> 6J8E ({len(mob_pts)} core CA): RMSD = {rmsd:.3f} A")
        transformed = {
            rp: (xyz @ rot.T + trans, bfac) for rp, (_, xyz, bfac) in paralog_ca.items()
        }
        return transformed, rot, trans, rmsd

    tr_7dtd, _, _, rmsd_7dtd = fit_to_6j8e(ca_7dtd, map_12_11, "7DTD (hNav1.1 Inact 3.3A)")
    tr_8fhd, _, _, rmsd_8fhd = fit_to_6j8e(ca_8fhd, map_12_16, "8FHD (hNav1.6 Inact 3.1A)")
    tr_7w9k, _, _, rmsd_7w9k = fit_to_6j8e(ca_7w9k, map_12_17, "7W9K (hNav1.7 Inact 2.2A)")
    tr_6j8g, _, _, rmsd_6j8g = fit_to_6j8e(ca_6j8g, map_12_17, "6J8G (hNav1.7 Inact 3.2A)")
    tr_7fbs, _, _, rmsd_7fbs = fit_to_6j8e(ca_7fbs, map_12_15, "7FBS (rNav1.5-QQQ OPEN 3.4A)")
    _, rot_8thg, trans_8thg, rmsd_8thg = fit_to_6j8e(
        ca_8thg, map_12_17, "8THG (hNav1.7-Riluzole 2.9A)"
    )
    blocker_xyz = rlz_8thg_raw @ rot_8thg.T + trans_8thg

    # Build unified fast-inactivated + open-state map across Q99250 (1..2005)
    unified: dict[int, dict] = {}
    open_xyz_by_12: dict[int, np.ndarray] = {}

    for pos_1b in range(1, len(q99250) + 1):
        aa = q99250[pos_1b - 1]
        r11 = map_12_11.get(pos_1b)
        r16 = map_12_16.get(pos_1b)
        r17 = map_12_17.get(pos_1b)
        r15 = map_12_15.get(pos_1b)

        if r15 is not None and r15 in tr_7fbs:
            open_xyz_by_12[pos_1b] = tr_7fbs[r15][0]

        # Collect B-factors and local resolutions across all inactivated human Nav cryo-EM maps
        b_6j8e = round(float(ca_6j8e[pos_1b][2]), 2) if pos_1b in ca_6j8e else None
        b_7dtd = round(float(tr_7dtd[r11][1]), 2) if (r11 and r11 in tr_7dtd) else None
        b_8fhd = round(float(tr_8fhd[r16][1]), 2) if (r16 and r16 in tr_8fhd) else None
        b_7w9k = round(float(tr_7w9k[r17][1]), 2) if (r17 and r17 in tr_7w9k) else None
        b_6j8g = round(float(tr_6j8g[r17][1]), 2) if (r17 and r17 in tr_6j8g) else None

        inact_candidates: list[tuple[str, np.ndarray, float]] = []
        if pos_1b in ca_6j8e:
            inact_candidates.append(("6J8E", ca_6j8e[pos_1b][1], ca_6j8e[pos_1b][2]))
        if r17 and r17 in tr_7w9k:
            inact_candidates.append(("7W9K", tr_7w9k[r17][0], tr_7w9k[r17][1]))
        if r16 and r16 in tr_8fhd:
            inact_candidates.append(("8FHD", tr_8fhd[r16][0], tr_8fhd[r16][1]))
        if r11 and r11 in tr_7dtd:
            inact_candidates.append(("7DTD", tr_7dtd[r11][0], tr_7dtd[r11][1]))
        if r17 and r17 in tr_6j8g:
            inact_candidates.append(("6J8G", tr_6j8g[r17][0], tr_6j8g[r17][1]))

        if not inact_candidates:
            unified[pos_1b] = {
                "pos_1based": pos_1b,
                "wt_aa": aa,
                "resolved": False,
                "source_pdb": None,
                "paralog_nav17_pos": r17,
                "x": None,
                "y": None,
                "z": None,
                "b_factor": None,
                "b_factor_6j8e": None,
                "b_factor_7w9k": None,
                "b_factor_6j8g": None,
                "min_ensemble_b_factor": None,
                "local_res_a": None,
            }
            continue

        # Primary 3D coordinate prefers native 6J8E, then 2.2A 7W9K, then 8FHD/7DTD/6J8G;
        # Best local map resolution & B-factor takes the sharpest density across the human Nav ensemble!
        src_pdb, xyz, primary_b = inact_candidates[0]
        min_b = min(c[2] for c in inact_candidates)
        best_res = min(
            estimate_local_resolution_a(PDB_GLOBAL_RESOLUTION_A[c[0]], c[2])
            for c in inact_candidates
        )
        unified[pos_1b] = {
            "pos_1based": pos_1b,
            "wt_aa": aa,
            "resolved": True,
            "source_pdb": src_pdb,
            "paralog_nav17_pos": r17,
            "x": round(float(xyz[0]), 3),
            "y": round(float(xyz[1]), 3),
            "z": round(float(xyz[2]), 3),
            "b_factor": round(float(primary_b), 2),
            "b_factor_6j8e": b_6j8e,
            "b_factor_7w9k": b_7w9k,
            "b_factor_6j8g": b_6j8g,
            "min_ensemble_b_factor": round(float(min_b), 2),
            "local_res_a": best_res,
        }

    # Physical 3D centers in 6J8E reference frame
    deka_res = [384, 942, 1422, 1714]
    gate_res = [411, 975, 1469, 1765]
    c_deka = np.mean([[unified[r]["x"], unified[r]["y"], unified[r]["z"]] for r in deka_res], axis=0)
    c_gate = np.mean([[unified[r]["x"], unified[r]["y"], unified[r]["z"]] for r in gate_res], axis=0)
    pore_axis_vec = c_gate - c_deka
    pore_axis_len = float(np.linalg.norm(pore_axis_vec))
    pore_axis_unit = pore_axis_vec / pore_axis_len

    inact_structural_anchors = [
        1488, 1489, 1490, 1494, 1651, 1662,
        253, 872, 1336, 1658,
        1629, 1632, 1635, 1638, 1559, 1586,
        1794, 1808, 1829, 1857, 1869, 1886,
    ]
    inact_pts = np.array(
        [[unified[r]["x"], unified[r]["y"], unified[r]["z"]] for r in inact_structural_anchors if unified[r]["resolved"]]
    )

    vsd_structural_anchors = [
        163, 166, 173, 217, 220, 223, 226,
        788, 791, 798, 847, 850, 856,
        1251, 1254, 1261, 1311, 1314, 1317, 1320,
    ]
    vsd_pts = np.array(
        [[unified[r]["x"], unified[r]["y"], unified[r]["z"]] for r in vsd_structural_anchors if unified[r]["resolved"]]
    )

    all_inact_xyz = np.array(
        [[unified[r]["x"], unified[r]["y"], unified[r]["z"]] for r in range(1, len(q99250) + 1) if unified[r]["resolved"]]
    )
    all_open_xyz = np.array(list(open_xyz_by_12.values()))

    rows_out: list[dict] = []
    for pos_1b in range(1, len(q99250) + 1):
        rec = unified[pos_1b]
        if not rec["resolved"]:
            rec.update(
                {
                    "dist_deka_center_a": None,
                    "dist_pore_axis_a": None,
                    "dist_inactivation_pocket_a": None,
                    "dist_vsd_gating_center_a": None,
                    "dist_blocker_site_a": None,
                    "ca_packing_neighbors_10a": 0,
                    "resolved_in_open_7fbs": False,
                    "open_inact_ca_shift_a": None,
                    "ca_packing_open_10a": 0,
                    "delta_packing_inact_minus_open": 0,
                }
            )
            rows_out.append(rec)
            continue

        pt = np.array([rec["x"], rec["y"], rec["z"]], dtype=np.float64)
        d_deka = float(np.linalg.norm(pt - c_deka))
        proj = float(np.dot(pt - c_deka, pore_axis_unit))
        clamped_proj = float(np.clip(proj, -8.0, pore_axis_len + 6.0))
        closest_axis_pt = c_deka + clamped_proj * pore_axis_unit
        d_pore_axis = float(np.linalg.norm(pt - closest_axis_pt))

        d_inact = float(np.min(np.linalg.norm(inact_pts - pt, axis=1)))
        d_vsd = float(np.min(np.linalg.norm(vsd_pts - pt, axis=1)))
        d_blk = float(np.linalg.norm(pt - blocker_xyz))
        n_inact = int(np.sum(np.linalg.norm(all_inact_xyz - pt, axis=1) <= 10.0)) - 1

        if pos_1b in open_xyz_by_12:
            pt_open = open_xyz_by_12[pos_1b]
            oi_shift = round(float(np.linalg.norm(pt - pt_open)), 3)
            n_open = int(np.sum(np.linalg.norm(all_open_xyz - pt_open, axis=1) <= 10.0)) - 1
            res_open = True
        else:
            oi_shift = None
            n_open = 0
            res_open = False

        rec.update(
            {
                "dist_deka_center_a": round(d_deka, 3),
                "dist_pore_axis_a": round(d_pore_axis, 3),
                "dist_inactivation_pocket_a": round(d_inact, 3),
                "dist_vsd_gating_center_a": round(d_vsd, 3),
                "dist_blocker_site_a": round(d_blk, 3),
                "ca_packing_neighbors_10a": n_inact,
                "resolved_in_open_7fbs": res_open,
                "open_inact_ca_shift_a": oi_shift,
                "ca_packing_open_10a": n_open,
                "delta_packing_inact_minus_open": n_inact - n_open,
            }
        )
        rows_out.append(rec)

    payload = {
        "metadata": {
            "primary_pdb": "6J8E",
            "primary_emdb": "EMD-9781",
            "open_state_pdb": "7FBS",
            "open_state_rmsd_a": round(rmsd_7fbs, 4),
            "blocker_pdb": "8THG",
            "blocker_rmsd_a": round(rmsd_8thg, 4),
            "paralog_pdbs": {
                "7DTD": {"gene": "SCN1A", "resolution_a": 3.30, "rmsd_a": round(rmsd_7dtd, 4)},
                "8FHD": {"gene": "SCN8A", "resolution_a": 3.10, "rmsd_a": round(rmsd_8fhd, 4)},
                "7W9K": {"gene": "SCN9A", "resolution_a": 2.20, "rmsd_a": round(rmsd_7w9k, 4)},
                "6J8G": {"gene": "SCN9A", "resolution_a": 3.20, "rmsd_a": round(rmsd_6j8g, 4)},
            },
            "license": "CC0-1.0 (wwPDB / EMDB Public Domain)",
            "deka_center_xyz": [round(float(v), 3) for v in c_deka],
            "bundle_crossing_xyz": [round(float(v), 3) for v in c_gate],
            "riluzole_blocker_xyz": [round(float(v), 3) for v in blocker_xyz],
        },
        "residues": rows_out,
    }

    data_dir = root / "src" / "cajal" / "data"
    gz_out = data_dir / "nav_cryoem_3d_6j8e_6j8g_7w9k.json.gz"
    with gzip.open(gz_out, "wt", encoding="utf-8") as gz:
        json.dump(payload, gz)

    export_dir = root / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    csv_out = export_dir / "nav_cryoem_3d_6j8e_6j8g_7w9k.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    print(
        f"Saved two-state cryo-EM table ({len(rows_out)} residues, "
        f"resolved={sum(1 for r in rows_out if r['resolved'])}, "
        f"open_resolved={sum(1 for r in rows_out if r['resolved_in_open_7fbs'])}) "
        f"to {gz_out} ({gz_out.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
