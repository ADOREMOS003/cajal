"""Loader and two-state 3D biophysical evaluator for human/mammalian Nav cryo-EM structures."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path


@dataclass(frozen=True)
class CryoEmResidueFeature:
    """Experimental two-state single-particle cryo-EM 3D geometry (Inactivated vs Open 7FBS + Blocker 8THG)."""

    pos_1based: int
    wt_aa: str
    resolved: bool
    source_pdb: str | None
    paralog_nav17_pos: int | None
    x: float | None
    y: float | None
    z: float | None
    b_factor: float | None
    b_factor_6j8e: float | None
    b_factor_7w9k: float | None
    b_factor_6j8g: float | None
    min_ensemble_b_factor: float | None = None
    local_res_a: float | None = None
    dist_deka_center_a: float | None = None
    dist_pore_axis_a: float | None = None
    dist_inactivation_pocket_a: float | None = None
    dist_vsd_gating_center_a: float | None = None
    dist_blocker_site_a: float | None = None
    ca_packing_neighbors_10a: int = 0
    resolved_in_open_7fbs: bool = False
    open_inact_ca_shift_a: float | None = None
    ca_packing_open_10a: int = 0
    delta_packing_inact_minus_open: int = 0

    @property
    def is_well_ordered_cryoem_density(self) -> bool:
        """True when resolved in high-confidence primary cryo-EM density (local res <= 4.22 A, B <= 82 A^2)."""
        if not self.resolved or self.local_res_a is None or self.b_factor is None:
            return False
        return self.local_res_a <= 4.22 and self.b_factor <= 82.0

    @property
    def stabilizes_inactivated_over_open(self) -> bool:
        """True when experimental 7FBS -> 6J8E/7W9K transition shows state-selective inactivation docking/burial.

        Specifically captures:
        1. Mobile latch domains (`IFM` hinged lid, C-terminal EF-hand) unbound/disordered in Open `7FBS`
           (`not resolved_in_open_7fbs`) that dock with >=8 neighbors in the Fast-Inactivated state; or
        2. Transmembrane/collar couplings (`DIV S4-S5`, `DIV S5/S6`) that undergo conformational motion
           (`open_inact_ca_shift_a >= 1.75 A`) AND gain packing contacts (`delta_packing >= +2`) upon inactivation.
        """
        if not self.resolved:
            return False
        if not self.resolved_in_open_7fbs and self.ca_packing_neighbors_10a >= 8:
            if (
                self.dist_inactivation_pocket_a is not None
                and self.dist_inactivation_pocket_a <= 20.0
            ):
                return True
        if (
            self.open_inact_ca_shift_a is not None
            and self.open_inact_ca_shift_a >= 1.75
            and self.delta_packing_inact_minus_open >= 2
        ):
            return True
        return False


@lru_cache(maxsize=1)
def load_nav_cryoem_table() -> tuple[dict, dict[int, CryoEmResidueFeature]]:
    """Load bundled two-state `nav_cryoem_3d_6j8e_6j8g_7w9k.json.gz` table."""
    path = Path(__file__).resolve().parent / "nav_cryoem_3d_6j8e_6j8g_7w9k.json.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cryo-EM 3D table {path}. Run scripts/build_cryoem_and_cryoet_tables.py."
        )
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        payload = json.load(gz)

    residues = {
        int(row["pos_1based"]): CryoEmResidueFeature(**row)
        for row in payload["residues"]
    }
    return payload["metadata"], residues


@lru_cache(maxsize=16)
def map_nav_sequence_to_cryoem(wt_aa: str) -> dict[int, CryoEmResidueFeature]:
    """Map 1-based residue positions of any full-length Nav channel onto the two-state 3D cryo-EM frame."""
    _, q99250_table = load_nav_cryoem_table()
    m = len(q99250_table)
    q99250_seq = "".join(q99250_table[j].wt_aa for j in range(1, m + 1))
    if wt_aa == q99250_seq:
        return q99250_table

    n = len(wt_aa)
    band = max(200, abs(n - m) + 80)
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
        ca = wt_aa[i - 1]
        center_j = int((i * m) // max(1, n))
        j_lo = max(1, center_j - band)
        j_hi = min(m, center_j + band)
        row_cur = dp[i]
        row_prev = dp[i - 1]
        tr_cur = trace[i]
        for j in range(j_lo, j_hi + 1):
            sc = match_sc if ca == q99250_seq[j - 1] else mismatch_sc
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

    mapped: dict[int, CryoEmResidueFeature] = {}
    i, j = n, m
    while i > 0 or j > 0:
        t = trace[i][j]
        if t == 1:
            feat = q99250_table.get(j)
            if feat is not None:
                mapped[i] = feat
            i -= 1
            j -= 1
        elif t == 2:
            i -= 1
        elif t == 3:
            j -= 1
        else:
            break
    return mapped
