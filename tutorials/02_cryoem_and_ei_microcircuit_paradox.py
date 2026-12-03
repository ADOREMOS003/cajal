"""Tutorial 02: Two-State Cryo-EM ΔΔG, Continuous HH/WB Traces & the SCN1A Dravet E-I Paradox.

Requires external Wave-1 checkpoints (`bash scripts/download_external_weights.sh`).
Run from the repository root:
    OMP_NUM_THREADS=1 python tutorials/02_cryoem_and_ei_microcircuit_paradox.py
"""

from __future__ import annotations

from cajal import (
    CajalEngine,
    CellularContext,
    SequenceExtractor,
    build_heldout_patch_clamp_cohort,
    build_pretrained_wave1_registry,
    load_heldout_transcripts,
    map_nav_sequence_to_cryoem,
)


def main() -> None:
    models = load_heldout_transcripts()
    cohort = {r.variant.variant_id: r for r in build_heldout_patch_clamp_cohort()}
    extractor = SequenceExtractor()

    print("=== 1. Two-State Cryo-EM (Open 7FBS vs Fast-Inactivated 6J8E/7W9K/8FHD/7DTD) ===")
    scn8a_wt = extractor.extract(models["SCN8A"], cohort["SCN8A_p.N1768D"].variant).wt.protein_aa
    cryo_8a = map_nav_sequence_to_cryoem(scn8a_wt)
    for label, pos in [
        ("SCN8A p.G1451S (DIII-S6 Pore Hinge LoF)", 1451),
        ("SCN8A p.N1768D (DIV-S6 Distal Latch GoF)", 1768),
        ("SCN8A p.R1872W (CTD EF-Hand Latch GoF)", 1872),
    ]:
        f = cryo_8a[pos]
        print(
            f"  {label:<42} | d_pore={f.dist_pore_axis_a:>5.1f} A | "
            f"shift_Open->Inact={str(f.open_inact_ca_shift_a):>5} A | "
            f"dN_pack={f.delta_packing_inact_minus_open:+3d} | "
            f"stab_inact={f.stabilizes_inactivated_over_open}"
        )

    print("\n=== 2. Resolving the SCN1A Dravet Disinhibition & Na+ Blocker (PDB: 8THG) Paradox ===")
    engine = CajalEngine(registry=build_pretrained_wave1_registry(), n_mc_samples=8)
    ctx = CellularContext()

    for vid in ("SCN1A_p.R946C", "SCN8A_p.R1872W", "SCN1A_p.F1499L"):
        rec = cohort[vid]
        rep = engine.run_variant(models[rec.variant.gene_symbol], rec.variant, context=ctx)
        ei = rep.ei_microcircuit
        tr = rep.biophysical_traces
        assert ei is not None and tr is not None

        print(f"\n  Variant: {vid} ({rep.delta_theta.aa_change_summary}) | Truth={rec.experimental_class}")
        print(
            f"    Channel shares: Pyramidal={ei.pyramidal_channel_share:.0%}, "
            f"PV+ Basket Interneuron={ei.pv_interneuron_channel_share:.0%}"
        )
        print(
            f"    PV+ Fast-Spiking Rate : {ei.wt_pv_interneuron_rate_hz:>5.1f} -> "
            f"{ei.mut_pv_interneuron_rate_hz:>5.1f} Hz"
        )
        print(
            f"    Coupled Pyramidal Rate: {ei.wt_pyramidal_rate_hz:>5.1f} -> "
            f"{ei.mut_pyramidal_rate_hz:>5.1f} Hz"
        )
        print(
            f"    Cortical E/I Ratio    : {ei.ei_balance_ratio:>5.2f}x "
            f"(+10 uM Na+ Blocker -> {ei.na_blocker_ei_ratio:.2f}x)"
        )
        print(f"    Circuit / Drug Call   : {ei.circuit_phenotype} | {ei.na_blocker_response}")
        print(
            f"    f-I Curve (Pyr Hz)    : WT={tr.wt_pyramidal_fi_hz} vs Mut={tr.mut_pyramidal_fi_hz}"
        )
        print(
            f"    f-I Curve (PV+ Hz)    : WT={tr.wt_pv_fi_hz} vs Mut={tr.mut_pv_fi_hz}"
        )


if __name__ == "__main__":
    main()
