"""Tutorial 01: Variant-to-Physiology Quickstart, Isoform GFlowNet, and Clean-Room License Guards.

Run from the repository root:
    python tutorials/01_quickstart_variant_to_physiology.py
"""

from __future__ import annotations

from cajal import (
    AlphaGenomeInferenceOnlyHead,
    CajalEngine,
    CellularContext,
    DevelopmentalStage,
    LicensePolicyViolationError,
    UsageMode,
    load_cryoet_compartment_census,
)
from cajal.data import build_benchmark_variants


def main() -> None:
    print("=== 1. Inspecting Cajal's 7 Sequence-to-Parameter Compiler Slots ===")
    engine = CajalEngine()
    for row in engine.registry.summary_table():
        print(
            f"  [{row['slot']:<21}] wave={row['wave']} | "
            f"ml_train_ok={str(row['ml_train_ok']):<5} | {row['model']}"
        )

    print("\n=== 2. EMPIAR / EMDB Neuronal Cryo-ET Subcellular Compartment Priors ===")
    for rec in load_cryoet_compartment_census():
        accs = ", ".join(rec.empiar_accessions or rec.emdb_accessions)
        print(
            f"  {rec.compartment:<22} ribo/um3={rec.ribosome_density_per_um3:>7.1f} "
            f"| proteasome_26s/um3={rec.proteasome_26s_density_per_um3:>5.1f} | {accs}"
        )

    print("\n=== 3. Developmental Isoform Switching (Neonatal 5N vs Adult 5A) & Physiology ===")
    benchmarks = build_benchmark_variants()
    scn2a_tm, scn2a_gof_var = benchmarks["SCN2A_IFM_p.F38L_GoF"]

    for stage in (DevelopmentalStage.NEONATAL, DevelopmentalStage.ADULT):
        ctx = CellularContext(developmental_stage=stage)
        report = engine.run_variant(scn2a_tm, scn2a_gof_var, context=ctx)
        iso = report.delta_theta.isoform_posterior
        ep = report.electrophysiology
        ei = report.ei_microcircuit
        assert iso is not None and ei is not None
        top_iso = max(iso.wt_probabilities.items(), key=lambda kv: kv[1])
        print(
            f"  Stage={stage.value:<8} | Dominant WT isoform: {top_iso[0]} (P={top_iso[1]:.2f}) "
            f"| Call={ep.functional_call} (dV_th={ep.ap_threshold_shift_mv_mean:+.2f} mV, "
            f"Pyr={ei.wt_pyramidal_rate_hz:.1f}->{ei.mut_pyramidal_rate_hz:.1f} Hz)"
        )

    print("\n=== 4. Enforcing Clean-Room Foundation-Model License Policies ===")
    engine.registry.register(AlphaGenomeInferenceOnlyHead())
    try:
        # Attempting to run a restricted non-commercial API head in ML training mode raises an error
        engine.run_variant(
            scn2a_tm,
            scn2a_gof_var,
            context=CellularContext(usage_mode=UsageMode.DOWNSTREAM_ML_TRAINING),
        )
    except LicensePolicyViolationError as exc:
        print(f"  [Blocked as expected] {exc}")

    # Running in explicit NONCOMMERCIAL_INFERENCE_ONLY mode is permitted
    rep_inf = engine.run_variant(
        scn2a_tm,
        scn2a_gof_var,
        context=CellularContext(usage_mode=UsageMode.NONCOMMERCIAL_INFERENCE_ONLY),
    )
    print(
        f"  [Permitted in NONCOMMERCIAL_INFERENCE_ONLY] "
        f"ca_activity_txn_gain shift evaluated cleanly (variant={rep_inf.variant.variant_id})."
    )


if __name__ == "__main__":
    main()
