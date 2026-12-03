"""Tutorial 03: Plugging Custom PredictorHeads into Cajal & Scoring Held-Out GRCh38 Genes.

Run from the repository root:
    python tutorials/03_custom_gene_and_predictor_head.py
"""

from __future__ import annotations

from cajal import (
    CajalEngine,
    CellularContext,
    Compartment,
    HeadSlot,
    ModelLicensePolicy,
    ParameterShift,
    PredictorHead,
    SequenceSliceBundle,
    build_default_registry,
    load_heldout_clinvar_cohort,
    load_heldout_transcripts,
)


class CustomDendriticZipcodeHead(PredictorHead):
    """Example custom Wave-2 `TRANSPORT_COST` head scoring dendritic 3'UTR localization motifs."""

    slot = HeadSlot.TRANSPORT_COST
    model_name = "Custom_3UTR_Zipcode_Head"
    model_version = "0.1.0"
    wave = 2
    license_policy = ModelLicensePolicy(
        license_id="Apache-2.0",
        allows_downstream_ml_training=True,
        allows_commercial_use=True,
        allows_external_llm_prompting=True,
    )

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        wt_motifs = bundle.wt.utr3.count("ACACCC") + bundle.wt.utr3.count("GGAGG")
        mut_motifs = bundle.mut.utr3.count("ACACCC") + bundle.mut.utr3.count("GGAGG")
        wt_cost = max(0.25, 0.95 - 0.15 * wt_motifs)
        mut_cost = max(0.25, 0.95 - 0.15 * mut_motifs)
        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="dendritic_mrna_transport_cost",
                compartment_scope=[
                    Compartment.PROXIMAL_DENDRITE,
                    Compartment.DISTAL_DENDRITE,
                    Compartment.SPINE,
                ],
                wt_value=round(wt_cost, 4),
                mut_value=round(mut_cost, 4),
                delta_mean=round(mut_cost - wt_cost, 4),
                delta_std=0.03,
            )
        ]


def main() -> None:
    registry = build_default_registry()
    registry.register(CustomDendriticZipcodeHead())
    engine = CajalEngine(registry=registry, n_mc_samples=16)

    transcripts = load_heldout_transcripts()
    clinvar_rows = load_heldout_clinvar_cohort()

    # Evaluate a real GRCh38 ClinVar nonsense variant on 58-exon NF1 (Neurofibromin)
    nf1_ptc = next(
        r for r in clinvar_rows if r.variant.gene_symbol == "NF1" and r.category == "nonsense"
    )
    report = engine.run_variant(transcripts["NF1"], nf1_ptc.variant)

    spine_c = next(c for c in report.compartments if c.compartment == Compartment.SPINE)
    print(f"Evaluated {nf1_ptc.variant.variant_id} ({report.delta_theta.aa_change_summary}):")
    print(f"  Spine functional Ras-GAP ratio: {spine_c.functional_activity_ratio_mean:.3f} ± {spine_c.functional_activity_ratio_std:.3f}")
    print(f"  Spine maturation state        : {report.spine_structure.spine_maturation_state} (Vol={report.spine_structure.spine_volume_fold_change_mean:.2f}x)")
    print(f"  Primary mechanistic driver    : {report.attribution.primary_driver}")


if __name__ == "__main__":
    main()
