"""Command-line interface for inspecting and running the Cajal variant-to-physiology engine."""

from __future__ import annotations

import json

import click

from cajal.data import build_benchmark_variants
from cajal.engine import CajalEngine
from cajal.schemas import CellularContext, DevelopmentalStage, PhysiologyReportCard


def _format_report_summary(report: PhysiologyReportCard) -> str:
    dt = report.delta_theta
    ep = report.electrophysiology
    sp = report.spine_structure
    at = report.attribution

    lines = [
        f"=== {report.variant.variant_id} ({dt.gene_symbol} | {dt.aa_change_summary}) ===",
        f"Context: {report.context.cell_type}, stage={report.context.developmental_stage.value}, "
        f"zygosity={report.context.zygosity.value}, feedback={report.context.enable_homeostatic_feedback}",
        "Key Δθ shifts:",
    ]
    for s in dt.shifts:
        if abs(s.delta_mean) > 1e-5:
            lines.append(
                f"  [{s.head_slot.value:<20}] {s.parameter_name:<32} "
                f"WT={s.wt_value:>7.3f} -> Mut={s.mut_value:>7.3f} "
                f"(Δ={s.delta_mean:+.3f} ± {s.delta_std:.3f})"
            )
    if dt.isoform_posterior is not None:
        lines.append(
            f"Isoform GFlowNet JS divergence: {dt.isoform_posterior.js_divergence:.4f} "
            f"| Mut posterior: {dt.isoform_posterior.mut_probabilities}"
        )

    ais_c = next(c for c in report.compartments if c.compartment.value == "axon_initial_segment")
    spine_c = next(c for c in report.compartments if c.compartment.value == "spine")
    lines.extend(
        [
            f"Compartment functional ratios: AIS={ais_c.functional_activity_ratio_mean:.3f}±{ais_c.functional_activity_ratio_std:.3f}, "
            f"Spine={spine_c.functional_activity_ratio_mean:.3f}±{spine_c.functional_activity_ratio_std:.3f}",
            f"Electrophysiology: call={ep.functional_call} | ΔV_thresh={ep.ap_threshold_shift_mv_mean:+.2f}±{ep.ap_threshold_shift_mv_std:.2f} mV "
            f"| f-I gain={ep.firing_rate_gain_ratio_mean:.2f}±{ep.firing_rate_gain_ratio_std:.2f}x "
            f"| dendritic bAP={ep.dendritic_bap_ratio_mean:.2f}x | Kv_comp={ep.homeostatic_kv_compensation_mean:.2f}x",
            f"Spine ultrastructure: state={sp.spine_maturation_state} | PSD={sp.psd_area_fold_change_mean:.2f}x "
            f"| Volume={sp.spine_volume_fold_change_mean:.2f}x | AMPAR={sp.ampar_trafficking_index_mean:.2f}x",
            f"Mechanism attribution: primary={at.primary_driver} "
            f"(homeostatic_reversal={at.homeostatic_reversal_detected}) | {at.branch_contributions}",
        ]
    )
    if report.ei_microcircuit is not None:
        ei = report.ei_microcircuit
        lines.append(
            f"E-I Microcircuit: Pyr={ei.wt_pyramidal_rate_hz:.1f}->{ei.mut_pyramidal_rate_hz:.1f} Hz, "
            f"PV+={ei.wt_pv_interneuron_rate_hz:.1f}->{ei.mut_pv_interneuron_rate_hz:.1f} Hz | "
            f"E/I={ei.ei_balance_ratio:.2f} (+Na_blocker={ei.na_blocker_ei_ratio:.2f}) | "
            f"{ei.circuit_phenotype} [{ei.na_blocker_response}]"
        )
    if dt.ood_flags:
        lines.append(f"OOD warnings: {dt.ood_flags}")
    return "\n".join(lines)


@click.group()
def main() -> None:
    """The Cajal Project: Sequence-to-parameter compiler and compartment physiology engine."""


@main.command()
def slots() -> None:
    """List all 7 sequence-to-function predictor head slots, waves, and ToS license status."""
    engine = CajalEngine()
    click.echo(
        f"{'SLOT':<22} {'WAVE':<6} {'TRAIN_OK':<10} {'LICENSE':<18} {'REGISTERED MODEL'}"
    )
    click.echo("-" * 96)
    for row in engine.registry.summary_table():
        click.echo(
            f"{str(row['slot']):<22} {str(row['wave']):<6} "
            f"{str(row['ml_train_ok']):<10} {str(row['license']):<18} {row['model']}"
        )


@main.command()
@click.option("--wave", default=3, type=click.IntRange(1, 3), help="Maximum predictor head wave (1..3).")
@click.option(
    "--stage",
    default="juvenile",
    type=click.Choice(["neonatal", "juvenile", "adult"]),
    help="Developmental stage.",
)
@click.option("--json-out", is_flag=True, help="Emit full JSON report cards.")
def demo(wave: int, stage: str, json_out: bool) -> None:
    """Run benchmark SCN2A and SYNGAP1 variants end-to-end through Cajal."""
    engine = CajalEngine()
    ctx = CellularContext(developmental_stage=DevelopmentalStage(stage))
    benchmarks = build_benchmark_variants()

    reports = [
        engine.run_variant(transcript, variant, context=ctx, max_wave=wave)
        for transcript, variant in benchmarks.values()
    ]
    if json_out:
        click.echo(json.dumps([r.model_dump(mode="json") for r in reports], indent=2))
    else:
        for idx, rep in enumerate(reports):
            if idx > 0:
                click.echo("")
            click.echo(_format_report_summary(rep))


@main.command()
@click.option(
    "--esm-model",
    default="facebook/esm2_t12_35M_UR50D",
    help="Open-weights HuggingFace ESM-2 checkpoint ID.",
)
@click.option("--json-out", is_flag=True, help="Emit full benchmark metrics as JSON.")
def benchmark(esm_model: str, json_out: bool) -> None:
    """Benchmark pretrained Wave-1 (Pangolin Brain + ESM-2) on GRCh38 ClinVar & Patch-Clamp cohorts."""
    from dataclasses import asdict

    from cajal.benchmark import run_full_grch38_benchmark

    clinvar_sum, patch_sum = run_full_grch38_benchmark(esm_model_id=esm_model)
    if json_out:
        click.echo(
            json.dumps(
                {"clinvar": asdict(clinvar_sum), "patch_clamp_and_variomics": asdict(patch_sum)},
                indent=2,
            )
        )
        return

    click.echo(
        f"=== TASK A: GRCh38 ClinVar SCN2A + SYNGAP1 Benchmark "
        f"(N={clinvar_sum.n_total}: {clinvar_sum.n_pathogenic} Pathogenic, "
        f"{clinvar_sum.n_benign} Benign | {clinvar_sum.n_coding} coding, "
        f"{clinvar_sum.n_noncoding_splice} non-coding/splice) ==="
    )
    click.echo(f"{'MODEL (ALL VARIANTS)':<44} {'AUROC':>8} {'AUPRC':>8}")
    click.echo("-" * 64)
    for name, m in clinvar_sum.all_variants_metrics.items():
        click.echo(f"{name:<44} {m['auroc']:>8.4f} {m['auprc']:>8.4f}")

    click.echo("")
    click.echo(f"{'MODEL (CODING SUBSET HEAD-TO-HEAD)':<44} {'AUROC':>8} {'AUPRC':>8}")
    click.echo("-" * 64)
    for name, m in clinvar_sum.coding_subset_metrics.items():
        click.echo(f"{name:<44} {m['auroc']:>8.4f} {m['auprc']:>8.4f}")

    click.echo("")
    click.echo(
        "=== TASK B: Published Experimental Patch-Clamp (SCN2A) & Functional Variomics (SYNGAP1) ==="
    )
    click.echo(
        f"SCN2A 3-way accuracy (GoF vs LoF vs Benign): {patch_sum.scn2a_3way_accuracy:.1%} "
        f"| Macro-F1: {patch_sum.scn2a_macro_f1:.3f} "
        f"| GoF-vs-LoF AUROC: {patch_sum.scn2a_gof_vs_lof_auroc:.4f}"
    )
    click.echo(
        f"SYNGAP1 functional accuracy: {patch_sum.syngap1_accuracy:.1%} "
        f"| Combined cohort accuracy: {patch_sum.overall_accuracy:.1%}"
    )
    click.echo("-" * 116)
    click.echo(
        f"{'VARIANT':<24} {'AA':<10} {'TRUTH':<17} {'PREDICTED':<17} "
        f"{'ESM2_LLR':>8} {'PANG':>6} {'dV_th':>6} {'f-I':>5} {'bAP':>5} {'SpVol':>6}"
    )
    click.echo("-" * 116)
    for p in patch_sum.predictions:
        mark = "OK" if p.correct else "XX"
        click.echo(
            f"{p.variant_id:<24} {p.aa_summary[:9]:<10} {p.truth_class:<17} "
            f"{p.predicted_class:<17} {p.esm2_llr:>8.2f} {p.pangolin_splice:>6.2f} "
            f"{p.ap_thresh_mv:>+6.2f} {p.firing_gain:>5.2f} {p.dendritic_bap:>5.2f} "
            f"{p.spine_vol_fold:>5.2f}x [{mark}]"
        )


@main.command("benchmark-heldout")
@click.option(
    "--esm-model",
    default="facebook/esm2_t12_35M_UR50D",
    help="Open-weights HuggingFace ESM-2 checkpoint ID.",
)
@click.option("--json-out", is_flag=True, help="Emit full held-out benchmark metrics as JSON.")
def benchmark_heldout(esm_model: str, json_out: bool) -> None:
    """Zero-shot held-out evaluation across SCN8A, SCN1A, SCN9A, NF1, and RASA1."""
    from dataclasses import asdict

    from cajal.benchmark import run_heldout_generalization_benchmark

    clinvar_sum, patch_sum = run_heldout_generalization_benchmark(esm_model_id=esm_model)
    if json_out:
        click.echo(
            json.dumps(
                {"heldout_clinvar": asdict(clinvar_sum), "heldout_patch_clamp": asdict(patch_sum)},
                indent=2,
            )
        )
        return

    click.echo(
        f"=== ZERO-SHOT HELD-OUT CLINVAR BENCHMARK (5 Genes: SCN8A, SCN1A, SCN9A, NF1, RASA1 | "
        f"N={clinvar_sum.n_total}: {clinvar_sum.n_pathogenic} Path, {clinvar_sum.n_benign} Ben | "
        f"{clinvar_sum.n_missense} missense, {clinvar_sum.n_splice_or_intronic} splice/intronic, "
        f"{clinvar_sum.n_nonsense} nonsense) ==="
    )
    click.echo(f"{'POOLED MODEL (ALL HELD-OUT VARIANTS)':<40} {'AUROC':>8} {'AUPRC':>8} {'N':>6}")
    click.echo("-" * 66)
    for name, m in clinvar_sum.pooled_all_metrics.items():
        click.echo(f"{name:<40} {m['auroc']:>8.4f} {m['auprc']:>8.4f} {int(m['n_evaluated']):>6d}")

    click.echo("")
    click.echo(f"{'STRICT MISSENSE-ONLY SUBSET':<40} {'AUROC':>8} {'AUPRC':>8} {'N':>6}")
    click.echo("-" * 66)
    for name, m in clinvar_sum.missense_only_metrics.items():
        click.echo(f"{name:<40} {m['auroc']:>8.4f} {m['auprc']:>8.4f} {int(m['n_evaluated']):>6d}")

    click.echo("")
    click.echo(f"{'PER-GENE HELD-OUT BREAKDOWN':<12} {'N':>5} {'CAJAL_AUC':>10} {'CAJAL_AP':>9} {'CADD_AUC':>9} {'ESM2_AUC':>9} {'PANG_AUC':>9}")
    click.echo("-" * 70)
    for sym, gm in clinvar_sum.per_gene_metrics.items():
        click.echo(
            f"{sym:<12} {int(gm['n_variants']):>5d} {gm['cajal_auroc']:>10.4f} "
            f"{gm['cajal_auprc']:>9.4f} {gm['cadd_auroc']:>9.4f} "
            f"{gm['esm2_only_auroc']:>9.4f} {gm['pangolin_only_auroc']:>9.4f}"
        )

    click.echo("")
    click.echo(
        "=== ZERO-SHOT HELD-OUT PATCH-CLAMP DIRECTIONALITY (SCN8A, SCN1A, SCN9A) ==="
    )
    click.echo(
        f"Overall 3-way accuracy (GoF vs LoF vs Benign): {patch_sum.overall_3way_accuracy:.1%} "
        f"| Macro-F1: {patch_sum.overall_macro_f1:.3f} "
        f"| GoF-vs-LoF AUROC: {patch_sum.overall_gof_vs_lof_auroc:.4f}"
    )
    click.echo(f"Per-paralog accuracy: {patch_sum.per_gene_accuracy}")
    click.echo("-" * 116)
    click.echo(
        f"{'VARIANT':<36} {'AA':<10} {'TRUTH':<17} {'PREDICTED':<17} "
        f"{'ESM2_LLR':>8} {'PANG':>6} {'dV_th':>6} {'f-I':>5} {'bAP':>5}"
    )
    click.echo("-" * 116)
    for p in patch_sum.predictions:
        mark = "OK" if p.correct else "XX"
        click.echo(
            f"{p.variant_id:<36} {p.aa_summary[:9]:<10} {p.truth_class:<17} "
            f"{p.predicted_class:<17} {p.esm2_llr:>8.2f} {p.pangolin_splice:>6.2f} "
            f"{p.ap_thresh_mv:>+6.2f} {p.firing_gain:>5.2f} {p.dendritic_bap:>5.2f} [{mark}]"
        )


if __name__ == "__main__":
    main()
