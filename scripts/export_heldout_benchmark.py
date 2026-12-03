"""Run zero-shot held-out 5-gene generalization benchmark and export JSON/CSV/TXT results."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

from cajal.benchmark import run_heldout_generalization_benchmark


def main() -> None:
    t0 = time.time()
    print(
        "Launching 2-worker zero-shot held-out 5-gene benchmark (264 variants)...",
        flush=True,
    )
    clinvar_sum, patch_sum = run_heldout_generalization_benchmark(max_workers=2)
    elapsed = time.time() - t0
    print(f"Completed held-out 5-gene benchmark in {elapsed:.1f}s", flush=True)

    exp_dir = Path(__file__).resolve().parents[1] / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)

    json_path = exp_dir / "cajal_heldout_generalization_results.json"
    payload = {
        "elapsed_seconds": round(elapsed, 2),
        "heldout_clinvar": asdict(clinvar_sum),
        "heldout_patch_clamp": asdict(patch_sum),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = exp_dir / "cajal_heldout_patch_clamp_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(patch_sum.predictions[0]).keys()))
        writer.writeheader()
        for p in patch_sum.predictions:
            writer.writerow(asdict(p))

    lines = [
        f"=== ZERO-SHOT HELD-OUT CLINVAR BENCHMARK (5 Genes: SCN8A, SCN1A, SCN9A, NF1, RASA1 | "
        f"N={clinvar_sum.n_total}: {clinvar_sum.n_pathogenic} Path, {clinvar_sum.n_benign} Ben | "
        f"{clinvar_sum.n_missense} missense, {clinvar_sum.n_splice_or_intronic} splice/intronic, "
        f"{clinvar_sum.n_nonsense} nonsense) ===",
        f"{'POOLED MODEL (ALL HELD-OUT VARIANTS)':<40} {'AUROC':>8} {'AUPRC':>8} {'N':>6}",
        "-" * 66,
    ]
    for name, m in clinvar_sum.pooled_all_metrics.items():
        lines.append(
            f"{name:<40} {m['auroc']:>8.4f} {m['auprc']:>8.4f} {int(m['n_evaluated']):>6d}"
        )

    lines.extend(
        ["", f"{'STRICT MISSENSE-ONLY SUBSET':<40} {'AUROC':>8} {'AUPRC':>8} {'N':>6}", "-" * 66]
    )
    for name, m in clinvar_sum.missense_only_metrics.items():
        lines.append(
            f"{name:<40} {m['auroc']:>8.4f} {m['auprc']:>8.4f} {int(m['n_evaluated']):>6d}"
        )

    lines.extend(
        ["", f"{'SPLICE / INTRONIC SUBSET':<40} {'AUROC':>8} {'AUPRC':>8} {'N':>6}", "-" * 66]
    )
    for name, m in clinvar_sum.splice_intronic_metrics.items():
        lines.append(
            f"{name:<40} {m['auroc']:>8.4f} {m['auprc']:>8.4f} {int(m['n_evaluated']):>6d}"
        )

    lines.extend(
        [
            "",
            f"{'PER-GENE HELD-OUT BREAKDOWN':<12} {'N':>5} {'CAJAL_AUC':>10} {'CAJAL_AP':>9} "
            f"{'CADD_AUC':>9} {'ESM2_AUC':>9} {'PANG_AUC':>9}",
            "-" * 70,
        ]
    )
    for sym, gm in clinvar_sum.per_gene_metrics.items():
        lines.append(
            f"{sym:<12} {int(gm['n_variants']):>5d} {gm['cajal_auroc']:>10.4f} "
            f"{gm['cajal_auprc']:>9.4f} {gm['cadd_auroc']:>9.4f} "
            f"{gm['esm2_only_auroc']:>9.4f} {gm['pangolin_only_auroc']:>9.4f}"
        )

    lines.extend(
        [
            "",
            "=== ZERO-SHOT HELD-OUT PATCH-CLAMP DIRECTIONALITY (SCN8A, SCN1A, SCN9A) ===",
            f"Overall 3-way accuracy (GoF vs LoF vs Benign): {patch_sum.overall_3way_accuracy:.1%} "
            f"| Macro-F1: {patch_sum.overall_macro_f1:.3f} "
            f"| GoF-vs-LoF AUROC: {patch_sum.overall_gof_vs_lof_auroc:.4f}",
            f"Per-paralog accuracy: {patch_sum.per_gene_accuracy}",
            f"Confusion matrix (truth -> pred): {patch_sum.confusion_matrix}",
            "-" * 118,
            f"{'VARIANT':<36} {'AA':<10} {'TRUTH':<17} {'PREDICTED':<17} "
            f"{'ESM2_LLR':>8} {'PANG':>6} {'dV_th':>6} {'f-I':>5} {'bAP':>5}",
            "-" * 118,
        ]
    )
    for p in patch_sum.predictions:
        mark = "OK" if p.correct else "XX"
        lines.append(
            f"{p.variant_id:<36} {p.aa_summary[:9]:<10} {p.truth_class:<17} "
            f"{p.predicted_class:<17} {p.esm2_llr:>8.2f} {p.pangolin_splice:>6.2f} "
            f"{p.ap_thresh_mv:>+6.2f} {p.firing_gain:>5.2f} {p.dendritic_bap:>5.2f} [{mark}]"
        )

    report_txt = "\n".join(lines) + "\n"
    (exp_dir / "cajal_heldout_generalization_report.txt").write_text(
        report_txt, encoding="utf-8"
    )
    print(report_txt, flush=True)


if __name__ == "__main__":
    main()
