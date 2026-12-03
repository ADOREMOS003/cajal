"""Evaluate N=66 published human patch-clamp/variomics benchmark with Two-State Cryo-EM + E-I Microcircuit."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from cajal.benchmark.grch38_benchmark import classify_experimental_direction
from cajal.benchmark.heldout_benchmark import classify_frozen_nav_direction
from cajal.data.grch38_human import (
    ExperimentalVariantRecord,
    build_published_patch_clamp_cohort,
    load_grch38_transcripts,
)
from cajal.data.heldout_human import (
    build_heldout_patch_clamp_cohort,
    load_heldout_transcripts,
)
from cajal.engine import CajalEngine
from cajal.heads import build_pretrained_wave1_registry
from cajal.schemas import CellularContext


def _eval_gene_patch_worker(gene_symbol: str) -> tuple[str, list[dict], dict[str, dict]]:
    import torch

    torch.set_num_threads(1)
    from cajal.heads.pretrained_wave1 import PangolinBrainRunner

    all_transcripts = {**load_grch38_transcripts(), **load_heldout_transcripts()}
    tm = all_transcripts[gene_symbol]

    full_cohort: list[ExperimentalVariantRecord] = (
        build_published_patch_clamp_cohort() + build_heldout_patch_clamp_cohort()
    )
    sub = [item for item in full_cohort if item.variant.gene_symbol == gene_symbol]

    PangolinBrainRunner.shared().prewarm_variants(
        tm.genomic_dna, [x.variant for x in sub], exons=tm.exons
    )
    engine = CajalEngine(registry=build_pretrained_wave1_registry(), n_mc_samples=8)
    ctx = CellularContext()

    rows: list[dict] = []
    archetype_traces: dict[str, dict] = {}
    showcase_ids = {
        "SCN8A_p.R1872W",
        "SCN8A_p.N1768D",
        "SCN1A_p.R946C",
        "SCN1A_p.F1499L",
        "SCN2A_p.R1882Q",
        "SCN2A_p.R853Q",
        "SCN9A_p.L858H_iso869",
        "SYNGAP1_p.R579Ter",
    }

    for item in sub:
        rep = engine.run_variant(tm, item.variant, context=ctx)
        if gene_symbol in ("SCN2A", "SYNGAP1"):
            pred_cls = classify_experimental_direction(rep)
            split_tag = "reference"
        else:
            pred_cls = classify_frozen_nav_direction(rep)
            split_tag = "heldout_zeroshot"

        esm_s = rep.delta_theta.get_shift("esm2_masked_marginal_llr")
        pang_s = rep.delta_theta.get_shift("pangolin_brain_max_splice_delta")
        ei = rep.ei_microcircuit
        assert ei is not None

        rows.append(
            {
                "variant_id": item.variant.variant_id,
                "gene_symbol": gene_symbol,
                "split": split_tag,
                "aa_summary": rep.delta_theta.aa_change_summary,
                "truth_class": item.experimental_class,
                "predicted_class": pred_cls,
                "correct": pred_cls == item.experimental_class,
                "esm2_llr": round(esm_s.mut_value if esm_s is not None else 0.0, 3),
                "pangolin_splice": round(pang_s.mut_value if pang_s is not None else 0.0, 3),
                "ap_thresh_mv": rep.electrophysiology.ap_threshold_shift_mv_mean,
                "firing_gain": rep.electrophysiology.firing_rate_gain_ratio_mean,
                "dendritic_bap": rep.electrophysiology.dendritic_bap_ratio_mean,
                "wt_pyr_hz": ei.wt_pyramidal_rate_hz,
                "mut_pyr_hz": ei.mut_pyramidal_rate_hz,
                "wt_pv_hz": ei.wt_pv_interneuron_rate_hz,
                "mut_pv_hz": ei.mut_pv_interneuron_rate_hz,
                "ei_ratio": ei.ei_balance_ratio,
                "na_blocker_ei_ratio": ei.na_blocker_ei_ratio,
                "circuit_phenotype": ei.circuit_phenotype,
                "na_blocker_response": ei.na_blocker_response,
                "citation": item.citation,
            }
        )

        if item.variant.variant_id in showcase_ids and rep.biophysical_traces is not None:
            archetype_traces[item.variant.variant_id] = {
                "variant_id": item.variant.variant_id,
                "gene_symbol": gene_symbol,
                "aa_summary": rep.delta_theta.aa_change_summary,
                "truth_class": item.experimental_class,
                "predicted_class": pred_cls,
                "citation": item.citation,
                "mechanism_note": item.mechanism_note,
                "electrophysiology": rep.electrophysiology.model_dump(mode="json"),
                "ei_microcircuit": ei.model_dump(mode="json"),
                "traces": rep.biophysical_traces.model_dump(mode="json"),
            }

    return gene_symbol, rows, archetype_traces


def _bootstrap_metrics(rows: list[dict], n_boot: int = 1000, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    n = len(rows)
    y_true = np.array([r["truth_class"] for r in rows])
    y_pred = np.array([r["predicted_class"] for r in rows])
    correct = (y_true == y_pred).astype(np.float64)

    acc = float(np.mean(correct))
    labels = ["gain_of_function", "loss_of_function", "benign"]
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro"))

    gl_mask = np.isin(y_true, ["gain_of_function", "loss_of_function"]) & (
        np.array([r["gene_symbol"] for r in rows]) != "SYNGAP1"
    )
    y_gl = (y_true[gl_mask] == "gain_of_function").astype(np.int32)
    s_gl = np.array(
        [
            (r["firing_gain"] - 1.0) - 0.25 * r["ap_thresh_mv"] + 0.8 * (r["dendritic_bap"] - 1.0)
            for i, r in enumerate(rows)
            if gl_mask[i]
        ]
    )
    gl_auc = float(roc_auc_score(y_gl, s_gl))

    acc_b, f1_b, auc_b = [], [], []
    n_gl = len(y_gl)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        acc_b.append(float(np.mean(correct[idx])))
        f1_b.append(
            float(
                f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0)
            )
        )
        idx_gl = rng.integers(0, n_gl, size=n_gl)
        if len(set(y_gl[idx_gl])) == 2:
            auc_b.append(float(roc_auc_score(y_gl[idx_gl], s_gl[idx_gl])))

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "accuracy_95ci": [round(float(np.percentile(acc_b, 2.5)), 4), round(float(np.percentile(acc_b, 97.5)), 4)],
        "macro_f1": round(macro_f1, 4),
        "macro_f1_95ci": [round(float(np.percentile(f1_b, 2.5)), 4), round(float(np.percentile(f1_b, 97.5)), 4)],
        "nav_gof_vs_lof_auroc": round(gl_auc, 4),
        "nav_gof_vs_lof_auroc_95ci": [
            round(float(np.percentile(auc_b, 2.5)), 4),
            round(float(np.percentile(auc_b, 97.5)), 4),
        ],
    }


def main() -> None:
    t0 = time.time()
    genes = ["SCN2A", "SCN8A", "SCN1A", "SCN9A", "SYNGAP1"]
    ctx_mp = mp.get_context("spawn")
    all_rows: list[dict] = []
    archetypes: dict[str, dict] = {}

    with ProcessPoolExecutor(max_workers=2, mp_context=ctx_mp) as pool:
        for _, g_rows, g_arch in pool.map(_eval_gene_patch_worker, genes):
            all_rows.extend(g_rows)
            archetypes.update(g_arch)

    elapsed = time.time() - t0
    heldout_rows = [r for r in all_rows if r["split"] == "heldout_zeroshot"]

    sum_all = _bootstrap_metrics(all_rows)
    sum_heldout = _bootstrap_metrics(heldout_rows)

    per_gene = {}
    for g in genes:
        sub = [r for r in all_rows if r["gene_symbol"] == g]
        per_gene[g] = {
            "n": len(sub),
            "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
        }

    exp_dir = Path(__file__).resolve().parents[1] / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)

    csv_path = exp_dir / "cajal_n66_patch_clamp_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = exp_dir / "cajal_neurophysiology_suite.json"
    json_path.write_text(
        json.dumps(
            {
                "elapsed_seconds": round(elapsed, 2),
                "pan_cohort_n66_summary": sum_all,
                "heldout_zeroshot_n40_summary": sum_heldout,
                "per_gene_accuracy": per_gene,
                "archetype_biophysical_simulations": archetypes,
                "variants": all_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Completed N={len(all_rows)} 5-gene neurophysiology suite in {elapsed:.1f}s")
    print(f"Pan-Cohort (N={sum_all['n']}): Acc={sum_all['accuracy']:.1%} {sum_all['accuracy_95ci']} | Macro-F1={sum_all['macro_f1']:.3f} {sum_all['macro_f1_95ci']} | GoF-vs-LoF AUC={sum_all['nav_gof_vs_lof_auroc']:.4f} {sum_all['nav_gof_vs_lof_auroc_95ci']}")
    print(f"Held-Out Zero-Shot (N={sum_heldout['n']}): Acc={sum_heldout['accuracy']:.1%} {sum_heldout['accuracy_95ci']} | Macro-F1={sum_heldout['macro_f1']:.3f} {sum_heldout['macro_f1_95ci']} | GoF-vs-LoF AUC={sum_heldout['nav_gof_vs_lof_auroc']:.4f} {sum_heldout['nav_gof_vs_lof_auroc_95ci']}")
    print("Per-gene accuracy:", per_gene)
    print("-" * 130)
    print(f"{'VARIANT':<36} {'TRUTH':<17} {'PRED':<17} {'PyrHz':>11} {'PV_Hz':>11} {'E/I':>6} {'+Blk':>6} {'CIRCUIT PHENOTYPE / BLOCKER'}")
    print("-" * 130)
    for r in all_rows:
        mk = "OK" if r["correct"] else "XX"
        pyr_s = f"{r['wt_pyr_hz']:.0f}->{r['mut_pyr_hz']:.0f}"
        pv_s = f"{r['wt_pv_hz']:.0f}->{r['mut_pv_hz']:.0f}"
        print(f"{r['variant_id']:<36} {r['truth_class']:<17} {r['predicted_class']:<17} {pyr_s:>11} {pv_s:>11} {r['ei_ratio']:>6.2f} {r['na_blocker_ei_ratio']:>6.2f} {r['circuit_phenotype']}/{r['na_blocker_response']} [{mk}]")


if __name__ == "__main__":
    main()
