"""Zero-shot Held-Out Multi-Gene Generalization Benchmark (`SCN8A`, `SCN1A`, `SCN9A`, `NF1`, `RASA1`)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from cajal.benchmark.grch38_benchmark import (
    ExperimentalVariantPrediction,
    _score_auroc_auprc,
    compute_cajal_abnormality_score,
)
from cajal.data.grch38_human import ClinVarVariantRecord, ExperimentalVariantRecord
from cajal.data.heldout_human import (
    BASELINE_KEYS,
    build_heldout_patch_clamp_cohort,
    load_heldout_clinvar_cohort,
    load_heldout_transcripts,
)
from cajal.engine import CajalEngine
from cajal.heads import build_pretrained_wave1_registry
from cajal.schemas import CellularContext, PhysiologyReportCard


@dataclass(frozen=True)
class HeldOutClinVarSummary:
    """Zero-shot ClinVar generalization metrics across 5 held-out genes (`SCN8A`, `SCN1A`, `SCN9A`, `NF1`, `RASA1`)."""

    n_total: int
    n_pathogenic: int
    n_benign: int
    n_missense: int
    n_splice_or_intronic: int
    n_nonsense: int
    pooled_all_metrics: dict[str, dict[str, float]]
    missense_only_metrics: dict[str, dict[str, float]]
    splice_intronic_metrics: dict[str, dict[str, float]]
    per_gene_metrics: dict[str, dict[str, float]]


@dataclass(frozen=True)
class HeldOutPatchClampSummary:
    """Zero-shot 3-way GoF vs LoF vs Benign generalization across `SCN8A`, `SCN1A`, and `SCN9A`."""

    n_total: int
    overall_3way_accuracy: float
    overall_macro_f1: float
    overall_gof_vs_lof_auroc: float
    per_gene_accuracy: dict[str, float]
    confusion_matrix: dict[str, dict[str, int]]
    predictions: list[ExperimentalVariantPrediction]


def classify_frozen_nav_direction(report: PhysiologyReportCard) -> str:
    """Apply the EXACT frozen `SCN2A` decision rule (`grch38_benchmark.py`) zero-shot to any Nav paralog."""
    ep = report.electrophysiology
    if ep.functional_call == "gain_of_function" or (
        ep.ap_threshold_shift_mv_mean < -0.9 and ep.firing_rate_gain_ratio_mean > 1.08
    ):
        return "gain_of_function"
    if (
        ep.functional_call in ("loss_of_function", "compensated_hyperexcitability")
        or ep.dendritic_bap_ratio_mean < 0.91
        or ep.ap_threshold_shift_mv_mean > 0.75
    ):
        return "loss_of_function"
    return "benign"


def _eval_subset(
    indices: list[int],
    y_arr: np.ndarray,
    cajal_arr: np.ndarray,
    esm2_arr: np.ndarray,
    pang_arr: np.ndarray,
    rows: list[ClinVarVariantRecord],
) -> dict[str, dict[str, float]]:
    if len(indices) < 6 or len(set(y_arr[indices])) < 2:
        return {}
    y_sub = y_arr[indices]
    out: dict[str, dict[str, float]] = {
        "Cajal_Frozen_ZeroShot": {
            "auroc": round(float(roc_auc_score(y_sub, cajal_arr[indices])), 4),
            "auprc": round(float(average_precision_score(y_sub, cajal_arr[indices])), 4),
            "n_evaluated": float(len(indices)),
        },
        "ESM2_35M_Only": {
            "auroc": round(float(roc_auc_score(y_sub, esm2_arr[indices])), 4),
            "auprc": round(float(average_precision_score(y_sub, esm2_arr[indices])), 4),
            "n_evaluated": float(len(indices)),
        },
        "Pangolin_Brain_Only": {
            "auroc": round(float(roc_auc_score(y_sub, pang_arr[indices])), 4),
            "auprc": round(float(average_precision_score(y_sub, pang_arr[indices])), 4),
            "n_evaluated": float(len(indices)),
        },
    }
    for b_name in BASELINE_KEYS:
        valid_idx = [i for i in indices if rows[i].baselines.get(b_name) is not None]
        if len(valid_idx) >= 8 and len(set(y_arr[valid_idx])) == 2:
            b_vals = np.array(
                [float(rows[i].baselines[b_name]) for i in valid_idx],  # type: ignore[arg-type]
                dtype=np.float64,
            )
            m = _score_auroc_auprc(y_arr[valid_idx], b_vals)
            m["n_evaluated"] = float(len(valid_idx))
            out[b_name] = m
    return out


def _evaluate_gene_worker(
    args: tuple[str, str, int],
) -> tuple[str, dict[str, tuple[float, float, float]], list[ExperimentalVariantPrediction]]:
    """Worker process evaluating one held-out gene with 1 dedicated OpenMP thread (zero GIL contention)."""
    import torch

    torch.set_num_threads(1)
    sym, esm_model_id, n_mc_samples = args

    from cajal.heads.pretrained_wave1 import PangolinBrainRunner

    transcripts = load_heldout_transcripts()
    tm = transcripts[sym]
    clinvar_sub = [r for r in load_heldout_clinvar_cohort() if r.variant.gene_symbol == sym]
    exp_sub = [e for e in build_heldout_patch_clamp_cohort() if e.variant.gene_symbol == sym]

    all_vars = [r.variant for r in clinvar_sub] + [e.variant for e in exp_sub]
    PangolinBrainRunner.shared().prewarm_variants(tm.genomic_dna, all_vars, exons=tm.exons)

    registry = build_pretrained_wave1_registry(esm_model_id=esm_model_id)
    engine = CajalEngine(registry=registry, n_mc_samples=n_mc_samples)
    ctx = CellularContext()

    clin_scores: dict[str, tuple[float, float, float]] = {}
    for rec in clinvar_sub:
        rep = engine.run_variant(tm, rec.variant, context=ctx)
        c_sc = compute_cajal_abnormality_score(rep)
        esm_s = rep.delta_theta.get_shift("esm2_masked_marginal_llr")
        e_sc = -(esm_s.mut_value if esm_s is not None else 0.0)
        pang_s = rep.delta_theta.get_shift("pangolin_brain_max_splice_delta")
        p_sc = pang_s.mut_value if pang_s is not None else 0.0
        clin_scores[rec.variant.variant_id] = (c_sc, e_sc, p_sc)

    exp_preds: list[ExperimentalVariantPrediction] = []
    for item in exp_sub:
        rep = engine.run_variant(tm, item.variant, context=ctx)
        pred_cls = classify_frozen_nav_direction(rep)
        esm_s = rep.delta_theta.get_shift("esm2_masked_marginal_llr")
        pang_s = rep.delta_theta.get_shift("pangolin_brain_max_splice_delta")
        exp_preds.append(
            ExperimentalVariantPrediction(
                variant_id=item.variant.variant_id,
                gene_symbol=item.variant.gene_symbol,
                aa_summary=rep.delta_theta.aa_change_summary,
                truth_class=item.experimental_class,
                predicted_class=pred_cls,
                correct=(pred_cls == item.experimental_class),
                esm2_llr=esm_s.mut_value if esm_s is not None else 0.0,
                pangolin_splice=pang_s.mut_value if pang_s is not None else 0.0,
                ap_thresh_mv=rep.electrophysiology.ap_threshold_shift_mv_mean,
                firing_gain=rep.electrophysiology.firing_rate_gain_ratio_mean,
                dendritic_bap=rep.electrophysiology.dendritic_bap_ratio_mean,
                spine_vol_fold=rep.spine_structure.spine_volume_fold_change_mean,
                psd_fold=rep.spine_structure.psd_area_fold_change_mean,
                citation=item.citation,
            )
        )
    return sym, clin_scores, exp_preds


def run_heldout_generalization_benchmark(
    esm_model_id: str = "facebook/esm2_t12_35M_UR50D",
    n_mc_samples: int = 8,
    max_workers: int | None = None,
) -> tuple[HeldOutClinVarSummary, HeldOutPatchClampSummary]:
    """Run completely frozen Cajal Wave-1 + 3D Cryo-EM + Cryo-ET Plant on 5 held-out human genes."""
    clinvar_rows: list[ClinVarVariantRecord] = load_heldout_clinvar_cohort()
    exp_cohort: list[ExperimentalVariantRecord] = build_heldout_patch_clamp_cohort()

    genes = ("NF1", "SCN8A", "SCN1A", "SCN9A", "RASA1")
    workers = max_workers or min(2, os.cpu_count() or 1)
    tasks = [(g, esm_model_id, n_mc_samples) for g in genes]

    merged_clin: dict[str, tuple[float, float, float]] = {}
    preds_by_id: dict[str, ExperimentalVariantPrediction] = {}

    if workers > 1:
        import multiprocessing as mp

        ctx_mp = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx_mp) as pool:
            for _, c_map, e_list in pool.map(_evaluate_gene_worker, tasks):
                merged_clin.update(c_map)
                for p in e_list:
                    preds_by_id[p.variant_id] = p
    else:
        for t in tasks:
            _, c_map, e_list = _evaluate_gene_worker(t)
            merged_clin.update(c_map)
            for p in e_list:
                preds_by_id[p.variant_id] = p

    y_all: list[int] = []
    cajal_scores: list[float] = []
    esm2_scores: list[float] = []
    pang_scores: list[float] = []

    for rec in clinvar_rows:
        y_all.append(rec.label)
        c_sc, e_sc, p_sc = merged_clin[rec.variant.variant_id]
        cajal_scores.append(c_sc)
        esm2_scores.append(e_sc)
        pang_scores.append(p_sc)

    y_arr = np.array(y_all, dtype=np.int32)
    cajal_arr = np.array(cajal_scores, dtype=np.float64)
    esm2_arr = np.array(esm2_scores, dtype=np.float64)
    pang_arr = np.array(pang_scores, dtype=np.float64)

    all_idx = list(range(len(clinvar_rows)))
    mis_idx = [i for i, r in enumerate(clinvar_rows) if r.category == "missense"]
    spl_idx = [
        i for i, r in enumerate(clinvar_rows) if r.category in ("splice_region", "intronic")
    ]
    ptc_idx = [i for i, r in enumerate(clinvar_rows) if r.category == "nonsense"]

    per_gene: dict[str, dict[str, float]] = {}
    for sym in ("SCN8A", "SCN1A", "SCN9A", "NF1", "RASA1"):
        g_idx = [i for i, r in enumerate(clinvar_rows) if r.variant.gene_symbol == sym]
        yg = y_arr[g_idx]
        c_auc = round(float(roc_auc_score(yg, cajal_arr[g_idx])), 4)
        c_ap = round(float(average_precision_score(yg, cajal_arr[g_idx])), 4)
        e_auc = round(float(roc_auc_score(yg, esm2_arr[g_idx])), 4)
        p_auc = round(float(roc_auc_score(yg, pang_arr[g_idx])), 4)

        cadd_valid = [i for i in g_idx if clinvar_rows[i].baselines.get("CADD") is not None]
        cadd_auc = (
            _score_auroc_auprc(
                y_arr[cadd_valid],
                np.array([float(clinvar_rows[i].baselines["CADD"]) for i in cadd_valid]),  # type: ignore[arg-type]
            )["auroc"]
            if len(cadd_valid) >= 8 and len(set(y_arr[cadd_valid])) == 2
            else float("nan")
        )
        per_gene[sym] = {
            "n_variants": float(len(g_idx)),
            "n_pathogenic": float(int(np.sum(yg == 1))),
            "n_benign": float(int(np.sum(yg == 0))),
            "cajal_auroc": c_auc,
            "cajal_auprc": c_ap,
            "cadd_auroc": cadd_auc,
            "esm2_only_auroc": e_auc,
            "pangolin_only_auroc": p_auc,
        }

    clinvar_sum = HeldOutClinVarSummary(
        n_total=len(clinvar_rows),
        n_pathogenic=int(np.sum(y_arr == 1)),
        n_benign=int(np.sum(y_arr == 0)),
        n_missense=len(mis_idx),
        n_splice_or_intronic=len(spl_idx),
        n_nonsense=len(ptc_idx),
        pooled_all_metrics=_eval_subset(
            all_idx, y_arr, cajal_arr, esm2_arr, pang_arr, clinvar_rows
        ),
        missense_only_metrics=_eval_subset(
            mis_idx, y_arr, cajal_arr, esm2_arr, pang_arr, clinvar_rows
        ),
        splice_intronic_metrics=_eval_subset(
            spl_idx, y_arr, cajal_arr, esm2_arr, pang_arr, clinvar_rows
        ),
        per_gene_metrics=per_gene,
    )

    exp_preds = [preds_by_id[item.variant.variant_id] for item in exp_cohort]
    classes = ("gain_of_function", "loss_of_function", "benign")
    conf_mat: dict[str, dict[str, int]] = {t: {p: 0 for p in classes} for t in classes}
    for p in exp_preds:
        conf_mat[p.truth_class][p.predicted_class] += 1

    y_true_cls = [p.truth_class for p in exp_preds]
    y_pred_cls = [p.predicted_class for p in exp_preds]
    acc_all = sum(p.correct for p in exp_preds) / max(1, len(exp_preds))
    macro_f1 = float(
        f1_score(
            y_true_cls,
            y_pred_cls,
            labels=list(classes),
            average="macro",
        )
    )

    gof_lof_sub = [p for p in exp_preds if p.truth_class in ("gain_of_function", "loss_of_function")]
    y_gl = np.array([1 if p.truth_class == "gain_of_function" else 0 for p in gof_lof_sub])
    s_gl = np.array(
        [
            (p.firing_gain - 1.0) - 0.25 * p.ap_thresh_mv + 0.8 * (p.dendritic_bap - 1.0)
            for p in gof_lof_sub
        ]
    )
    gof_lof_auc = float(roc_auc_score(y_gl, s_gl))

    per_gene_acc: dict[str, float] = {}
    for sym in ("SCN8A", "SCN1A", "SCN9A"):
        sub = [p for p in exp_preds if p.gene_symbol == sym]
        per_gene_acc[sym] = round(sum(p.correct for p in sub) / max(1, len(sub)), 4)

    patch_sum = HeldOutPatchClampSummary(
        n_total=len(exp_preds),
        overall_3way_accuracy=round(acc_all, 4),
        overall_macro_f1=round(macro_f1, 4),
        overall_gof_vs_lof_auroc=round(gof_lof_auc, 4),
        per_gene_accuracy=per_gene_acc,
        confusion_matrix=conf_mat,
        predictions=exp_preds,
    )
    return clinvar_sum, patch_sum
