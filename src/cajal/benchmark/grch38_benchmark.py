"""Real-data GRCh38 Wave-1 Benchmark: ClinVar (vs CADD/Evo2/GPN-MSA/ESM-1b) & Patch-Clamp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from cajal.data.grch38_human import (
    ClinVarVariantRecord,
    ExperimentalVariantRecord,
    build_published_patch_clamp_cohort,
    load_grch38_clinvar_cohort,
    load_grch38_transcripts,
)
from cajal.engine import CajalEngine
from cajal.heads import build_pretrained_wave1_registry
from cajal.schemas import CellularContext, PhysiologyReportCard


@dataclass(frozen=True)
class ClinVarBenchmarkSummary:
    """ROC-AUC and PR-AUC comparison across Cajal and published foundation-model baselines."""

    n_total: int
    n_pathogenic: int
    n_benign: int
    n_coding: int
    n_noncoding_splice: int
    all_variants_metrics: dict[str, dict[str, float]]
    coding_subset_metrics: dict[str, dict[str, float]]


@dataclass(frozen=True)
class ExperimentalVariantPrediction:
    """Single-variant Cajal multi-output prediction vs experimental ground truth."""

    variant_id: str
    gene_symbol: str
    aa_summary: str
    truth_class: str
    predicted_class: str
    correct: bool
    esm2_llr: float
    pangolin_splice: float
    ap_thresh_mv: float
    firing_gain: float
    dendritic_bap: float
    spine_vol_fold: float
    psd_fold: float
    citation: str


@dataclass(frozen=True)
class PatchClampBenchmarkSummary:
    """Summary metrics and per-variant results on published SCN2A & SYNGAP1 functional cohorts."""

    scn2a_3way_accuracy: float
    scn2a_macro_f1: float
    scn2a_gof_vs_lof_auroc: float
    syngap1_accuracy: float
    overall_accuracy: float
    predictions: list[ExperimentalVariantPrediction]


def compute_cajal_abnormality_score(report: PhysiologyReportCard) -> float:
    """Scalar physiological + molecular perturbation score for binary pathogenicity ranking."""
    ep = report.electrophysiology
    sp = report.spine_structure
    dt = report.delta_theta

    esm_shift = dt.get_shift("esm2_masked_marginal_llr")
    esm_llr = esm_shift.mut_value if esm_shift is not None else 0.0

    pang_shift = dt.get_shift("pangolin_brain_max_splice_delta")
    pang_val = pang_shift.mut_value if pang_shift is not None else 0.0

    min_comp_ratio = min(c.functional_activity_ratio_mean for c in report.compartments)
    comp_deficit = max(0.0, 1.0 - min_comp_ratio)

    ephys_dev = (
        0.55 * abs(ep.ap_threshold_shift_mv_mean)
        + 3.2 * abs(ep.firing_rate_gain_ratio_mean - 1.0)
        + 3.5 * abs(ep.dendritic_bap_ratio_mean - 1.0)
    )
    spine_dev = (
        3.5 * abs(sp.spine_volume_fold_change_mean - 1.0)
        + 2.5 * abs(sp.psd_area_fold_change_mean - 1.0)
    )
    mol_dev = 3.0 * comp_deficit + 4.5 * pang_val + 0.35 * max(0.0, -esm_llr)
    return float(ephys_dev + spine_dev + mol_dev)


def classify_experimental_direction(report: PhysiologyReportCard) -> str:
    """Map Cajal's multi-modal report card onto experimental GoF / LoF / Benign classes."""
    ep = report.electrophysiology
    sp = report.spine_structure
    gene = report.delta_theta.gene_symbol

    if gene == "SCN2A":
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

    # SYNGAP1: spine enlargement / PSD maturation or spine Ras-GAP deficit indicates LoF
    spine_comp = next(c for c in report.compartments if c.compartment.value == "spine")
    if (
        sp.spine_maturation_state == "premature_maturation"
        or sp.spine_volume_fold_change_mean > 1.08
        or spine_comp.functional_activity_ratio_mean < 0.85
    ):
        return "loss_of_function"
    return "benign"


def _orient_baseline_higher_is_pathogenic(name: str, val: float) -> float:
    """Orient published baseline scores so larger values always mean higher pathogenicity."""
    # In HuggingFaceBio/clinvar-vep & songlab/clinvar:
    # CADD > 0 is higher pathogenicity; GPN-MSA, ESM-1b, NT-v2, Evo2 LLR are negative when deleterious,
    # EXCEPT in HuggingFaceBio/clinvar-vep where negated LLR was stored for some columns—check sign dynamically!
    return val


def _score_auroc_auprc(y_true: np.ndarray, raw_scores: np.ndarray) -> dict[str, float]:
    """Compute sign-invariant (properly oriented) AUROC and AUPRC."""
    auc_pos = float(roc_auc_score(y_true, raw_scores))
    oriented = raw_scores if auc_pos >= 0.5 else -raw_scores
    return {
        "auroc": round(float(roc_auc_score(y_true, oriented)), 4),
        "auprc": round(float(average_precision_score(y_true, oriented)), 4),
    }


def run_full_grch38_benchmark(
    esm_model_id: str = "facebook/esm2_t12_35M_UR50D",
    n_mc_samples: int = 8,
) -> tuple[ClinVarBenchmarkSummary, PatchClampBenchmarkSummary]:
    """Execute both ClinVar and Patch-Clamp/Variomics benchmarks using real Pangolin + ESM-2."""
    registry = build_pretrained_wave1_registry(esm_model_id=esm_model_id)
    engine = CajalEngine(registry=registry, n_mc_samples=n_mc_samples)
    transcripts = load_grch38_transcripts()
    ctx = CellularContext()

    # --- Task A: Real GRCh38 ClinVar Benchmark (Coding + Non-coding/Splice) ---
    clinvar_rows: list[ClinVarVariantRecord] = load_grch38_clinvar_cohort()
    y_all: list[int] = []
    cajal_scores: list[float] = []
    esm2_only_scores: list[float] = []
    pangolin_only_scores: list[float] = []

    for rec in clinvar_rows:
        rep = engine.run_variant(transcripts[rec.variant.gene_symbol], rec.variant, context=ctx)
        y_all.append(rec.label)
        cajal_scores.append(compute_cajal_abnormality_score(rep))

        esm_s = rep.delta_theta.get_shift("esm2_masked_marginal_llr")
        esm2_only_scores.append(-(esm_s.mut_value if esm_s is not None else 0.0))

        pang_s = rep.delta_theta.get_shift("pangolin_brain_max_splice_delta")
        pangolin_only_scores.append(pang_s.mut_value if pang_s is not None else 0.0)

    y_arr = np.array(y_all, dtype=np.int32)
    all_metrics: dict[str, dict[str, float]] = {
        "Cajal_Full_Plant (Pangolin+ESM2+NMD+UOT)": {
            "auroc": round(float(roc_auc_score(y_arr, cajal_scores)), 4),
            "auprc": round(float(average_precision_score(y_arr, cajal_scores)), 4),
        },
        "ESM2_35M_MaskedMarginal_Only": {
            "auroc": round(float(roc_auc_score(y_arr, esm2_only_scores)), 4),
            "auprc": round(float(average_precision_score(y_arr, esm2_only_scores)), 4),
        },
        "Pangolin_Brain_ResNet_Only": {
            "auroc": round(float(roc_auc_score(y_arr, pangolin_only_scores)), 4),
            "auprc": round(float(average_precision_score(y_arr, pangolin_only_scores)), 4),
        },
    }

    # Evaluate published foundation-model baselines on the coding subset where all baselines exist
    coding_indices = [i for i, r in enumerate(clinvar_rows) if r.category == "coding"]
    y_cod = y_arr[coding_indices]
    coding_metrics: dict[str, dict[str, float]] = {
        "Cajal_Full_Plant": {
            "auroc": round(float(roc_auc_score(y_cod, np.array(cajal_scores)[coding_indices])), 4),
            "auprc": round(
                float(average_precision_score(y_cod, np.array(cajal_scores)[coding_indices])), 4
            ),
        },
        "ESM2_35M_Only": {
            "auroc": round(
                float(roc_auc_score(y_cod, np.array(esm2_only_scores)[coding_indices])), 4
            ),
            "auprc": round(
                float(average_precision_score(y_cod, np.array(esm2_only_scores)[coding_indices])),
                4,
            ),
        },
    }

    for b_name in ("CADD", "GPN-MSA", "Evo2-7B", "NT-v2", "ESM-1b"):
        valid_idx = [
            i for i in coding_indices if clinvar_rows[i].baselines.get(b_name) is not None
        ]
        if len(valid_idx) >= 10 and len(set(y_arr[valid_idx])) == 2:
            b_vals = np.array(
                [float(clinvar_rows[i].baselines[b_name]) for i in valid_idx],  # type: ignore[arg-type]
                dtype=np.float64,
            )
            m = _score_auroc_auprc(y_arr[valid_idx], b_vals)
            m["n_evaluated"] = float(len(valid_idx))
            coding_metrics[b_name] = m

    clinvar_summary = ClinVarBenchmarkSummary(
        n_total=len(clinvar_rows),
        n_pathogenic=int(np.sum(y_arr == 1)),
        n_benign=int(np.sum(y_arr == 0)),
        n_coding=len(coding_indices),
        n_noncoding_splice=len(clinvar_rows) - len(coding_indices),
        all_variants_metrics=all_metrics,
        coding_subset_metrics=coding_metrics,
    )

    # --- Task B: Published Experimental Patch-Clamp & Variomics Directionality Cohort ---
    exp_cohort: list[ExperimentalVariantRecord] = build_published_patch_clamp_cohort()
    exp_preds: list[ExperimentalVariantPrediction] = []

    for item in exp_cohort:
        rep = engine.run_variant(transcripts[item.variant.gene_symbol], item.variant, context=ctx)
        pred_cls = classify_experimental_direction(rep)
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

    scn_preds = [p for p in exp_preds if p.gene_symbol == "SCN2A"]
    syn_preds = [p for p in exp_preds if p.gene_symbol == "SYNGAP1"]

    scn_y_true = [p.truth_class for p in scn_preds]
    scn_y_pred = [p.predicted_class for p in scn_preds]
    scn_acc = sum(p.correct for p in scn_preds) / max(1, len(scn_preds))
    scn_f1 = float(
        f1_score(
            scn_y_true,
            scn_y_pred,
            labels=["gain_of_function", "loss_of_function", "benign"],
            average="macro",
        )
    )

    # Continuous GoF vs LoF separation score: (firing_gain - 1) - 0.25 * ap_thresh_mv + 0.5*(bAP - 1)
    gof_lof_sub = [p for p in scn_preds if p.truth_class in ("gain_of_function", "loss_of_function")]
    y_gl = np.array([1 if p.truth_class == "gain_of_function" else 0 for p in gof_lof_sub])
    s_gl = np.array(
        [
            (p.firing_gain - 1.0) - 0.25 * p.ap_thresh_mv + 0.8 * (p.dendritic_bap - 1.0)
            for p in gof_lof_sub
        ]
    )
    gof_lof_auc = float(roc_auc_score(y_gl, s_gl))

    syn_acc = sum(p.correct for p in syn_preds) / max(1, len(syn_preds))
    overall_acc = sum(p.correct for p in exp_preds) / max(1, len(exp_preds))

    patch_summary = PatchClampBenchmarkSummary(
        scn2a_3way_accuracy=round(scn_acc, 4),
        scn2a_macro_f1=round(scn_f1, 4),
        scn2a_gof_vs_lof_auroc=round(gof_lof_auc, 4),
        syngap1_accuracy=round(syn_acc, 4),
        overall_accuracy=round(overall_acc, 4),
        predictions=exp_preds,
    )
    return clinvar_summary, patch_summary
