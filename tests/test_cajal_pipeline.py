"""End-to-end tests for Cajal's SequenceExtractor, 7-slot Registry, GFlowNet, and Plant."""

from __future__ import annotations

from pathlib import Path

import pytest

from cajal import (
    CajalEngine,
    CellularContext,
    DevelopmentalStage,
    HeadSlot,
    SequenceExtractor,
    VariantSpec,
    build_default_registry,
)
from cajal.data import build_benchmark_variants, build_scn2a_locus, build_syngap1_locus
from cajal.isoforms import compute_isoform_posterior


def test_seven_slot_registry_complete_and_wave_filtered() -> None:
    registry = build_default_registry()
    assert registry.missing_slots() == []
    assert len(registry.active_heads(max_wave=3)) == 7

    wave1_slots = {h.slot for h in registry.active_heads(max_wave=1)}
    assert wave1_slots == {
        HeadSlot.FAST_SPLICE_KINETICS,
        HeadSlot.UOT_SINK,
        HeadSlot.GENE_EMBEDDING,
    }


def test_sequence_extractor_synchronizes_slices_and_detects_55nt_nmd() -> None:
    extractor = SequenceExtractor()
    benchmarks = build_benchmark_variants()

    syngap_locus, syngap_ptc = benchmarks["SYNGAP1_E2_p.Q13Ter_NMD"]
    bundle = extractor.extract(syngap_locus, syngap_ptc)

    assert bundle.wt.protein_aa.endswith("QTRV")
    assert not bundle.wt.ptc_info.has_premature_stop
    assert bundle.mut.ptc_info.has_premature_stop
    assert bundle.mut.ptc_info.nt_upstream_of_last_ejc >= 55
    assert bundle.mut.ptc_info.triggers_nmd_55nt_rule
    assert bundle.aa_change_summary == "p.Q13*"


def test_sequence_extractor_frameshift_indel_coordinate_projection() -> None:
    extractor = SequenceExtractor()
    syngap_locus = build_syngap1_locus()
    e2_start = syngap_locus.exons[1].start

    # 1-nt insertion inside Exon 2 causes a frameshift
    fs_var = VariantSpec(
        variant_id="SYNGAP1_E2_insA_fs",
        gene_symbol="SYNGAP1",
        pos=e2_start + 4,
        ref=syngap_locus.genomic_dna[e2_start + 4],
        alt=syngap_locus.genomic_dna[e2_start + 4] + "A",
    )
    bundle = extractor.extract(syngap_locus, fs_var)
    assert bundle.mut.ptc_info.is_frameshift
    assert "fs*" in bundle.aa_change_summary


def test_isoform_gflownet_switches_5n_to_5a_across_development_and_splice_ablation() -> None:
    extractor = SequenceExtractor()
    scn2a = build_scn2a_locus()
    benchmarks = build_benchmark_variants()
    _, splice_lof = benchmarks["SCN2A_E6_donor_GT>AT_LoF"]

    bundle = extractor.extract(scn2a, splice_lof)

    neonatal_post = compute_isoform_posterior(bundle, DevelopmentalStage.NEONATAL)
    adult_post = compute_isoform_posterior(bundle, DevelopmentalStage.ADULT)

    wt_5n_neonatal = sum(
        p for iso, p in neonatal_post.wt_probabilities.items() if "5N" in iso.split("+")
    )
    wt_5n_adult = sum(
        p for iso, p in adult_post.wt_probabilities.items() if "5N" in iso.split("+")
    )
    assert wt_5n_neonatal > 0.65
    assert wt_5n_adult < 0.25

    # Disrupting Exon 6 canonical GT donor should produce a strong JS shift if alternative,
    # or for constitutive E6 verify mutually exclusive exon 5N disruption shifts posterior:
    e5a_end = scn2a.exons[2].end  # 5' GT donor right after alternative exon 5A
    e5a_donor_var = VariantSpec(
        variant_id="SCN2A_5A_donor_GT>AT",
        gene_symbol="SCN2A",
        pos=e5a_end,
        ref=scn2a.genomic_dna[e5a_end],
        alt="A",
    )
    e5a_bundle = extractor.extract(scn2a, e5a_donor_var)
    e5a_adult_post = compute_isoform_posterior(e5a_bundle, DevelopmentalStage.ADULT)
    mut_5a_adult = sum(
        p for iso, p in e5a_adult_post.mut_probabilities.items() if "5A" in iso.split("+")
    )
    wt_5a_adult = sum(
        p for iso, p in e5a_adult_post.wt_probabilities.items() if "5A" in iso.split("+")
    )
    assert mut_5a_adult < wt_5a_adult - 0.50
    assert e5a_adult_post.js_divergence > 0.25


def test_end_to_end_flagship_phenotypes_and_homeostatic_compensation(tmp_path: Path) -> None:
    engine = CajalEngine(cache_dir=tmp_path / "cache", n_mc_samples=32)
    benchmarks = build_benchmark_variants()

    # 1. SCN2A IFM inactivation-gate missense -> Gain of Function
    scn_locus, scn_gof = benchmarks["SCN2A_IFM_p.F38L_GoF"]
    rep_gof = engine.run_variant(scn_locus, scn_gof)
    assert rep_gof.electrophysiology.functional_call == "gain_of_function"
    assert rep_gof.electrophysiology.ap_threshold_shift_mv_mean < -1.5
    assert rep_gof.electrophysiology.firing_rate_gain_ratio_mean > 1.15

    # Second call with identical inputs hits disk/memory cache across all 7 heads
    hits_before = engine.cache.hits
    _ = engine.run_variant(scn_locus, scn_gof)
    assert engine.cache.hits == hits_before + 7

    # 2. SYNGAP1 Exon 2 nonsense -> 55-nt NMD sink surge -> Spine premature maturation
    syn_locus, syn_ptc = benchmarks["SYNGAP1_E2_p.Q13Ter_NMD"]
    rep_syn = engine.run_variant(syn_locus, syn_ptc)
    mrna_shift = rep_syn.delta_theta.get_shift("mrna_decay_rate_hr")
    assert mrna_shift is not None and mrna_shift.mut_value > 5.0 * mrna_shift.wt_value
    assert rep_syn.spine_structure.spine_maturation_state == "premature_maturation"
    assert rep_syn.spine_structure.psd_area_fold_change_mean > 1.25
    assert rep_syn.spine_structure.spine_volume_fold_change_mean > 1.30

    # 3. Heterozygous SCN2A nonsense with vs without closed-loop Kv compensation
    e6_start = scn_locus.exons[3].start
    # Mutate GAG (Glu, codon 12 in E6: offset 36) -> TAG nonsense upstream of E6|E7 junction?
    # Note E6|E7 is the last EJC; put nonsense in Exon 1 codon 4 (GAA -> TAA at offset 9 + 12 = 21)
    e1_start = scn_locus.exons[0].start
    scn_ptc = VariantSpec(
        variant_id="SCN2A_E1_p.E5Ter_Haplo",
        gene_symbol="SCN2A",
        pos=e1_start + 9 + 12,
        ref="G",
        alt="T",
    )
    rep_fb_on = engine.run_variant(
        scn_locus, scn_ptc, context=CellularContext(enable_homeostatic_feedback=True)
    )
    rep_fb_off = engine.run_variant(
        scn_locus, scn_ptc, context=CellularContext(enable_homeostatic_feedback=False)
    )
    # Dendritic bAP drops due to ~50% Nav1.2 loss, while Kv compensation elevates f-I gain vs uncompensated!
    assert rep_fb_on.electrophysiology.dendritic_bap_ratio_mean < 0.72
    assert (
        rep_fb_on.electrophysiology.firing_rate_gain_ratio_mean
        > rep_fb_off.electrophysiology.firing_rate_gain_ratio_mean + 0.15
    )


def test_reference_mismatch_raises_value_error() -> None:
    extractor = SequenceExtractor()
    scn2a = build_scn2a_locus()
    bad_var = VariantSpec(
        variant_id="bad_ref",
        gene_symbol="SCN2A",
        pos=0,
        ref="T" if scn2a.genomic_dna[0] != "T" else "A",
        alt="C",
    )
    with pytest.raises(ValueError, match="Reference mismatch"):
        extractor.extract(scn2a, bad_var)


def test_alphagenome_license_guard_blocks_ml_training_and_llm_ingestion() -> None:
    from cajal import (
        AlphaGenomeInferenceOnlyHead,
        LicensePolicyViolationError,
        UsageMode,
    )

    registry = build_default_registry()
    registry.register(AlphaGenomeInferenceOnlyHead(), overwrite=True)
    engine = CajalEngine(registry=registry, n_mc_samples=8)

    benchmarks = build_benchmark_variants()
    scn_locus, scn_gof = benchmarks["SCN2A_IFM_p.F38L_GoF"]

    # 1. Blocked when compiling priors to train downstream ML models (neural SDE, GFlowNet, etc.)
    with pytest.raises(LicensePolicyViolationError, match="prohibits training downstream ML"):
        engine.compile_delta_theta(
            scn_locus,
            scn_gof,
            context=CellularContext(usage_mode=UsageMode.DOWNSTREAM_ML_TRAINING),
        )

    # 2. Blocked when routing outputs into external LLM APIs
    with pytest.raises(LicensePolicyViolationError, match="external LLM APIs"):
        engine.compile_delta_theta(
            scn_locus,
            scn_gof,
            context=CellularContext(usage_mode=UsageMode.LLM_AGENT_INGESTION),
        )

    # 3. Allowed strictly for non-commercial zero-shot research inference
    bundle = engine.compile_delta_theta(
        scn_locus,
        scn_gof,
        context=CellularContext(usage_mode=UsageMode.NONCOMMERCIAL_INFERENCE_ONLY),
    )
    txn_shift = bundle.get_shift("ca_activity_txn_gain")
    assert txn_shift is not None
    assert txn_shift.model_name == "AlphaGenome_InferenceOnly_API_v1"
