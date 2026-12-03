"""Tests for held-out multi-gene generalization, two-state cryo-EM ΔΔG, E-I microcircuit, and HH/WB traces."""

from __future__ import annotations

from cajal.benchmark.heldout_benchmark import classify_frozen_nav_direction
from cajal.data.cryoem_3d import map_nav_sequence_to_cryoem
from cajal.data.grch38_human import build_published_patch_clamp_cohort, make_grch38_protein_snv
from cajal.data.heldout_human import (
    build_heldout_patch_clamp_cohort,
    load_heldout_clinvar_cohort,
    load_heldout_transcripts,
)
from cajal.engine import CajalEngine
from cajal.heads import build_pretrained_wave1_registry
from cajal.schemas import CellularContext
from cajal.sequence.extractor import SequenceExtractor


def test_heldout_transcripts_clinvar_and_expanded_cohort_size() -> None:
    """Verify all 5 held-out GRCh38 transcripts, 240 ClinVar variants, and N >= 60 total patch-clamp set."""
    models = load_heldout_transcripts()
    expected_lengths = {
        "SCN8A": 1980,
        "SCN1A": 2009,
        "SCN9A": 1988,
        "NF1": 2839,
        "RASA1": 1047,
    }
    extractor = SequenceExtractor()

    for sym, exp_len in expected_lengths.items():
        tm = models[sym]
        dummy_var = make_grch38_protein_snv(tm, 1, "M", "L", f"{sym}_M1L_probe")
        bundle = extractor.extract(tm, dummy_var)
        assert len(bundle.wt.protein_aa) == exp_len

    clinvar = load_heldout_clinvar_cohort()
    assert len(clinvar) == 240
    assert sum(r.label == 1 for r in clinvar) == 120
    assert sum(r.label == 0 for r in clinvar) == 120

    total_exp = len(build_published_patch_clamp_cohort()) + len(build_heldout_patch_clamp_cohort())
    assert total_exp >= 60


def test_two_state_cryoem_alignment_and_ddg_features() -> None:
    """Verify Open (7FBS) vs Fast-Inactivated (6J8E/7W9K/7DTD/8FHD) state-selective stabilization."""
    models = load_heldout_transcripts()
    extractor = SequenceExtractor()

    scn8a_var = make_grch38_protein_snv(models["SCN8A"], 1768, "N", "D", "SCN8A_N1768D")
    scn8a_wt_aa = extractor.extract(models["SCN8A"], scn8a_var).wt.protein_aa
    map_8a = map_nav_sequence_to_cryoem(scn8a_wt_aa)

    # SCN8A N1768D (distal DIV-S6 GoF) shifts >4 A and gains contacts in inactivated state vs Open 7FBS
    assert map_8a[1768].stabilizes_inactivated_over_open
    assert map_8a[1872].stabilizes_inactivated_over_open
    # SCN8A G1451S (DIII-S6 LoF) is rigid/open-stabilized (does NOT selectively stabilize inactivated state)
    assert not map_8a[1451].stabilizes_inactivated_over_open

    scn1a_var = make_grch38_protein_snv(models["SCN1A"], 1499, "F", "L", "SCN1A_F1499L")
    scn1a_wt_aa = extractor.extract(models["SCN1A"], scn1a_var).wt.protein_aa
    map_1a = map_nav_sequence_to_cryoem(scn1a_wt_aa)

    # SCN1A F1499 (IFM lid) is unbound in Open 7FBS and docked in inactivated ensemble -> stabilizes_inactivated
    assert map_1a[1499].min_ensemble_b_factor is not None and map_1a[1499].min_ensemble_b_factor <= 35.0
    assert map_1a[1499].stabilizes_inactivated_over_open
    assert map_1a[1670].stabilizes_inactivated_over_open


def test_ei_microcircuit_dravet_paradox_and_biophysical_traces() -> None:
    """Verify SCN1A Dravet LoF disinhibits pyramidal network while SCN8A GoF is rescued by Na+ blockers."""
    models = load_heldout_transcripts()
    cohort = {r.variant.variant_id: r for r in build_heldout_patch_clamp_cohort()}
    engine = CajalEngine(registry=build_pretrained_wave1_registry(), n_mc_samples=4)
    ctx = CellularContext()

    # 1. SCN1A p.R946C (Dravet syndrome pore LoF): PV+ interneuron hypoexcitable -> network disinhibition!
    rep_dravet = engine.run_variant(models["SCN1A"], cohort["SCN1A_p.R946C"].variant, context=ctx)
    assert classify_frozen_nav_direction(rep_dravet) == "loss_of_function"
    assert rep_dravet.ei_microcircuit is not None
    ei_d = rep_dravet.ei_microcircuit
    assert ei_d.mut_pv_interneuron_rate_hz < ei_d.wt_pv_interneuron_rate_hz
    assert ei_d.mut_pyramidal_rate_hz > ei_d.wt_pyramidal_rate_hz
    assert ei_d.circuit_phenotype == "network_hyperexcitability_disinhibition"
    assert ei_d.na_blocker_response in ("paradoxical_aggravation", "contraindicated_lof")

    # 2. SCN8A p.R1872W (DEE13 GoF): Direct pyramidal hyperexcitability rescued by Na+ blocker!
    rep_dee13 = engine.run_variant(models["SCN8A"], cohort["SCN8A_p.R1872W"].variant, context=ctx)
    assert classify_frozen_nav_direction(rep_dee13) == "gain_of_function"
    assert rep_dee13.ei_microcircuit is not None
    ei_8 = rep_dee13.ei_microcircuit
    assert ei_8.mut_pyramidal_rate_hz > ei_8.wt_pyramidal_rate_hz
    assert ei_8.circuit_phenotype == "network_hyperexcitability_direct_excitatory"
    assert ei_8.na_blocker_response == "rescues_hyperexcitability"

    # 3. Two-state cryo-EM resolves previously missed IFM lid (F1499L), N1768D, and G1451S!
    rep_ifm = engine.run_variant(models["SCN1A"], cohort["SCN1A_p.F1499L"].variant, context=ctx)
    rep_n1768d = engine.run_variant(models["SCN8A"], cohort["SCN8A_p.N1768D"].variant, context=ctx)
    rep_g1451s = engine.run_variant(models["SCN8A"], cohort["SCN8A_p.G1451S"].variant, context=ctx)
    assert classify_frozen_nav_direction(rep_ifm) == "gain_of_function"
    assert classify_frozen_nav_direction(rep_n1768d) == "gain_of_function"
    assert classify_frozen_nav_direction(rep_g1451s) == "loss_of_function"

    # 4. Continuous biophysical traces & spatial bAP profile populated
    assert rep_dee13.biophysical_traces is not None
    tr = rep_dee13.biophysical_traces
    assert len(tr.time_ms) == len(tr.wt_pyramidal_v_mv) == len(tr.mut_pyramidal_v_mv) >= 200
    assert len(tr.fi_currents_ua_cm2) == len(tr.mut_pyramidal_fi_hz) == 8
    assert len(tr.bap_distances_um) == len(tr.mut_bap_amplitude_mv) == 9
