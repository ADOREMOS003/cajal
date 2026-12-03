"""Integration tests for real PyTorch Pangolin Brain + Meta ESM-2 on full GRCh38 SCN2A/SYNGAP1."""

from __future__ import annotations

from cajal.benchmark.grch38_benchmark import classify_experimental_direction
from cajal.data.grch38_human import (
    load_grch38_clinvar_cohort,
    load_grch38_transcripts,
    make_grch38_protein_snv,
    make_grch38_splice_donor_snv,
)
from cajal.engine import CajalEngine
from cajal.heads import (
    Esm2Runner,
    PangolinBrainRunner,
    build_pretrained_wave1_registry,
)
from cajal.sequence.extractor import SequenceExtractor


def test_grch38_full_length_transcripts_match_canonical_human_proteins() -> None:
    models = load_grch38_transcripts()
    extractor = SequenceExtractor()

    scn2a = models["SCN2A"]
    syngap1 = models["SYNGAP1"]
    assert len(scn2a.exons) == 26
    assert len(syngap1.exons) == 19

    # Extract WT protein via a benign control variant
    r19k = make_grch38_protein_snv(scn2a, 19, "R", "K", "SCN2A_p.R19K")
    scn_bundle = extractor.extract(scn2a, r19k)
    assert len(scn_bundle.wt.protein_aa) == 2005
    assert scn_bundle.wt.protein_aa.startswith("MAQSVLVPPG")
    assert scn_bundle.aa_change_summary == "p.R19K"

    s535t = make_grch38_protein_snv(syngap1, 535, "S", "T", "SYNGAP1_p.S535T")
    syn_bundle = extractor.extract(syngap1, s535t)
    assert len(syn_bundle.wt.protein_aa) == 1343
    assert syn_bundle.wt.protein_aa.startswith("MSRSRASIHR")
    assert syn_bundle.wt.protein_aa.endswith(("QTRV", "NTADH"))

    clinvar = load_grch38_clinvar_cohort()
    assert len(clinvar) >= 120


def test_real_pangolin_brain_resnet_detects_grch38_splice_donor_ablation() -> None:
    models = load_grch38_transcripts()
    scn2a = models["SCN2A"]
    pangolin = PangolinBrainRunner.shared()

    donor_snv = make_grch38_splice_donor_snv(scn2a, 12, "SCN2A_E12_+1G>A")
    loss, gain = pangolin.score_variant_window(
        scn2a.genomic_dna, donor_snv.pos, donor_snv.ref, donor_snv.alt, exons=scn2a.exons
    )
    assert abs(loss) > 0.45

    missense_ctrl = make_grch38_protein_snv(scn2a, 19, "R", "K", "SCN2A_p.R19K")
    m_loss, m_gain = pangolin.score_variant_window(
        scn2a.genomic_dna, missense_ctrl.pos, missense_ctrl.ref, missense_ctrl.alt, exons=scn2a.exons
    )
    assert max(abs(m_loss), m_gain) < 0.08


def test_real_esm2_and_cajal_separate_gof_lof_and_benign_on_grch38() -> None:
    models = load_grch38_transcripts()
    scn2a = models["SCN2A"]
    syngap1 = models["SYNGAP1"]

    registry = build_pretrained_wave1_registry()
    engine = CajalEngine(registry=registry, n_mc_samples=6)

    # 1. Benign gnomAD control: R19K
    rep_benign = engine.run_variant(
        scn2a, make_grch38_protein_snv(scn2a, 19, "R", "K", "SCN2A_p.R19K")
    )
    assert classify_experimental_direction(rep_benign) == "benign"

    # 2. Canonical neonatal epilepsy Gain-of-Function: R1882Q
    rep_gof = engine.run_variant(
        scn2a, make_grch38_protein_snv(scn2a, 1882, "R", "Q", "SCN2A_p.R1882Q")
    )
    assert classify_experimental_direction(rep_gof) == "gain_of_function"

    # 3. Canonical pore selectivity Loss-of-Function: R937C
    rep_lof = engine.run_variant(
        scn2a, make_grch38_protein_snv(scn2a, 937, "R", "C", "SCN2A_p.R937C")
    )
    assert classify_experimental_direction(rep_lof) == "loss_of_function"

    # 4. Canonical SYNGAP1 nonsense haploinsufficiency: R579*
    rep_syn = engine.run_variant(
        syngap1, make_grch38_protein_snv(syngap1, 579, "R", "*", "SYNGAP1_p.R579Ter")
    )
    assert classify_experimental_direction(rep_syn) == "loss_of_function"
    assert rep_syn.spine_structure.spine_maturation_state == "premature_maturation"


def test_cryoem_3d_replaces_1d_scn2a_domains_and_cryoet_census_grounds_plant() -> None:
    from cajal.data.cryoem_3d import load_nav_cryoem_table
    from cajal.data.cryoet_census import get_cryoet_plant_vectors, load_cryoet_compartment_census

    models = load_grch38_transcripts()
    scn2a = models["SCN2A"]
    # Verify 1D domain intervals are completely removed on GRCh38 SCN2A
    assert scn2a.domains == []

    meta, res_table = load_nav_cryoem_table()
    assert meta["primary_pdb"] == "6J8E"
    assert "7W9K" in meta["paralog_pdbs"] and "6J8G" in meta["paralog_pdbs"]
    assert len(res_table) == 2005

    # Pore selectivity LoF R937 is resolved in 6J8E at 3.0 A within 11 A of the DEKA pore axis
    r937 = res_table[937]
    assert r937.source_pdb == "6J8E"
    assert r937.dist_pore_axis_a is not None and r937.dist_pore_axis_a < 12.0

    # C-terminal GoF R1882 is bridged via 2.2 A 7W9K EF-hand cryo-EM density
    r1882 = res_table[1882]
    assert r1882.source_pdb == "7W9K"
    assert r1882.is_well_ordered_cryoem_density

    # Benign flexible linker polymorphism G1522 has high cryo-EM B-factor (>85 A^2) -> filtered as disordered
    g1522 = res_table[1522]
    assert not g1522.is_well_ordered_cryoem_density

    # Verify EMPIAR/EMDB neuronal cryo-ET compartment census vectors
    census = load_cryoet_compartment_census()
    assert len(census) == 6
    ribo_w, prot_m, spine_c = get_cryoet_plant_vectors()
    assert ribo_w[0] == 1.0  # Soma highest ribosomal capacity
    assert ribo_w[2] > ribo_w[1]  # Proximal dendrite > AIS (EMPIAR-10804)
    assert spine_c.ampar_per_psd_mean == 54.0
    assert "EMPIAR-12109" in spine_c.empiar_accessions
