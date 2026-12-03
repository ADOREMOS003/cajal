"""Reference flagship mammalian mini-loci (`SCN2A` and `SYNGAP1`) and benchmark variants."""

from __future__ import annotations

from cajal.schemas import (
    DevelopmentalStage,
    ExonSpec,
    FunctionalDomain,
    TranscriptModel,
    VariantSpec,
)


def _assemble_locus(
    promoter: str,
    exon_tuples: list[tuple[str, str, bool, str | None, dict[DevelopmentalStage, float]]],
    intron_body: str = "GTAAGT" + ("C" * 24) + "TTTTTTACAG",
) -> tuple[str, int, list[ExonSpec]]:
    """Assemble genomic DNA with canonical GT...AG introns between consecutive exons."""
    pieces: list[str] = [promoter]
    cursor = len(promoter)
    exons: list[ExonSpec] = []

    for idx, (eid, seq, is_alt, mx_grp, dev_bias) in enumerate(exon_tuples):
        start = cursor
        pieces.append(seq)
        cursor += len(seq)
        exons.append(
            ExonSpec(
                exon_id=eid,
                start=start,
                end=cursor,
                is_alternative=is_alt,
                mutually_exclusive_group=mx_grp,
                developmental_bias=dev_bias,
            )
        )
        if idx < len(exon_tuples) - 1:
            pieces.append(intron_body)
            cursor += len(intron_body)

    return "".join(pieces), len(promoter), exons


def build_scn2a_locus() -> TranscriptModel:
    """Construct flagship `SCN2A` (Nav1.2) multi-exon locus with mutually exclusive exons 5N/5A."""
    promoter = "GGGCTGACGTCACCCCCTAAAAATAGGCGC"  # Contains CREB (TGACGTCA) and MEF2 (CTAAAAAT)
    utr5 = "AGAGCCACC"  # Optimal Kozak -3 A before AUG (+4 G from ATGGCC)

    # Exon 1: 5'UTR (9 nt) + 12 codons (36 nt) = 45 nt
    e1_cds = "ATGGCCGAGCTGGAAGAAATCGTGCTGGCCATCGAG"  # MAELEEIVLAIE (contains ESE GAAGAA)
    exon1 = utr5 + e1_cds

    # Mutually exclusive Exon 5N vs Exon 5A: 10 codons (30 nt) each
    exon_5n = "AACGTGTTCCTGGCCATCGAAGAAAACGAG"  # NVFLAIEENE
    exon_5a = "GACGTGTTCCTGGCCATCGAAGAATACGAG"  # DVFLAIEEYE

    # Exon 6 (S4 voltage sensor + pore): 14 codons (42 nt)
    # Codons: CGC(R) GTG(V) CGC(R) CTG(L) CGC(R) ATC(I) TTC(F) AAG(K) CTG(L) GCC(A) ACC(T) GGC(G) GAG(E) TGG(W)
    exon6 = "CGCGTGCGCCTGCGCATCTTCAAGCTGGCCACCGGCGAGTGG"  # RVRLRIFKLATGEW

    # Exon 7 (Fast inactivation IFM latch + AIS Ankyrin-G ESL/EES anchoring + Stop + 3'UTR)
    # Codons (14): ATC(I) TTC(F) ATG(M) ACC(T) GAG(E) GAG(E) AGC(S) CTG(L) GAG(E) AGC(S) CTG(L) AAG(K) CAG(Q) TAA(*)
    e7_cds = "ATCTTCATGACCGAGGAGAGCCTGGAGAGCCTGAAGCAGTAA"
    utr3 = "CCCACACCCGGGTTTTTATCCT"
    exon7 = e7_cds + utr3

    dna, prom_end, exons = _assemble_locus(
        promoter=promoter,
        exon_tuples=[
            ("E1", exon1, False, None, {}),
            (
                "5N",
                exon_5n,
                True,
                "exon5",
                {
                    DevelopmentalStage.NEONATAL: 1.6,
                    DevelopmentalStage.JUVENILE: -0.2,
                    DevelopmentalStage.ADULT: -1.5,
                },
            ),
            (
                "5A",
                exon_5a,
                True,
                "exon5",
                {
                    DevelopmentalStage.NEONATAL: -1.2,
                    DevelopmentalStage.JUVENILE: 0.9,
                    DevelopmentalStage.ADULT: 1.8,
                },
            ),
            ("E6", exon6, False, None, {}),
            ("E7", exon7, False, None, {}),
        ],
    )

    # AA layout in default E1(12) + 5A(10) + E6(14) + E7(13) = 49 aa:
    # 0..12: N-term, 12..22: Exon 5A, 22..30: S4 voltage sensor (RVRLRIFK),
    # 30..36: Pore loop (LATGEW), 36..40: Inactivation gate (IFMT), 40..47: AIS anchor (EESLESL)
    domains = [
        FunctionalDomain(name="D1_S4_sensor", role="voltage_sensor", aa_start=22, aa_end=30),
        FunctionalDomain(name="Pore_selectivity", role="pore_loop", aa_start=30, aa_end=36),
        FunctionalDomain(name="D3_D4_IFM_gate", role="inactivation_gate", aa_start=36, aa_end=40),
        FunctionalDomain(name="AnkyrinG_AIS_motif", role="ais_anchoring", aa_start=40, aa_end=47),
    ]

    conservation = [True] * len(dna)
    return TranscriptModel(
        gene_symbol="SCN2A",
        transcript_id="ENST_SCN2A_MINI_5A",
        gene_family="voltage_gated_sodium_channel",
        genomic_dna=dna,
        promoter_end=prom_end,
        exons=exons,
        default_included_exons=["E1", "5A", "E6", "E7"],
        cds_start_in_mrna=len(utr5),
        ortholog_conservation_mask=conservation,
        domains=domains,
    )


def build_syngap1_locus() -> TranscriptModel:
    """Construct flagship `SYNGAP1` multi-exon locus sensitive to 55-nt EJC NMD and alpha1 PDZ loss."""
    promoter = "GGGCGTCAAGGCTGACGTCATTATTTCCGC"
    utr5 = "GAGCCACC"  # 8 nt 5'UTR

    # Exon 1: 8 nt 5'UTR + 12 codons (36 nt) = 44 nt
    exon1 = utr5 + "ATGAGCCTGGAAGAAATCGGCGCCGTGCTGGCCAAG"

    # Exon 2 (Ras-GAP catalytic core — 24 codons = 72 nt; >55 nt upstream of E3/E4 EJC!)
    # Codon 0 in E2 is CAG (Q) -> C>T creates TAG premature stop 72 + 66 = 138 nt upstream of last EJC!
    exon2 = (
        "CAGTTCCTGCGCGCCATCAACGAGCTGGAAGAA"
        "GGCGCCGTGTTCCTGCGCGCCATCAACGAGCTGAAG"
        "GAG"
    )  # 72 nt = 24 codons

    # Exon 3 (Synaptic scaffold linker — 22 codons = 66 nt; E3|E4 boundary is the LAST EJC)
    exon3 = (
        "GCCGAGGCCCTGGAAGAAGTGCTGGCCATCGAG"
        "GCCGAGGCCCTGGAAGAAGTGCTGGCCATCGAG"
    )  # 66 nt = 22 codons

    # Exon 4 (Alpha1 C-terminal coiled-coil + QTRV PDZ-binding motif + TAA + dendritic 3'UTR)
    # 12 codons + stop = 39 nt
    e4_cds = "GAGAAGCTGCTGGCCGAGCAGCAGACCCGCGTGTAA"  # EKLLAEQQTRV* (ends with QTRV!)
    utr3 = "GGGACACCCAAAUUUUUAUGGAGGACACCC".replace("U", "T")  # Dendritic zipcodes + CPE
    exon4 = e4_cds + utr3

    dna, prom_end, exons = _assemble_locus(
        promoter=promoter,
        exon_tuples=[
            ("E1", exon1, False, None, {}),
            ("E2", exon2, False, None, {}),
            ("E3", exon3, False, None, {}),
            ("E4", exon4, False, None, {}),
        ],
    )

    domains = [
        FunctionalDomain(name="RasGAP_catalytic", role="ras_gap_catalytic", aa_start=12, aa_end=36),
        FunctionalDomain(name="Scaffold_C2_linker", role="scaffold", aa_start=36, aa_end=58),
        FunctionalDomain(name="Alpha1_QTRV_PDZ", role="pdz_ligand", aa_start=66, aa_end=70),
    ]

    return TranscriptModel(
        gene_symbol="SYNGAP1",
        transcript_id="ENST_SYNGAP1_ALPHA1_MINI",
        gene_family="synaptic_ras_gap",
        genomic_dna=dna,
        promoter_end=prom_end,
        exons=exons,
        default_included_exons=["E1", "E2", "E3", "E4"],
        cds_start_in_mrna=len(utr5),
        ortholog_conservation_mask=[True] * len(dna),
        domains=domains,
    )


def build_benchmark_variants() -> dict[str, tuple[TranscriptModel, VariantSpec]]:
    """Return canonical benchmark variants spanning SCN2A GoF, SCN2A LoF, and SYNGAP1 NMD."""
    scn2a = build_scn2a_locus()
    syngap1 = build_syngap1_locus()

    exon_map_scn = {e.exon_id: e for e in scn2a.exons}
    exon_map_syn = {e.exon_id: e for e in syngap1.exons}

    # 1. SCN2A fast-inactivation gate missense (IFM latch F->L: TTC -> CTC in Exon 7 codon 1) -> GoF
    e7_start = exon_map_scn["E7"].start
    gof_pos = e7_start + 3  # First base of codon 2 (TTC = Phe in IFM motif)
    scn2a_gof = VariantSpec(
        variant_id="SCN2A_IFM_p.F38L_GoF",
        gene_symbol="SCN2A",
        pos=gof_pos,
        ref=scn2a.genomic_dna[gof_pos],
        alt="C",
        clinical_label="Early-onset channelopathy gain-of-function benchmark",
    )

    # 2. SCN2A S4 voltage-sensor gating charge neutralization + splice-donorLoF benchmark:
    # Neutralize first Arg in E6 (CGC -> TGC, R->C) AND test a pure truncating/splice LoF
    e6_End = exon_map_scn["E6"].end
    # Disrupt canonical GT 5' splice donor immediately after Exon 6 (GT -> AT)
    scn2a_splice_lof = VariantSpec(
        variant_id="SCN2A_E6_donor_GT>AT_LoF",
        gene_symbol="SCN2A",
        pos=e6_End,
        ref=scn2a.genomic_dna[e6_End],
        alt="A",
        clinical_label="Heterozygous splice-donor loss-of-function benchmark",
    )

    # 3. SYNGAP1 Exon 2 nonsense variant (CAG -> TAG) triggering 55-nt EJC NMD -> haploinsufficiency
    e2_start = exon_map_syn["E2"].start
    syngap1_ptc = VariantSpec(
        variant_id="SYNGAP1_E2_p.Q13Ter_NMD",
        gene_symbol="SYNGAP1",
        pos=e2_start,
        ref=syngap1.genomic_dna[e2_start],
        alt="T",
        clinical_label="Truncating NMD haploinsufficiency benchmark",
    )

    return {
        scn2a_gof.variant_id: (scn2a, scn2a_gof),
        scn2a_splice_lof.variant_id: (scn2a, scn2a_splice_lof),
        syngap1_ptc.variant_id: (syngap1, syngap1_ptc),
    }
