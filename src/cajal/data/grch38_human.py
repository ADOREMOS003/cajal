"""Full-length human GRCh38 `SCN2A` (2,005 aa) and `SYNGAP1` (1,343 aa) transcripts & cohorts."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from cajal.schemas import ExonSpec, FunctionalDomain, TranscriptModel, VariantSpec
from cajal.sequence.extractor import CODON_TABLE


@dataclass(frozen=True)
class ClinVarVariantRecord:
    """Real human GRCh38 ClinVar variant with precomputed genomic foundation-model baselines."""

    variant: VariantSpec
    chrom: str
    pos_1based: int
    label: int  # 1 = Pathogenic / Likely Pathogenic, 0 = Benign / Likely Benign
    category: str
    baselines: dict[str, float | None]


@dataclass(frozen=True)
class ExperimentalVariantRecord:
    """Published patch-clamp (`SCN2A`) or functional-variomics (`SYNGAP1`) human benchmark variant."""

    variant: VariantSpec
    experimental_class: Literal["gain_of_function", "loss_of_function", "benign"]
    citation: str
    mechanism_note: str


@lru_cache(maxsize=1)
def _load_raw_fixture() -> dict:
    fixture_path = Path(__file__).resolve().parent / "grch38_loci_and_clinvar.json.gz"
    if not fixture_path.exists():
        raise FileNotFoundError(
            f"Missing GRCh38 fixture {fixture_path}. Run scripts/build_grch38_benchmark_fixture.py."
        )
    with gzip.open(fixture_path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


def _scn2a_domains() -> list[FunctionalDomain]:
    """UniProt Q99250 (Nav1.2) topological domains across homologous repeats DI-DIV."""
    return [
        FunctionalDomain(name="DI_S4_sensor", role="voltage_sensor", aa_start=210, aa_end=233),
        FunctionalDomain(name="DI_S4S5_inact", role="inactivation_gate", aa_start=240, aa_end=272),
        FunctionalDomain(name="DI_pore", role="pore_loop", aa_start=273, aa_end=412),
        FunctionalDomain(name="DII_S4_sensor", role="voltage_sensor", aa_start=842, aa_end=865),
        FunctionalDomain(name="DII_S4S5_inact", role="inactivation_gate", aa_start=866, aa_end=880),
        FunctionalDomain(name="DII_pore", role="pore_loop", aa_start=881, aa_end=985),
        FunctionalDomain(name="AnkyrinG_AIS", role="ais_anchoring", aa_start=1095, aa_end=1125),
        FunctionalDomain(name="DIII_S4_sensor", role="voltage_sensor", aa_start=1305, aa_end=1329),
        FunctionalDomain(name="DIII_S4S5_inact", role="inactivation_gate", aa_start=1330, aa_end=1360),
        FunctionalDomain(name="DIII_pore", role="pore_loop", aa_start=1361, aa_end=1475),
        FunctionalDomain(name="DIII_DIV_IFM_lid", role="inactivation_gate", aa_start=1476, aa_end=1512),
        FunctionalDomain(name="DIV_inact_coupling", role="inactivation_gate", aa_start=1555, aa_end=1645),
        FunctionalDomain(name="DIV_pore", role="pore_loop", aa_start=1685, aa_end=1764),
        FunctionalDomain(name="CTD_EFhand_IQ_latch", role="inactivation_gate", aa_start=1765, aa_end=1915),
    ]


def _syngap1_domains() -> list[FunctionalDomain]:
    """UniProt Q96PV0 (SynGAP1-alpha1) structural domains."""
    return [
        FunctionalDomain(name="PH_domain", role="scaffold", aa_start=148, aa_end=252),
        FunctionalDomain(name="C2_domain", role="scaffold", aa_start=260, aa_end=372),
        FunctionalDomain(name="RasGAP_catalytic", role="ras_gap_catalytic", aa_start=390, aa_end=730),
        FunctionalDomain(name="Alpha1_QTRV_PDZ", role="pdz_ligand", aa_start=1339, aa_end=1343),
    ]


@lru_cache(maxsize=1)
def load_grch38_transcripts() -> dict[str, TranscriptModel]:
    """Load full-length GRCh38 `SCN2A` (2,005 aa) and `SYNGAP1` (1,343 aa) TranscriptModels.

    Note: `SCN2A` uses `domains=[]` because 1D sequence intervals have been replaced by
    experimental 3D single-particle cryo-EM coordinates, B-factors, and local resolution
    from `PDB: 6J8E`, `7W9K`, and `6J8G` (`cajal.data.cryoem_3d`).
    """
    raw = _load_raw_fixture()["loci"]
    models: dict[str, TranscriptModel] = {}

    for sym, family, domains in [
        ("SCN2A", "voltage_gated_sodium_channel", []),
        ("SYNGAP1", "synaptic_ras_gap", _syngap1_domains()),
    ]:
        info = raw[sym]
        exons = [
            ExonSpec(exon_id=f"E{idx + 1}", start=int(s), end=int(e))
            for idx, (s, e) in enumerate(info["exons_local"])
        ]
        models[sym] = TranscriptModel(
            gene_symbol=sym,
            transcript_id=f"GRCh38_{sym}_{info['uniprot_id']}",
            gene_family=family,
            genomic_dna=info["genomic_dna"],
            promoter_end=exons[0].start,
            exons=exons,
            default_included_exons=[e.exon_id for e in exons],
            cds_start_in_mrna=int(info["cds_start_in_mrna"]),
            domains=domains,
        )
    return models


def load_grch38_clinvar_cohort() -> list[ClinVarVariantRecord]:
    """Return real human GRCh38 ClinVar coding & non-coding variants for `SCN2A` and `SYNGAP1`."""
    raw_rows = _load_raw_fixture()["clinvar"]
    records: list[ClinVarVariantRecord] = []
    for row in raw_rows:
        sym = row["gene_symbol"]
        pos_1b = int(row["pos_1based"])
        ref = row["ref"]
        alt = row["alt"]
        vid = f"ClinVar_{sym}_chr{row['chrom']}_{pos_1b}_{ref}>{alt}"
        var = VariantSpec(
            variant_id=vid,
            gene_symbol=sym,
            pos=int(row["local_pos"]),
            ref=ref,
            alt=alt,
            clinical_label="pathogenic" if row["label"] == 1 else "benign",
        )
        records.append(
            ClinVarVariantRecord(
                variant=var,
                chrom=str(row["chrom"]),
                pos_1based=pos_1b,
                label=int(row["label"]),
                category=str(row["category"]),
                baselines={
                    k: (float(row[k]) if row.get(k) is not None else None)
                    for k in ("CADD", "GPN-MSA", "NT-v2", "Evo2-7B", "ESM-1b")
                },
            )
        )
    return records


def make_grch38_protein_snv(
    transcript: TranscriptModel,
    aa_pos_1based: int,
    wt_aa: str,
    target_aa: str,
    variant_id: str,
) -> VariantSpec:
    """Locate exact GRCh38 genomic coordinate for a single-nucleotide codon edit `wt_aa -> target_aa`."""
    # Build mRNA -> genomic coordinate map across exons
    mrna_to_genomic: list[int] = []
    mrna_bases: list[str] = []
    for exon in transcript.exons:
        if exon.exon_id in transcript.default_included_exons:
            for g_pos in range(exon.start, exon.end):
                mrna_to_genomic.append(g_pos)
                mrna_bases.append(transcript.genomic_dna[g_pos])

    codon_mrna_start = transcript.cds_start_in_mrna + 3 * (aa_pos_1based - 1)
    wt_codon_dna = "".join(mrna_bases[codon_mrna_start : codon_mrna_start + 3])
    observed_aa = CODON_TABLE.get(wt_codon_dna.replace("T", "U"), "X")
    if observed_aa != wt_aa:
        raise ValueError(
            f"{transcript.gene_symbol} residue {aa_pos_1based} is {observed_aa} ({wt_codon_dna}), "
            f"expected {wt_aa}."
        )

    # Search single-nucleotide substitutions first, then dinucleotide if needed
    for offset in range(3):
        for base in ("A", "C", "G", "T"):
            if base == wt_codon_dna[offset]:
                continue
            cand = wt_codon_dna[:offset] + base + wt_codon_dna[offset + 1 :]
            if CODON_TABLE.get(cand.replace("T", "U")) == target_aa:
                g_coord = mrna_to_genomic[codon_mrna_start + offset]
                return VariantSpec(
                    variant_id=variant_id,
                    gene_symbol=transcript.gene_symbol,
                    pos=g_coord,
                    ref=transcript.genomic_dna[g_coord],
                    alt=base,
                )

    raise ValueError(
        f"No single-nucleotide edit converts {wt_codon_dna} ({wt_aa}) -> {target_aa} at pos {aa_pos_1based}."
    )


def make_grch38_splice_donor_snv(
    transcript: TranscriptModel,
    exon_1based_idx: int,
    variant_id: str,
) -> VariantSpec:
    """Create a canonical +1 G>A 5' splice-donor variant immediately downstream of `exon_1based_idx`."""
    exon = transcript.exons[exon_1based_idx - 1]
    donor_pos = exon.end
    ref_base = transcript.genomic_dna[donor_pos]
    alt_base = "A" if ref_base != "A" else "C"
    return VariantSpec(
        variant_id=variant_id,
        gene_symbol=transcript.gene_symbol,
        pos=donor_pos,
        ref=ref_base,
        alt=alt_base,
    )


def build_published_patch_clamp_cohort() -> list[ExperimentalVariantRecord]:
    """Curated literature benchmark of patch-clamped `SCN2A` & functionally assayed `SYNGAP1` variants."""
    models = load_grch38_transcripts()
    scn2a = models["SCN2A"]
    syngap1 = models["SYNGAP1"]

    cohort: list[ExperimentalVariantRecord] = [
        # --- SCN2A Benign Population Controls (gnomAD MAF > 1e-4, Thompson et al. JGP 2023) ---
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 19, "R", "K", "SCN2A_p.R19K"),
            experimental_class="benign",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="gnomAD population control; normal Nav1.2 automated patch-clamp profile",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 908, "K", "R", "SCN2A_p.K908R"),
            experimental_class="benign",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="gnomAD population control; normal Nav1.2 current & gating",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1153, "E", "K", "SCN2A_p.E1153K"),
            experimental_class="benign",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="gnomAD intracellular loop control; normal patch-clamp gating",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1522, "G", "A", "SCN2A_p.G1522A"),
            experimental_class="benign",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="gnomAD population control; normal Nav1.2 gating alone",
        ),
        # --- SCN2A Gain-of-Function Early-Onset Epilepsy Cohort ---
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 263, "A", "V", "SCN2A_p.A263V"),
            experimental_class="gain_of_function",
            citation="Wolff et al. 2017 / Schwarz et al. 2016",
            mechanism_note="DI-S5 neonatal epilepsy GoF; increased persistent Na+ current",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 879, "G", "R", "SCN2A_p.G879R"),
            experimental_class="gain_of_function",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="Elevated persistent Na+ current and ramp current",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1342, "L", "P", "SCN2A_p.L1342P"),
            experimental_class="gain_of_function",
            citation="Que et al. J Neurosci 2021",
            mechanism_note="Human iPSC cortical neuron hyperexcitability",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1563, "L", "V", "SCN2A_p.L1563V"),
            experimental_class="gain_of_function",
            citation="Berecki et al. PNAS 2018 (PMC6004444)",
            mechanism_note="Dynamic AP clamp: markedly elevated firing gain",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1626, "R", "Q", "SCN2A_p.R1626Q"),
            experimental_class="gain_of_function",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="DIV slowed fast inactivation & increased ramp current",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1879, "M", "T", "SCN2A_p.M1879T"),
            experimental_class="gain_of_function",
            citation="Thompson et al. 2023 & human iPSC 2026",
            mechanism_note="CTD slowed fast inactivation, depolarized V1/2 inact, higher AP firing",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1880, "E", "K", "SCN2A_p.E1880K"),
            experimental_class="gain_of_function",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="CTD slowed inactivation & elevated ramp current",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 1882, "R", "Q", "SCN2A_p.R1882Q"),
            experimental_class="gain_of_function",
            citation="Berecki et al. 2018 / Thompson et al. 2023",
            mechanism_note="Most recurrent neonatal DEE GoF; left-shifted rheobase & persistent current",
        ),
        # --- SCN2A Loss-of-Function Late-Onset Epilepsy / ASD Cohort ---
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 156, "K", "N", "SCN2A_p.K156N"),
            experimental_class="loss_of_function",
            citation="Frontiers Mol Neurosci 2023 (PMC10158977)",
            mechanism_note="Reduced current density, slowed activation, worsened by Na+ blockers",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 853, "R", "Q", "SCN2A_p.R853Q"),
            experimental_class="loss_of_function",
            citation="Berecki et al. 2018 / Thompson et al. 2023",
            mechanism_note="Recurrent DII-S4 gating-charge LoF; reduced AP firing across input currents",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 882, "G", "E", "SCN2A_p.G882E"),
            experimental_class="loss_of_function",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="Manual + automated patch clamp: severe current reduction & hyperpolarized inact",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 937, "R", "C", "SCN2A_p.R937C"),
            experimental_class="loss_of_function",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="DII pore loop LoF; whole-cell Na+ current indistinguishable from untransfected",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn2a, 978, "F", "L", "SCN2A_p.F978L"),
            experimental_class="loss_of_function",
            citation="Thompson et al. 2023 (PMC9980081)",
            mechanism_note="DII-S6 pore-lining LoF; severe current loss in manual & automated patch clamp",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_splice_donor_snv(scn2a, 12, "SCN2A_E12_donor_+1G>A"),
            experimental_class="loss_of_function",
            citation="ClinVar canonical splice-donor LoF",
            mechanism_note="Canonical 5' GT>AT splice donor ablation -> exon skipping / NMD haploinsufficiency",
        ),
        # --- SYNGAP1 Functional Variomics & ClinVar Cohort (Meili et al. 2020) ---
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(syngap1, 535, "S", "T", "SYNGAP1_p.S535T"),
            experimental_class="benign",
            citation="Meili et al. 2020 (functional reclassification Likely Benign)",
            mechanism_note="WT-like pERK, pGSK3beta, stability, and PSD/speckle localization",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(syngap1, 233, "C", "Y", "SYNGAP1_p.C233Y"),
            experimental_class="loss_of_function",
            citation="Meili et al. 2020",
            mechanism_note="PH-C2 boundary severe subcellular localization LoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(syngap1, 327, "L", "P", "SYNGAP1_p.L327P"),
            experimental_class="loss_of_function",
            citation="Meili et al. 2020",
            mechanism_note="C2 domain severe localization & signaling LoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(syngap1, 362, "W", "R", "SYNGAP1_p.W362R"),
            experimental_class="loss_of_function",
            citation="Meili et al. 2020",
            mechanism_note="C2 domain localization LoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(syngap1, 562, "P", "L", "SYNGAP1_p.P562L"),
            experimental_class="loss_of_function",
            citation="Meili et al. 2020",
            mechanism_note="Ras-GAP catalytic domain protein instability + pERK inhibition LoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(syngap1, 573, "R", "L", "SYNGAP1_p.R573L"),
            experimental_class="loss_of_function",
            citation="Meili et al. 2020",
            mechanism_note="Ras-GAP catalytic domain protein instability + pERK LoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(syngap1, 579, "R", "*", "SYNGAP1_p.R579Ter"),
            experimental_class="loss_of_function",
            citation="Meili et al. 2020 / ClinVar Pathogenic",
            mechanism_note="Recurrent nonsense variant triggering 55-nt EJC NMD + haploinsufficiency",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_splice_donor_snv(syngap1, 8, "SYNGAP1_E8_donor_+1G>A"),
            experimental_class="loss_of_function",
            citation="ClinVar canonical splice-donor LoF",
            mechanism_note="Canonical 5' GT>AT splice donor ablation -> NMD & premature spine maturation",
        ),
    ]
    return cohort
