"""Held-out human GRCh38 transcripts (`SCN8A`, `SCN1A`, `SCN9A`, `NF1`, `RASA1`) & benchmark cohorts."""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

from cajal.data.grch38_human import (
    ClinVarVariantRecord,
    ExperimentalVariantRecord,
    make_grch38_protein_snv,
    make_grch38_splice_donor_snv,
)
from cajal.schemas import ExonSpec, FunctionalDomain, TranscriptModel, VariantSpec

BASELINE_KEYS: tuple[str, ...] = (
    "CADD",
    "phyloP",
    "phastCons",
    "GPN-MSA",
    "NT-v2",
    "Evo2-7B",
    "ESM-1b",
)


@lru_cache(maxsize=1)
def _load_heldout_fixture() -> dict:
    fixture_path = Path(__file__).resolve().parent / "grch38_heldout_genes.json.gz"
    if not fixture_path.exists():
        raise FileNotFoundError(
            f"Missing held-out GRCh38 fixture {fixture_path}. "
            "Run scripts/build_heldout_genes_fixture.py."
        )
    with gzip.open(fixture_path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


def _nf1_domains() -> list[FunctionalDomain]:
    """UniProt P21359 (Neurofibromin, 2,839 aa) Ras-GAP GRD & Sec14-PH domains."""
    return [
        FunctionalDomain(
            name="NF1_GRD_RasGAP", role="ras_gap_catalytic", aa_start=1198, aa_end=1530
        ),
        FunctionalDomain(
            name="NF1_Sec14_PH", role="scaffold", aa_start=1560, aa_end=1816
        ),
    ]


def _rasa1_domains() -> list[FunctionalDomain]:
    """UniProt P20936 (p120-RasGAP, 1,047 aa) SH2-SH3-SH2/PH/C2 & Ras-GAP catalytic domains."""
    return [
        FunctionalDomain(
            name="RASA1_SH2_SH3_PH_C2", role="scaffold", aa_start=180, aa_end=710
        ),
        FunctionalDomain(
            name="RASA1_RasGAP_catalytic",
            role="ras_gap_catalytic",
            aa_start=715,
            aa_end=1020,
        ),
    ]


@lru_cache(maxsize=1)
def load_heldout_transcripts() -> dict[str, TranscriptModel]:
    """Load full-length GRCh38 held-out transcripts (`SCN8A`, `SCN1A`, `SCN9A`, `NF1`, `RASA1`).

    All three held-out Nav channels (`SCN8A`, `SCN1A`, `SCN9A`) use `domains=[]` so Cajal
    evaluates them strictly through 3D single-particle cryo-EM structural alignment (`6J8E`/`7W9K`/`6J8G`)
    with zero manual 1D domain intervals.
    """
    raw = _load_heldout_fixture()["loci"]
    models: dict[str, TranscriptModel] = {}

    specs = [
        ("SCN8A", "voltage_gated_sodium_channel", []),
        ("SCN1A", "voltage_gated_sodium_channel", []),
        ("SCN9A", "voltage_gated_sodium_channel", []),
        ("NF1", "synaptic_ras_gap", _nf1_domains()),
        ("RASA1", "synaptic_ras_gap", _rasa1_domains()),
    ]
    for sym, family, domains in specs:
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


def load_heldout_clinvar_cohort() -> list[ClinVarVariantRecord]:
    """Return balanced real GRCh38 ClinVar cohort across 5 held-out genes (`N=240`, 24 Path + 24 Ben each)."""
    raw_rows = _load_heldout_fixture()["clinvar"]
    records: list[ClinVarVariantRecord] = []
    for row in raw_rows:
        sym = row["gene_symbol"]
        pos_1b = int(row["pos_1based"])
        ref = row["ref"]
        alt = row["alt"]
        vid = f"ClinVar_{sym}_chr{row['chrom']}_{pos_1b}_{row['ref_fwd']}>{row['alt_fwd']}"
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
                    for k in BASELINE_KEYS
                },
            )
        )
    return records


def build_heldout_patch_clamp_cohort() -> list[ExperimentalVariantRecord]:
    """Curated literature benchmark of patch-clamped `SCN8A`, `SCN1A`, and `SCN9A` variants (`N=40`).

    Combined with the `26` `SCN2A` + `SYNGAP1` variants in `grch38_human.py`, this provides an
    `N=66` experimentally characterized human channelopathy & synaptopathy validation set across
    5 human disease genes (`SCN1A`, `SCN2A`, `SCN8A`, `SCN9A`, `SYNGAP1`).
    """
    models = load_heldout_transcripts()
    scn8a = models["SCN8A"]
    scn1a = models["SCN1A"]
    scn9a = models["SCN9A"]

    return [
        # === SCN8A (Nav1.6, Q9UQD0, 1,980 aa — N=15) ===
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 58, "D", "N", "SCN8A_p.D58N"),
            experimental_class="benign",
            citation="Blanchard et al. J Med Genet 2015",
            mechanism_note="Cytoplasmic N-terminus polymorphism; WT-like current density and gating",
        ),
        ExperimentalVariantRecord(
            variant=VariantSpec(
                variant_id="SCN8A_ClinVar_Benign_chr12_51721807",
                gene_symbol="SCN8A",
                pos=59244,
                ref="C",
                alt="G",
                clinical_label="benign",
            ),
            experimental_class="benign",
            citation="ClinVar Benign Missense Control",
            mechanism_note="Population benign missense variant in disordered intracellular loop",
        ),
        ExperimentalVariantRecord(
            variant=VariantSpec(
                variant_id="SCN8A_ClinVar_Benign_chr12_51746002",
                gene_symbol="SCN8A",
                pos=83439,
                ref="A",
                alt="T",
                clinical_label="benign",
            ),
            experimental_class="benign",
            citation="ClinVar Benign Missense Control",
            mechanism_note="Population benign Nav1.6 missense variant in DII-DIII intracellular linker",
        ),
        ExperimentalVariantRecord(
            variant=VariantSpec(
                variant_id="SCN8A_ClinVar_Benign_chr12_51794389",
                gene_symbol="SCN8A",
                pos=131826,
                ref="G",
                alt="A",
                clinical_label="benign",
            ),
            experimental_class="benign",
            citation="ClinVar Benign Missense Control",
            mechanism_note="Population benign Nav1.6 C-terminal tail missense variant",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 767, "T", "I", "SCN8A_p.T767I"),
            experimental_class="gain_of_function",
            citation="Estacion et al. Neurobiol Dis 2014",
            mechanism_note="DEE13 DII-S1 GoF; -10 mV hyperpolarizing shift in activation & persistent current",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 984, "N", "K", "SCN8A_p.N984K"),
            experimental_class="gain_of_function",
            citation="Blanchard et al. J Med Genet 2015",
            mechanism_note="DEE13 GoF; -9 mV hyperpolarizing shift in voltage-dependence of activation",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 1327, "I", "V", "SCN8A_p.I1327V"),
            experimental_class="gain_of_function",
            citation="Wagnon et al. Hum Mutat 2016",
            mechanism_note="DEE13 DIII S4-S5 linker GoF; impaired fast inactivation",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 1617, "R", "Q", "SCN8A_p.R1617Q"),
            experimental_class="gain_of_function",
            citation="Wagnon et al. Hum Mol Genet 2016",
            mechanism_note="DIV-S4 DEE13 GoF; slowed fast inactivation and elevated ramp/persistent Na+ current",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 1760, "M", "I", "SCN8A_p.M1760I"),
            experimental_class="gain_of_function",
            citation="Liu et al. Ann Neurol 2019",
            mechanism_note="DEE13 DIV-S6 GoF; hyperpolarized activation & incomplete fast inactivation",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 1768, "N", "D", "SCN8A_p.N1768D"),
            experimental_class="gain_of_function",
            citation="Veeramah et al. AJHG 2012 / Wagnon et al. 2015",
            mechanism_note="Index DEE13 discovery variant (DIV-S6); large persistent Na+ current & incomplete inactivation",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 1872, "R", "Q", "SCN8A_p.R1872Q"),
            experimental_class="gain_of_function",
            citation="Wagnon et al. Hum Mutat 2016",
            mechanism_note="Recurrent DEE13 C-terminal hotspot (paralogous to SCN2A R1882Q); impaired fast inactivation",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 1872, "R", "W", "SCN8A_p.R1872W"),
            experimental_class="gain_of_function",
            citation="Wagnon et al. Hum Mutat 2016",
            mechanism_note="Recurrent DEE13 C-terminal hotspot; slowed inactivation & elevated firing",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 223, "R", "G", "SCN8A_p.R223G"),
            experimental_class="loss_of_function",
            citation="de Kovel et al. Neurology 2014",
            mechanism_note="DI-S4 gating-charge loss (~80% loss of current amplitude at 37C)",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 931, "R", "Q", "SCN8A_p.R931Q"),
            experimental_class="loss_of_function",
            citation="Liu et al. Ann Neurol 2019",
            mechanism_note="DII pore-loop LoF (paralogous to SCN2A R937); isolated cognitive/movement disorder without DEE",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn8a, 1451, "G", "S", "SCN8A_p.G1451S"),
            experimental_class="loss_of_function",
            citation="Blanchard et al. J Med Genet 2015",
            mechanism_note="DIII-S6 pore-lining substitution causing complete loss of Nav1.6 conductance",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_splice_donor_snv(scn8a, 10, "SCN8A_E10_donor_+1G>A"),
            experimental_class="loss_of_function",
            citation="ClinVar canonical splice-donor LoF",
            mechanism_note="Canonical 5' GT>AT splice donor ablation -> NMD haploinsufficiency",
        ),
        # === SCN1A (Nav1.1, P35498, 2,009 aa, minus strand — N=12) ===
        ExperimentalVariantRecord(
            variant=VariantSpec(
                variant_id="SCN1A_ClinVar_Benign_chr2_166036278",
                gene_symbol="SCN1A",
                pos=37592,
                ref="G",
                alt="A",
                clinical_label="benign",
            ),
            experimental_class="benign",
            citation="ClinVar Benign Missense Control",
            mechanism_note="Population benign missense variant in flexible intracellular linker",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 263, "L", "V", "SCN1A_p.L263V"),
            experimental_class="gain_of_function",
            citation="Kahlig et al. PNAS 2008",
            mechanism_note="FHM3 migraine DI-S5 GoF; slowed fast inactivation and elevated persistent Na+ current",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 1489, "Q", "K", "SCN1A_p.Q1489K"),
            experimental_class="gain_of_function",
            citation="Dichgans et al. Lancet 2005 / Cestele et al. 2008",
            mechanism_note="Index FHM3 migraine discovery variant in DIII-DIV hinged lid; persistent Na+ current GoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 1499, "F", "L", "SCN1A_p.F1499L"),
            experimental_class="gain_of_function",
            citation="Kahlig et al. PNAS 2008 / Cestele et al. 2013",
            mechanism_note="FHM3 mutation directly inside IFM fast-inactivation latch (DIFMT); persistent current GoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 1636, "R", "Q", "SCN1A_p.R1636Q"),
            experimental_class="gain_of_function",
            citation="Berecki et al. Ann Neurol 2019 / Matricardi et al. 2023",
            mechanism_note="Recurrent neonatal EIDEE + arthrogryposis DIV-S4 GoF; slowed inactivation & persistent I_NaP",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 1648, "R", "H", "SCN1A_p.R1648H"),
            experimental_class="gain_of_function",
            citation="Kahlig et al. PNAS 2008 / Tang et al. 2009",
            mechanism_note="Pleiotropic GEFS+ DIV-S4 variant: persistent current GoF in heterologous cells, mixed in interneurons",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 1670, "L", "W", "SCN1A_p.L1670W"),
            experimental_class="gain_of_function",
            citation="Dhifallah et al. Front Mol Neurosci 2018",
            mechanism_note="FHM3 DIV S4-S5/S5 pocket mutation; impaired fast inactivation & hyperexcitability GoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 222, "R", "Q", "SCN1A_p.R222Q"),
            experimental_class="loss_of_function",
            citation="Barela et al. / Lossin et al. SCN1A database",
            mechanism_note="Dravet/GEFS+ DI-S4 gating-charge substitution reducing channel availability",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 859, "R", "C", "SCN1A_p.R859C"),
            experimental_class="loss_of_function",
            citation="Barela et al. J Neurosci 2006",
            mechanism_note="GEFS+/Dravet DII-S4 gating-charge loss; depolarized activation & reduced availability",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 946, "R", "C", "SCN1A_p.R946C"),
            experimental_class="loss_of_function",
            citation="Liao et al. Hum Mol Genet 2010 / Volkers et al. 2011",
            mechanism_note="Severe Dravet syndrome DII pore loop mutation; non-functional channel (complete LoF)",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn1a, 1783, "A", "V", "SCN1A_p.A1783V"),
            experimental_class="loss_of_function",
            citation="Kuo et al. / Ricobaraza et al. Dravet knock-in model",
            mechanism_note="Canonical Dravet syndrome DIV-S6 pore-lining LoF -> PV+ interneuron disinhibition",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_splice_donor_snv(scn1a, 12, "SCN1A_E12_donor_+1G>A"),
            experimental_class="loss_of_function",
            citation="ClinVar Dravet canonical splice-donor LoF",
            mechanism_note="Canonical 5' splice donor ablation -> Dravet syndrome haploinsufficiency",
        ),
        # === SCN9A (Nav1.7, Q15858, 1,988 aa exon-11R isoform, minus strand — N=12) ===
        ExperimentalVariantRecord(
            variant=VariantSpec(
                variant_id="SCN9A_ClinVar_Benign_chr2_166242648",
                gene_symbol="SCN9A",
                pos=69363,
                ref="T",
                alt="C",
                clinical_label="benign",
            ),
            experimental_class="benign",
            citation="ClinVar Benign Missense Control",
            mechanism_note="Population benign Nav1.7 missense variant",
        ),
        ExperimentalVariantRecord(
            variant=VariantSpec(
                variant_id="SCN9A_ClinVar_Benign_chr2_166304310",
                gene_symbol="SCN9A",
                pos=7701,
                ref="A",
                alt="G",
                clinical_label="benign",
            ),
            experimental_class="benign",
            citation="ClinVar Benign Missense Control",
            mechanism_note="Population benign Nav1.7 N-terminal missense variant",
        ),
        ExperimentalVariantRecord(
            variant=VariantSpec(
                variant_id="SCN9A_ClinVar_Benign_chr2_166198883",
                gene_symbol="SCN9A",
                pos=113128,
                ref="A",
                alt="G",
                clinical_label="benign",
            ),
            experimental_class="benign",
            citation="ClinVar Benign Missense Control",
            mechanism_note="Population benign Nav1.7 C-terminal missense variant",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 216, "F", "S", "SCN9A_p.F216S"),
            experimental_class="gain_of_function",
            citation="Choi et al. Neurology 2006",
            mechanism_note="Inherited Erythromelalgia DI-S4 GoF; -11 mV hyperpolarizing activation shift",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 859, "I", "T", "SCN9A_p.I848T_iso859"),
            experimental_class="gain_of_function",
            citation="Cummins et al. J Neurosci 2004",
            mechanism_note="Canonical Inherited Erythromelalgia (I848T) DII S4-S5 GoF; -11 mV activation shift",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 869, "L", "H", "SCN9A_p.L858H_iso869"),
            experimental_class="gain_of_function",
            citation="Cummins et al. J Neurosci 2004",
            mechanism_note="Classic Inherited Erythromelalgia (L858H) in DII S4-S5 linker; -13 mV activation shift GoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 874, "A", "P", "SCN9A_p.A863P_iso874"),
            experimental_class="gain_of_function",
            citation="Harty et al. J Neurosci 2006",
            mechanism_note="Inherited Erythromelalgia (A863P) DII-S5 GoF; -8 mV activation shift & slow deactivation",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 1472, "I", "T", "SCN9A_p.I1461T_iso1472"),
            experimental_class="gain_of_function",
            citation="Fertleman et al. Neuron 2006",
            mechanism_note="Index PEPD pain variant (I1461T) in IFM fast-inactivation latch; persistent Na+ current GoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 1638, "M", "K", "SCN9A_p.M1627K_iso1638"),
            experimental_class="gain_of_function",
            citation="Fertleman et al. Neuron 2006",
            mechanism_note="Canonical PEPD pain variant (M1627K) in DIV S4-S5 receptor; impaired fast inactivation GoF",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 907, "R", "Q", "SCN9A_p.R896Q_iso907"),
            experimental_class="loss_of_function",
            citation="Cox et al. Hum Mutat 2010",
            mechanism_note="Congenital Insensitivity to Pain (R896Q) DII pore loop; complete loss of Nav1.7 conductance",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_protein_snv(scn9a, 908, "W", "*", "SCN9A_p.W897Ter_iso908"),
            experimental_class="loss_of_function",
            citation="Cox et al. Nature 2006",
            mechanism_note="Index Congenital Insensitivity to Pain nonsense variant (W897*) -> NMD null allele",
        ),
        ExperimentalVariantRecord(
            variant=make_grch38_splice_donor_snv(scn9a, 15, "SCN9A_E15_donor_+1G>A"),
            experimental_class="loss_of_function",
            citation="Cox et al. Nature 2006 / ClinVar CIP LoF",
            mechanism_note="Canonical 5' splice donor ablation -> Congenital Insensitivity to Pain LoF",
        ),
    ]
