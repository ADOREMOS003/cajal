"""Unified WT/Mutant sequence slicing for DNA, UTRs, splice junctions, mRNA, and protein."""

from __future__ import annotations

import hashlib

from cajal.schemas import (
    AlleleSequenceSlices,
    ExonSpec,
    PrematureStopInfo,
    SequenceSliceBundle,
    SpliceJunctionContext,
    TranscriptModel,
    VariantSpec,
)

CODON_TABLE: dict[str, str] = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

NMD_EJC_DISTANCE_THRESHOLD_NT = 55


def _dna_to_rna(dna: str) -> str:
    return dna.upper().replace("T", "U")


def _translate_rna(rna: str, start_idx: int) -> tuple[str, int | None]:
    """Translate mature mRNA from start_idx until first in-frame stop codon.

    Returns (amino_acid_string_without_stop, mrna_index_of_stop_codon_start).
    """
    aa_chars: list[str] = []
    stop_pos: int | None = None
    for idx in range(start_idx, len(rna) - 2, 3):
        codon = rna[idx : idx + 3]
        aa = CODON_TABLE.get(codon, "X")
        if aa == "*":
            stop_pos = idx
            break
        aa_chars.append(aa)
    return "".join(aa_chars), stop_pos


def _shift_interval(start: int, end: int, var_pos: int, ref_len: int, alt_len: int) -> tuple[int, int]:
    """Project a genomic interval [start, end) onto the mutant coordinate system."""
    delta = alt_len - ref_len
    var_end = var_pos + ref_len

    def _map_coord(coord: int, is_end: bool) -> int:
        if coord <= var_pos:
            return coord
        if coord >= var_end:
            return coord + delta
        # Coordinate falls inside a deleted/replaced reference span
        return var_pos + (alt_len if is_end else 0)

    new_start = _map_coord(start, is_end=False)
    new_end = max(new_start, _map_coord(end, is_end=True))
    return new_start, new_end


class SequenceExtractor:
    """Extracts synchronized WT and Mutant sequence slices for all 7 Cajal predictor heads."""

    def extract(self, transcript: TranscriptModel, variant: VariantSpec) -> SequenceSliceBundle:
        ref_dna = transcript.genomic_dna.upper()
        ref_allele = variant.ref.upper()
        alt_allele = variant.alt.upper()

        if variant.gene_symbol != transcript.gene_symbol:
            raise ValueError(
                f"Variant gene ({variant.gene_symbol}) does not match transcript ({transcript.gene_symbol})."
            )

        observed_ref = ref_dna[variant.pos : variant.pos + len(ref_allele)]
        if observed_ref != ref_allele:
            raise ValueError(
                f"Reference mismatch at {variant.gene_symbol}:{variant.pos}: "
                f"expected {ref_allele!r}, found {observed_ref!r}."
            )

        mut_dna = ref_dna[: variant.pos] + alt_allele + ref_dna[variant.pos + len(ref_allele) :]

        wt_slices = self._build_allele_slices(
            dna=ref_dna,
            exons=transcript.exons,
            included_exon_ids=transcript.default_included_exons,
            promoter_end=transcript.promoter_end,
            cds_start_in_mrna=transcript.cds_start_in_mrna,
            wt_reference_stop_pos=None,
            wt_protein_len=None,
            is_frameshift=False,
        )

        # Project exons, promoter, and CDS start coordinate into mutant coordinate space
        mut_exons: list[ExonSpec] = []
        for exon in transcript.exons:
            new_start, new_end = _shift_interval(
                exon.start, exon.end, variant.pos, len(ref_allele), len(alt_allele)
            )
            if new_end > new_start:
                mut_exons.append(
                    ExonSpec(
                        exon_id=exon.exon_id,
                        start=new_start,
                        end=new_end,
                        is_alternative=exon.is_alternative,
                        mutually_exclusive_group=exon.mutually_exclusive_group,
                        developmental_bias=exon.developmental_bias,
                    )
                )

        _, mut_promoter_end = _shift_interval(
            0, transcript.promoter_end, variant.pos, len(ref_allele), len(alt_allele)
        )
        mut_cds_start = self._project_cds_start(transcript, variant)
        indel_len_diff = len(alt_allele) - len(ref_allele)
        variant_in_cds = self._is_variant_in_cds(transcript, variant, wt_slices)
        is_frameshift = variant_in_cds and (indel_len_diff % 3 != 0)

        mut_slices = self._build_allele_slices(
            dna=mut_dna,
            exons=mut_exons,
            included_exon_ids=transcript.default_included_exons,
            promoter_end=mut_promoter_end,
            cds_start_in_mrna=mut_cds_start,
            wt_reference_stop_pos=wt_slices.ptc_info.stop_mrna_pos,
            wt_protein_len=len(wt_slices.protein_aa),
            is_frameshift=is_frameshift,
        )

        aa_summary = self._summarize_aa_change(wt_slices, mut_slices)
        conserved = True
        if transcript.ortholog_conservation_mask is not None and variant.pos < len(
            transcript.ortholog_conservation_mask
        ):
            conserved = transcript.ortholog_conservation_mask[variant.pos]

        digest = hashlib.sha256(
            f"{transcript.transcript_id}:{variant.pos}:{ref_allele}>{alt_allele}:{mut_dna}".encode()
        ).hexdigest()

        return SequenceSliceBundle(
            variant=variant,
            transcript=transcript,
            wt=wt_slices,
            mut=mut_slices,
            aa_change_summary=aa_summary,
            conserved_locus_position=conserved,
            slice_sha256=digest,
        )

    def _project_cds_start(self, transcript: TranscriptModel, variant: VariantSpec) -> int:
        """Adjust mRNA 0-indexed AUG start if an indel occurred in the 5'UTR."""
        included = [e for e in transcript.exons if e.exon_id in transcript.default_included_exons]
        mrna_cursor = 0
        delta = len(variant.alt) - len(variant.ref)
        shift = 0
        for exon in included:
            exon_len = exon.end - exon.start
            if variant.pos >= exon.start and variant.pos < exon.end:
                mrna_var_pos = mrna_cursor + (variant.pos - exon.start)
                if mrna_var_pos < transcript.cds_start_in_mrna:
                    shift = delta
                break
            mrna_cursor += exon_len
        return max(0, transcript.cds_start_in_mrna + shift)

    def _is_variant_in_cds(
        self,
        transcript: TranscriptModel,
        variant: VariantSpec,
        wt_slices: AlleleSequenceSlices,
    ) -> bool:
        included = [e for e in transcript.exons if e.exon_id in transcript.default_included_exons]
        mrna_cursor = 0
        cds_end = (
            wt_slices.ptc_info.stop_mrna_pos
            if wt_slices.ptc_info.stop_mrna_pos is not None
            else len(wt_slices.mature_mrna)
        )
        for exon in included:
            if exon.start <= variant.pos < exon.end:
                mrna_pos = mrna_cursor + (variant.pos - exon.start)
                return transcript.cds_start_in_mrna <= mrna_pos < cds_end
            mrna_cursor += exon.end - exon.start
        return False

    def _build_allele_slices(
        self,
        dna: str,
        exons: list[ExonSpec],
        included_exon_ids: list[str],
        promoter_end: int,
        cds_start_in_mrna: int,
        wt_reference_stop_pos: int | None,
        wt_protein_len: int | None,
        is_frameshift: bool,
    ) -> AlleleSequenceSlices:
        promoter_dna = dna[:promoter_end]

        # Extract splice junction contexts across ALL exons (including alternative exons for GFlowNet)
        junctions: list[SpliceJunctionContext] = []
        for idx, exon in enumerate(exons):
            acc_di = dna[max(0, exon.start - 2) : exon.start] if idx > 0 else "NA"
            don_di = dna[exon.end : min(len(dna), exon.end + 2)] if idx < len(exons) - 1 else "NA"
            acc_win = dna[max(0, exon.start - 12) : min(len(dna), exon.start + 6)]
            don_win = dna[max(0, exon.end - 6) : min(len(dna), exon.end + 12)]
            junctions.append(
                SpliceJunctionContext(
                    exon_id=exon.exon_id,
                    acceptor_dinucleotide=acc_di,
                    donor_dinucleotide=don_di,
                    acceptor_window=acc_win,
                    donor_window=don_win,
                    exonic_body=dna[exon.start : exon.end],
                )
            )

        included_exons = [e for e in exons if e.exon_id in included_exon_ids]
        mrna_parts: list[str] = []
        ejc_positions: list[int] = []
        cursor = 0
        for idx, exon in enumerate(included_exons):
            part = _dna_to_rna(dna[exon.start : exon.end])
            mrna_parts.append(part)
            cursor += len(part)
            if idx < len(included_exons) - 1:
                ejc_positions.append(cursor)

        mature_mrna = "".join(mrna_parts)
        cds_start = min(cds_start_in_mrna, len(mature_mrna))
        utr5 = mature_mrna[:cds_start]
        kozak_window = mature_mrna[max(0, cds_start - 6) : min(len(mature_mrna), cds_start + 5)]

        protein_aa, stop_pos = _translate_rna(mature_mrna, cds_start)
        if stop_pos is not None:
            cds_rna = mature_mrna[cds_start : stop_pos + 3]
            utr3 = mature_mrna[stop_pos + 3 :]
        else:
            cds_rna = mature_mrna[cds_start:]
            utr3 = ""

        last_ejc = ejc_positions[-1] if ejc_positions else None
        nt_upstream_of_last_ejc = (
            max(0, last_ejc - (stop_pos + 3))
            if (stop_pos is not None and last_ejc is not None)
            else 0
        )

        has_ptc = False
        truncated_fraction = 0.0
        if wt_protein_len is not None and wt_protein_len > 0:
            if stop_pos is not None and (
                is_frameshift or len(protein_aa) < wt_protein_len
            ):
                has_ptc = True
                truncated_fraction = max(0.0, 1.0 - (len(protein_aa) / wt_protein_len))

        triggers_nmd = bool(
            has_ptc
            and last_ejc is not None
            and nt_upstream_of_last_ejc >= NMD_EJC_DISTANCE_THRESHOLD_NT
        )

        ptc_info = PrematureStopInfo(
            has_premature_stop=has_ptc,
            is_frameshift=is_frameshift,
            stop_mrna_pos=stop_pos,
            last_exon_junction_mrna_pos=last_ejc,
            nt_upstream_of_last_ejc=nt_upstream_of_last_ejc,
            triggers_nmd_55nt_rule=triggers_nmd,
            truncated_fraction=truncated_fraction,
        )

        return AlleleSequenceSlices(
            genomic_dna=dna,
            promoter_dna=promoter_dna,
            mature_mrna=mature_mrna,
            utr5=utr5,
            kozak_window=kozak_window,
            cds_rna=cds_rna,
            utr3=utr3,
            protein_aa=protein_aa,
            exon_junction_mrna_positions=ejc_positions,
            splice_junctions=junctions,
            ptc_info=ptc_info,
        )

    def _summarize_aa_change(
        self, wt: AlleleSequenceSlices, mut: AlleleSequenceSlices
    ) -> str:
        wt_aa = wt.protein_aa
        mut_aa = mut.protein_aa
        if wt_aa == mut_aa:
            if wt.mature_mrna != mut.mature_mrna:
                return "p.(=)_synonymous_or_utr"
            return "noncoding_regulatory_or_intronic"

        first_diff = 0
        min_len = min(len(wt_aa), len(mut_aa))
        while first_diff < min_len and wt_aa[first_diff] == mut_aa[first_diff]:
            first_diff += 1

        pos_1based = first_diff + 1
        if mut.ptc_info.is_frameshift:
            tail = max(1, len(mut_aa) - first_diff + 1)
            ref_res = wt_aa[first_diff] if first_diff < len(wt_aa) else "X"
            mut_res = mut_aa[first_diff] if first_diff < len(mut_aa) else "*"
            return f"p.{ref_res}{pos_1based}{mut_res}fs*{tail}"

        if len(mut_aa) < len(wt_aa) and first_diff == len(mut_aa):
            return f"p.{wt_aa[first_diff]}{pos_1based}*"

        if len(mut_aa) == len(wt_aa):
            diffs = [
                f"{wt_aa[i]}{i + 1}{mut_aa[i]}"
                for i in range(len(wt_aa))
                if wt_aa[i] != mut_aa[i]
            ]
            if len(diffs) == 1:
                return f"p.{diffs[0]}"
            return "p.(" + ";".join(diffs[:3]) + ")"

        return f"p.{wt_aa[min(first_diff, len(wt_aa) - 1)]}{pos_1based}indel"
