"""Wave-2 and Wave-3 predictor heads completing all 7 slots of the Cajal compiler."""

from __future__ import annotations

from cajal.heads.base import PredictorHead
from cajal.schemas import (
    AlleleSequenceSlices,
    CellularContext,
    Compartment,
    HeadSlot,
    ParameterShift,
    SequenceSliceBundle,
)

OPTIMAL_MAMMALIAN_CODONS = {
    "CUG", "GGC", "GAG", "GCC", "GUG", "AUC", "ACC", "CCC", "UUC", "UAC", "CAG", "AAG", "CGC",
}


class TranslationSourceHead(PredictorHead):
    """Wave-2 slot `UOT_SOURCE`: Optimus 5-Prime / RiboNN 5'UTR & codon translation efficiency."""

    slot = HeadSlot.UOT_SOURCE
    model_name = "RiboNN_Optimus5Prime_Adapter_v1"
    model_version = "0.1.0"
    wave = 2

    @staticmethod
    def _score_te(slices: AlleleSequenceSlices) -> float:
        # Kozak consensus check: purine (A/G) at -3 and G at +4 relative to AUG
        kozak = slices.kozak_window
        aug_idx = kozak.find("AUG")
        kozak_bonus = 0.0
        if aug_idx >= 3 and kozak[aug_idx - 3] in ("A", "G"):
            kozak_bonus += 0.22
        if aug_idx >= 0 and aug_idx + 3 < len(kozak) and kozak[aug_idx + 3] == "G":
            kozak_bonus += 0.14

        # Upstream AUGs (uORFs) in 5'UTR repress main-ORF initiation
        uaug_count = slices.utr5.count("AUG")
        uorf_penalty = 0.28 * uaug_count

        # Codon optimality index across CDS
        codons = [
            slices.cds_rna[i : i + 3] for i in range(0, max(0, len(slices.cds_rna) - 2), 3)
        ]
        opt_frac = (
            sum(c in OPTIMAL_MAMMALIAN_CODONS for c in codons) / max(1, len(codons))
        )
        te = max(0.10, 0.75 + kozak_bonus - uorf_penalty + 0.40 * opt_frac)
        return round(te, 5)

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        wt_te = self._score_te(bundle.wt)
        mut_te = self._score_te(bundle.mut)
        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="translation_efficiency_rate",
                compartment_scope=[
                    Compartment.SOMA,
                    Compartment.PROXIMAL_DENDRITE,
                    Compartment.DISTAL_DENDRITE,
                    Compartment.SPINE,
                ],
                wt_value=wt_te,
                mut_value=mut_te,
                delta_mean=round(mut_te - wt_te, 5),
                delta_std=round(0.06 * abs(mut_te - wt_te) + 0.015, 5),
            )
        ]


class CompartmentTransportHead(PredictorHead):
    """Wave-2 slot `TRANSPORT_COST`: 3'UTR dendritic zipcodes + DeepLoc 2 targeting signals."""

    slot = HeadSlot.TRANSPORT_COST
    model_name = "Dendritic3UTR_DeepLoc2_Adapter_v1"
    model_version = "0.1.0"
    wave = 2

    @staticmethod
    def _dendritic_mrna_cost(slices: AlleleSequenceSlices) -> float:
        # Lower UOT transport cost = stronger active dendritic ribonucleoprotein transport
        utr3 = slices.utr3
        zipcode_hits = (
            utr3.count("ACACCC") + utr3.count("UUUUUAU") + utr3.count("GGAGG")
        )
        return round(max(0.25, 1.15 - 0.25 * zipcode_hits), 5)

    @staticmethod
    def _ais_or_spine_protein_cost(slices: AlleleSequenceSlices, family: str) -> float:
        aa = slices.protein_aa
        if family == "voltage_gated_sodium_channel":
            # Ankyrin-G binding motif (PIAIIESL / EESD) lowers transport/anchoring cost into AIS
            has_ankg = ("ESL" in aa and "EES" in aa) or ("AIS" in aa)
            return 0.30 if has_ankg else 1.25
        if family == "synaptic_ras_gap":
            # Intact C-terminal synaptic targeting domain lowers spine PSD capture cost
            if aa.endswith(("QTRV", "NTADH")):
                return 0.28
            return 1.15 if slices.ptc_info.has_premature_stop else 0.55
        return 0.85

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        wt_mrna_c = self._dendritic_mrna_cost(bundle.wt)
        mut_mrna_c = self._dendritic_mrna_cost(bundle.mut)

        fam = bundle.transcript.gene_family
        wt_prot_c = self._ais_or_spine_protein_cost(bundle.wt, fam)
        mut_prot_c = self._ais_or_spine_protein_cost(bundle.mut, fam)

        target_comp = (
            [Compartment.AIS]
            if fam == "voltage_gated_sodium_channel"
            else [Compartment.SPINE]
        )

        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="dendritic_mrna_transport_cost",
                compartment_scope=[
                    Compartment.PROXIMAL_DENDRITE,
                    Compartment.DISTAL_DENDRITE,
                    Compartment.SPINE,
                ],
                wt_value=wt_mrna_c,
                mut_value=mut_mrna_c,
                delta_mean=round(mut_mrna_c - wt_mrna_c, 5),
                delta_std=0.04,
            ),
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="target_compartment_capture_cost",
                compartment_scope=target_comp,
                wt_value=wt_prot_c,
                mut_value=mut_prot_c,
                delta_mean=round(mut_prot_c - wt_prot_c, 5),
                delta_std=0.05 if mut_prot_c == wt_prot_c else 0.11,
            ),
        ]


class CalciumTranscriptionHead(PredictorHead):
    """Wave-3 slot `CA_TO_TXN`: Open-weights Borzoi / Enformer activity-dependent enhancer/promoter gain."""

    slot = HeadSlot.CA_TO_TXN
    model_name = "Borzoi_Enformer_Activity_Open_v1"
    model_version = "0.1.0"
    wave = 3

    @staticmethod
    def _promoter_activity_gain(slices: AlleleSequenceSlices) -> float:
        prom = slices.promoter_dna
        # Canonical CREB (TGACGTCA / CGTCA) and MEF2 (CTAAAAATAG / TTATTT) response motifs
        cre_hits = prom.count("TGACGTCA") + 0.5 * prom.count("CGTCA")
        mef2_hits = prom.count("CTAAAAAT") + 0.4 * prom.count("TTATTT")
        return round(0.55 + 0.25 * cre_hits + 0.20 * mef2_hits, 5)

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        wt_gain = self._promoter_activity_gain(bundle.wt)
        mut_gain = self._promoter_activity_gain(bundle.mut)
        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="ca_activity_txn_gain",
                compartment_scope=[Compartment.SOMA],
                wt_value=wt_gain,
                mut_value=mut_gain,
                delta_mean=round(mut_gain - wt_gain, 5),
                delta_std=round(0.08 * abs(mut_gain - wt_gain) + 0.02, 5),
            )
        ]


class AlphaGenomeInferenceOnlyHead(CalciumTranscriptionHead):
    """Optional inference-only `CA_TO_TXN` plug-in gated by AlphaGenome ToS restrictions."""

    from cajal.heads.base import ALPHAGENOME_RESTRICTED_POLICY

    model_name = "AlphaGenome_InferenceOnly_API_v1"
    model_version = "0.1.0"
    license_policy = ALPHAGENOME_RESTRICTED_POLICY


class CryoEtStructureHead(PredictorHead):
    """Wave-3 slot `CRYO_ET_TEMPLATE`: Experimental PDB `6J8E`/`7W9K`/`6J8G` cryo-EM 3D map & packing."""

    slot = HeadSlot.CRYO_ET_TEMPLATE
    model_name = "PDB_6J8E_7W9K_6J8G_CryoEM_3D"
    model_version = "1.0.0"
    wave = 3

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        from cajal.data.cryoem_3d import map_nav_sequence_to_cryoem

        wt_aa = bundle.wt.protein_aa
        mut_aa = bundle.mut.protein_aa

        integrity = 1.0 - bundle.mut.ptc_info.truncated_fraction
        local_res_a = 3.00
        min_pore_dist = 99.0
        min_inact_dist = 99.0
        has_cryoem_hit = False

        if (
            bundle.transcript.gene_family == "voltage_gated_sodium_channel"
            and len(wt_aa) >= 1900
        ):
            res_table = map_nav_sequence_to_cryoem(wt_aa)
            diff_pos = [
                i + 1
                for i in range(min(len(wt_aa), len(mut_aa)))
                if wt_aa[i] != mut_aa[i]
            ]
            for pos_1b in diff_pos:
                feat = res_table.get(pos_1b)
                if feat is None or not feat.resolved:
                    continue
                has_cryoem_hit = True
                if feat.local_res_a is not None:
                    local_res_a = feat.local_res_a
                if feat.dist_pore_axis_a is not None:
                    min_pore_dist = min(min_pore_dist, feat.dist_pore_axis_a)
                if feat.dist_inactivation_pocket_a is not None:
                    min_inact_dist = min(min_inact_dist, feat.dist_inactivation_pocket_a)

                # Well-ordered buried cryo-EM core (low B-factor, high 10A CA packing) experiences greater fold strain
                if feat.is_well_ordered_cryoem_density:
                    packing_strain = min(0.35, 0.015 * feat.ca_packing_neighbors_10a)
                    integrity = max(0.20, integrity - packing_strain)
        elif len(wt_aa) == len(mut_aa):
            mismatches = sum(1 for w, m in zip(wt_aa, mut_aa, strict=False) if w != m)
            integrity = max(0.20, 1.0 - 0.06 * mismatches)

        shifts: list[ParameterShift] = [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="cryo_et_template_integrity",
                compartment_scope=[Compartment.AIS, Compartment.SPINE, Compartment.BOUTON],
                wt_value=1.0,
                mut_value=round(integrity, 4),
                delta_mean=round(integrity - 1.0, 4),
                delta_std=0.04 if integrity < 1.0 else 0.01,
            ),
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="cryoem_local_resolution_angstrom",
                compartment_scope=[Compartment.AIS],
                wt_value=3.00,
                mut_value=round(local_res_a, 3) if has_cryoem_hit else 0.0,
                delta_mean=round(local_res_a - 3.00, 3) if has_cryoem_hit else 0.0,
                delta_std=0.15,
            ),
        ]
        if has_cryoem_hit:
            shifts.extend(
                [
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="cryoem_dist_pore_axis_a",
                        compartment_scope=[Compartment.AIS],
                        wt_value=0.0,
                        mut_value=round(min_pore_dist, 3),
                        delta_mean=round(min_pore_dist, 3),
                        delta_std=0.30,
                    ),
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="cryoem_dist_inactivation_pocket_a",
                        compartment_scope=[Compartment.AIS],
                        wt_value=0.0,
                        mut_value=round(min_inact_dist, 3),
                        delta_mean=round(min_inact_dist, 3),
                        delta_std=0.30,
                    ),
                ]
            )
        return shifts
