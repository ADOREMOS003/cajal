"""Wave-1 predictor heads: Splicing/Kinetics, NMD/Turnover Sink, and Sequence Embeddings."""

from __future__ import annotations

import numpy as np

from cajal.heads.base import PredictorHead
from cajal.isoforms.gflownet import compute_isoform_posterior
from cajal.schemas import (
    AlleleSequenceSlices,
    CellularContext,
    Compartment,
    HeadSlot,
    ParameterShift,
    SequenceSliceBundle,
)

POSITIVE_AA = set("RKH")
NEGATIVE_AA = set("DE")
HYDROPHOBIC_AA = set("AILMFWV")


def compute_sequence_embedding(slices: AlleleSequenceSlices) -> np.ndarray:
    """Deterministic 16-D physicochemical + codon/AA composition embedding (ESM C / Evo 2 proxy)."""
    aa = slices.protein_aa
    rna = slices.mature_mrna
    aa_len = max(1, len(aa))
    rna_len = max(1, len(rna))

    pos_frac = sum(c in POSITIVE_AA for c in aa) / aa_len
    neg_frac = sum(c in NEGATIVE_AA for c in aa) / aa_len
    hydro_frac = sum(c in HYDROPHOBIC_AA for c in aa) / aa_len
    pro_gly_frac = sum(c in "PG" for c in aa) / aa_len
    cys_frac = aa.count("C") / aa_len
    aromatic_frac = sum(c in "FYW" for c in aa) / aa_len

    gc_content = (rna.count("G") + rna.count("C")) / rna_len
    utr5_ratio = len(slices.utr5) / rna_len
    utr3_ratio = len(slices.utr3) / rna_len
    cds_ratio = len(slices.cds_rna) / rna_len

    # Positional charge & hydropathy moments along protein N->C axis
    if len(aa) > 0:
        positions = np.linspace(0.0, 1.0, len(aa))
        charges = np.array(
            [1.0 if c in POSITIVE_AA else (-1.0 if c in NEGATIVE_AA else 0.0) for c in aa]
        )
        hydro = np.array([1.0 if c in HYDROPHOBIC_AA else 0.0 for c in aa])
        charge_dipole = float(np.mean(charges * (positions - 0.5)))
        hydro_dipole = float(np.mean(hydro * (positions - 0.5)))
    else:
        charge_dipole = 0.0
        hydro_dipole = 0.0

    # Canonical splice preservation fraction
    canonical_junc = 0
    total_junc = 0
    for j in slices.splice_junctions:
        if j.acceptor_dinucleotide != "NA":
            total_junc += 1
            canonical_junc += int(j.acceptor_dinucleotide == "AG")
        if j.donor_dinucleotide != "NA":
            total_junc += 1
            canonical_junc += int(j.donor_dinucleotide == "GT")
    splice_integrity = canonical_junc / max(1, total_junc)

    vec = np.array(
        [
            pos_frac,
            neg_frac,
            hydro_frac,
            pro_gly_frac,
            cys_frac,
            aromatic_frac,
            gc_content,
            utr5_ratio,
            cds_ratio,
            utr3_ratio,
            charge_dipole,
            hydro_dipole,
            splice_integrity,
            1.0 - slices.ptc_info.truncated_fraction,
            float(not slices.ptc_info.triggers_nmd_55nt_rule),
            np.tanh(len(aa) / 100.0),
        ],
        dtype=np.float64,
    )
    return np.round(vec, 6)


class SpliceAndGatingHead(PredictorHead):
    """Wave-1 slot `FAST_SPLICE_KINETICS`: SpliceAI/Pangolin + GFlowNet + channel/GAP kinetics."""

    slot = HeadSlot.FAST_SPLICE_KINETICS
    model_name = "SplicePangolin_ChannelBiophys_v1"
    model_version = "0.1.0"
    wave = 1

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        isoform_post = compute_isoform_posterior(bundle, context.developmental_stage)
        ood = not bundle.conserved_locus_position
        ood_reason = "Variant position not conserved across mammalian orthologs" if ood else None

        # Fraction of neonatal 5N-like or alternative exon usage
        wt_5n = sum(
            p for iso, p in isoform_post.wt_probabilities.items() if "5N" in iso.split("+")
        )
        mut_5n = sum(
            p for iso, p in isoform_post.mut_probabilities.items() if "5N" in iso.split("+")
        )

        shifts: list[ParameterShift] = [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="isoform_js_divergence",
                compartment_scope=[Compartment.SOMA, Compartment.AIS, Compartment.SPINE],
                wt_value=0.0,
                mut_value=isoform_post.js_divergence,
                delta_mean=isoform_post.js_divergence,
                delta_std=0.02 + 0.1 * isoform_post.js_divergence,
                ood_flag=ood,
                ood_reason=ood_reason,
            )
        ]

        wt_aa = bundle.wt.protein_aa
        mut_aa = bundle.mut.protein_aa

        if bundle.transcript.gene_family == "voltage_gated_sodium_channel":
            # Evaluate voltage-sensor (S4), inactivation-gate, and pore-loop domain perturbations
            v_half_act_shift_mv = 2.2 * (mut_5n - wt_5n)  # 5N shifts activation slightly depolarized
            inact_persistent_shift = 0.0
            conductance_scale = 1.0 - bundle.mut.ptc_info.truncated_fraction

            # Detect splice donor/acceptor ablation causing exon skipping LoF
            if isoform_post.js_divergence > 0.18:
                conductance_scale *= max(0.15, 1.0 - 0.85 * isoform_post.js_divergence)

            min_len = min(len(wt_aa), len(mut_aa))
            for idx in range(min_len):
                if wt_aa[idx] == mut_aa[idx]:
                    continue
                for dom in bundle.transcript.domains:
                    if dom.aa_start <= idx < dom.aa_end:
                        if dom.role == "voltage_sensor":
                            # Neutralizing gating arginines/lysines impairs activation; acidic->neutral hyperpolarizes
                            if wt_aa[idx] in POSITIVE_AA and mut_aa[idx] not in POSITIVE_AA:
                                v_half_act_shift_mv += 6.5  # Depolarizing LoF shift
                            else:
                                v_half_act_shift_mv -= 5.2  # Hyperpolarizing GoF shift
                        elif dom.role == "inactivation_gate":
                            # Disrupting IFM/hydrophobic fast-inactivation latch increases persistent Na+ current (GoF)
                            v_half_act_shift_mv -= 3.8
                            inact_persistent_shift += 0.45
                        elif dom.role == "pore_loop":
                            conductance_scale *= 0.25

            shifts.extend(
                [
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="nav_v_half_act_mv",
                        compartment_scope=[
                            Compartment.AIS,
                            Compartment.PROXIMAL_DENDRITE,
                            Compartment.DISTAL_DENDRITE,
                        ],
                        wt_value=-32.0 + 2.2 * wt_5n,
                        mut_value=-32.0 + 2.2 * wt_5n + v_half_act_shift_mv,
                        delta_mean=round(v_half_act_shift_mv, 4),
                        delta_std=1.15 if v_half_act_shift_mv != 0.0 else 0.25,
                        ood_flag=ood,
                        ood_reason=ood_reason,
                    ),
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="nav_persistent_current_frac",
                        compartment_scope=[Compartment.AIS, Compartment.PROXIMAL_DENDRITE],
                        wt_value=0.015,
                        mut_value=round(0.015 + inact_persistent_shift * 0.06, 5),
                        delta_mean=round(inact_persistent_shift * 0.06, 5),
                        delta_std=0.005 if inact_persistent_shift > 0 else 0.001,
                        ood_flag=ood,
                        ood_reason=ood_reason,
                    ),
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="intrinsic_unit_activity",
                        compartment_scope=[
                            Compartment.AIS,
                            Compartment.PROXIMAL_DENDRITE,
                            Compartment.DISTAL_DENDRITE,
                        ],
                        wt_value=1.0,
                        mut_value=round(conductance_scale, 4),
                        delta_mean=round(conductance_scale - 1.0, 4),
                        delta_std=0.08 if conductance_scale < 1.0 else 0.02,
                        ood_flag=ood,
                        ood_reason=ood_reason,
                    ),
                ]
            )
        elif bundle.transcript.gene_family == "synaptic_ras_gap":
            # SYNGAP1 catalytic GAP activity & alpha1 C-terminal PDZ ligand retention
            gap_activity = 1.0 - bundle.mut.ptc_info.truncated_fraction
            min_len = min(len(wt_aa), len(mut_aa))
            for idx in range(min_len):
                if wt_aa[idx] != mut_aa[idx]:
                    for dom in bundle.transcript.domains:
                        if dom.aa_start <= idx < dom.aa_end and dom.role == "ras_gap_catalytic":
                            gap_activity *= 0.30

            # Check retention of C-terminal QTRV PDZ-binding motif (alpha1 isoform signature)
            wt_has_pdz = wt_aa.endswith("QTRV")
            mut_has_pdz = mut_aa.endswith("QTRV") and not bundle.mut.ptc_info.has_premature_stop
            wt_pdz_val = 1.0 if wt_has_pdz else 0.35
            mut_pdz_val = (1.0 if mut_has_pdz else 0.15) * max(0.2, 1.0 - isoform_post.js_divergence)

            shifts.extend(
                [
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="intrinsic_unit_activity",
                        compartment_scope=[Compartment.SPINE, Compartment.DISTAL_DENDRITE],
                        wt_value=1.0,
                        mut_value=round(gap_activity, 4),
                        delta_mean=round(gap_activity - 1.0, 4),
                        delta_std=0.07 if gap_activity < 1.0 else 0.02,
                        ood_flag=ood,
                        ood_reason=ood_reason,
                    ),
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="psd_pdz_retention",
                        compartment_scope=[Compartment.SPINE],
                        wt_value=wt_pdz_val,
                        mut_value=round(mut_pdz_val, 4),
                        delta_mean=round(mut_pdz_val - wt_pdz_val, 4),
                        delta_std=0.06,
                        ood_flag=ood,
                        ood_reason=ood_reason,
                    ),
                ]
            )
        return shifts


class TurnoverSinkHead(PredictorHead):
    """Wave-1 slot `UOT_SINK`: Saluki/Orthrus mRNA stability + 55-nt NMD + ESM degron decay."""

    slot = HeadSlot.UOT_SINK
    model_name = "SalukiOrthrus_NMD_Degron_v1"
    model_version = "0.1.0"
    wave = 1

    @staticmethod
    def _mrna_decay_rate(slices: AlleleSequenceSlices) -> float:
        # Base decay rate (1/hr) + AU-rich element (AUUUA) destabilization + NMD surge
        are_count = slices.utr3.count("AUUUA")
        base_rate = 0.08 + 0.035 * are_count
        if slices.ptc_info.triggers_nmd_55nt_rule:
            # 50-55 nt EJC rule triggers rapid SMG1/UPF1-mediated mRNA clearance (~90% reduction)
            base_rate *= 9.5
        elif slices.ptc_info.has_premature_stop:
            # Last-exon PTC escapes canonical EJC NMD but experiences mild non-canonical decay
            base_rate *= 1.35
        return round(base_rate, 5)

    @staticmethod
    def _protein_decay_rate(slices: AlleleSequenceSlices, wt_aa: str) -> float:
        aa = slices.protein_aa
        if not aa:
            return 0.65
        # PEST-like acidic/proline/serine degron motif density + truncation unfolding penalty
        pest_hits = sum(
            1
            for i in range(max(0, len(aa) - 5))
            if sum(c in "PESTD" for c in aa[i : i + 6]) >= 5
        )
        rate = 0.045 + 0.015 * pest_hits
        if slices.ptc_info.has_premature_stop:
            rate += 0.22 * slices.ptc_info.truncated_fraction
        elif len(aa) == len(wt_aa):
            # Proline introduction inside structured regions increases proteasome clearance
            pro_gain = sum(
                1 for w, m in zip(wt_aa, aa, strict=False) if w != "P" and m == "P"
            )
            rate += 0.04 * pro_gain
        return round(rate, 5)

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        wt_mrna_k = self._mrna_decay_rate(bundle.wt)
        mut_mrna_k = self._mrna_decay_rate(bundle.mut)

        wt_prot_k = self._protein_decay_rate(bundle.wt, bundle.wt.protein_aa)
        mut_prot_k = self._protein_decay_rate(bundle.mut, bundle.wt.protein_aa)

        all_compartments = list(Compartment)
        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="mrna_decay_rate_hr",
                compartment_scope=all_compartments,
                wt_value=wt_mrna_k,
                mut_value=mut_mrna_k,
                delta_mean=round(mut_mrna_k - wt_mrna_k, 5),
                delta_std=round(0.08 * abs(mut_mrna_k - wt_mrna_k) + 0.005, 5),
                ood_flag=not bundle.conserved_locus_position,
            ),
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="protein_decay_rate_hr",
                compartment_scope=all_compartments,
                wt_value=wt_prot_k,
                mut_value=mut_prot_k,
                delta_mean=round(mut_prot_k - wt_prot_k, 5),
                delta_std=round(0.10 * abs(mut_prot_k - wt_prot_k) + 0.004, 5),
                ood_flag=not bundle.conserved_locus_position,
            ),
        ]


class SequenceEmbeddingHead(PredictorHead):
    """Wave-1 slot `GENE_EMBEDDING` (Tier 2): ESM C / Evo 2 compressed latent shift."""

    slot = HeadSlot.GENE_EMBEDDING
    model_name = "ESMC_Evo2_CompressedAdapter_v1"
    model_version = "0.1.0"
    wave = 1

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        wt_emb = compute_sequence_embedding(bundle.wt)
        mut_emb = compute_sequence_embedding(bundle.mut)
        l2_dist = float(np.linalg.norm(mut_emb - wt_emb))

        # Extreme embedding displacement indicates potential off-manifold sequence change
        ood = l2_dist > 0.85 or (not bundle.conserved_locus_position)
        reason = (
            "Large Tier-2 sequence embedding shift (off-manifold warning)"
            if l2_dist > 0.85
            else (
                "Non-conserved ortholog site"
                if not bundle.conserved_locus_position
                else None
            )
        )

        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="tier2_embedding_l2_shift",
                compartment_scope=list(Compartment),
                wt_value=0.0,
                mut_value=round(l2_dist, 5),
                delta_mean=round(l2_dist, 5),
                delta_std=round(0.05 * l2_dist + 0.01, 5),
                ood_flag=ood,
                ood_reason=reason,
                tier=2,
            )
        ]
