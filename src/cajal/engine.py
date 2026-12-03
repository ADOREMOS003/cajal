"""Top-level CajalEngine orchestrating sequence compilation and plant simulation."""

from __future__ import annotations

from pathlib import Path

from cajal.cache import PredictionCache
from cajal.heads import PredictorRegistry, build_default_registry
from cajal.heads.wave1 import compute_sequence_embedding
from cajal.isoforms.gflownet import compute_isoform_posterior
from cajal.plant.compartment_plant import CompartmentPlant
from cajal.schemas import (
    CellularContext,
    DeltaThetaBundle,
    ParameterShift,
    PhysiologyReportCard,
    TranscriptModel,
    VariantSpec,
)
from cajal.sequence.extractor import SequenceExtractor


class CajalEngine:
    """End-to-end Sequence-to-Parameter Compiler and Two-Speed Neuronal Plant Engine."""

    def __init__(
        self,
        registry: PredictorRegistry | None = None,
        cache_dir: Path | None = None,
        n_mc_samples: int = 48,
    ) -> None:
        self.extractor = SequenceExtractor()
        self.registry = registry or build_default_registry()
        self.cache = PredictionCache(cache_dir=cache_dir)
        self.plant = CompartmentPlant(n_mc_samples=n_mc_samples)

    def compile_delta_theta(
        self,
        transcript: TranscriptModel,
        variant: VariantSpec,
        context: CellularContext | None = None,
        *,
        max_wave: int = 3,
    ) -> DeltaThetaBundle:
        """Compile a variant into a typed multi-head `DeltaThetaBundle`."""
        ctx = context or CellularContext()
        bundle = self.extractor.extract(transcript, variant)

        all_shifts: list[ParameterShift] = []
        for head in self.registry.active_heads(
            max_wave=max_wave,
            usage_mode=ctx.usage_mode,
        ):
            key = self.cache.make_key(bundle, ctx, head.model_name, head.model_version)
            cached = self.cache.get(key)
            if cached is None:
                predicted = head.predict(bundle, ctx)
                self.cache.put(key, predicted)
                all_shifts.extend(predicted)
            else:
                all_shifts.extend(cached)

        isoform_post = compute_isoform_posterior(bundle, ctx.developmental_stage)
        wt_emb = compute_sequence_embedding(bundle.wt).tolist()
        mut_emb = compute_sequence_embedding(bundle.mut).tolist()

        # Cross-check Tier-1 explicit biophysical shifts vs Tier-2 sequence embedding shift
        tier1_shifts = [s for s in all_shifts if s.tier == 1]
        tier2_shifts = [s for s in all_shifts if s.tier == 2]
        max_tier1_rel = max(
            (abs(s.delta_mean) / max(0.05, abs(s.wt_value) + 0.05) for s in tier1_shifts),
            default=0.0,
        )
        tier2_l2 = tier2_shifts[0].delta_mean if tier2_shifts else 0.0

        disagreement = (tier2_l2 > 0.22 and max_tier1_rel < 0.03) or (
            max_tier1_rel > 0.50 and tier2_l2 < 0.005 and bundle.wt.protein_aa != bundle.mut.protein_aa
        )

        ood_reasons: list[str] = []
        for s in all_shifts:
            if s.ood_flag and s.ood_reason and s.ood_reason not in ood_reasons:
                ood_reasons.append(s.ood_reason)
        if disagreement:
            ood_reasons.append(
                "Tier-1 explicit heads and Tier-2 sequence embedding shift disagree"
            )

        return DeltaThetaBundle(
            variant_id=variant.variant_id,
            gene_symbol=transcript.gene_symbol,
            transcript_id=transcript.transcript_id,
            aa_change_summary=bundle.aa_change_summary,
            context=ctx,
            shifts=all_shifts,
            isoform_posterior=isoform_post,
            wt_embedding=wt_emb,
            mut_embedding=mut_emb,
            tier1_tier2_disagreement_flag=disagreement,
            ood_flags=ood_reasons,
        )

    def run_variant(
        self,
        transcript: TranscriptModel,
        variant: VariantSpec,
        context: CellularContext | None = None,
        *,
        max_wave: int = 3,
    ) -> PhysiologyReportCard:
        """Execute full sequence -> DeltaTheta -> compartment plant -> physiology pipeline."""
        delta_theta = self.compile_delta_theta(
            transcript=transcript,
            variant=variant,
            context=context,
            max_wave=max_wave,
        )
        return self.plant.simulate_report(
            variant=variant,
            transcript=transcript,
            delta_theta=delta_theta,
        )
