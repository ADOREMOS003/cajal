"""Predictor heads and default / pretrained 7-slot registry builders."""

from cajal.heads.base import (
    ALPHAGENOME_RESTRICTED_POLICY,
    PERMISSIVE_OPEN_POLICY,
    LicensePolicyViolationError,
    PredictorHead,
)
from cajal.heads.pretrained_wave1 import (
    Esm2Runner,
    PangolinBrainRunner,
    PretrainedEsm2EmbeddingHead,
    PretrainedSpliceAndGatingHead,
    PretrainedTurnoverSinkHead,
)
from cajal.heads.registry import PredictorRegistry
from cajal.heads.wave1 import (
    SequenceEmbeddingHead,
    SpliceAndGatingHead,
    TurnoverSinkHead,
)
from cajal.heads.wave2_3 import (
    AlphaGenomeInferenceOnlyHead,
    CalciumTranscriptionHead,
    CompartmentTransportHead,
    CryoEtStructureHead,
    TranslationSourceHead,
)


def build_default_registry() -> PredictorRegistry:
    """Instantiate a lightweight PredictorRegistry using fast sequence-motif adapters."""
    registry = PredictorRegistry()
    registry.register(TranslationSourceHead())
    registry.register(TurnoverSinkHead())
    registry.register(CompartmentTransportHead())
    registry.register(CalciumTranscriptionHead())
    registry.register(SpliceAndGatingHead())
    registry.register(CryoEtStructureHead())
    registry.register(SequenceEmbeddingHead())
    return registry


def build_pretrained_wave1_registry(
    esm_model_id: str = "facebook/esm2_t12_35M_UR50D",
) -> PredictorRegistry:
    """Instantiate a PredictorRegistry backed by real PyTorch Pangolin Brain + Meta ESM-2 weights."""
    registry = build_default_registry()
    registry.register(PretrainedSpliceAndGatingHead(esm_model_id=esm_model_id), overwrite=True)
    registry.register(PretrainedTurnoverSinkHead(esm_model_id=esm_model_id), overwrite=True)
    registry.register(PretrainedEsm2EmbeddingHead(esm_model_id=esm_model_id), overwrite=True)
    return registry


__all__ = [
    "ALPHAGENOME_RESTRICTED_POLICY",
    "PERMISSIVE_OPEN_POLICY",
    "AlphaGenomeInferenceOnlyHead",
    "CalciumTranscriptionHead",
    "CompartmentTransportHead",
    "CryoEtStructureHead",
    "Esm2Runner",
    "LicensePolicyViolationError",
    "PangolinBrainRunner",
    "PredictorHead",
    "PredictorRegistry",
    "PretrainedEsm2EmbeddingHead",
    "PretrainedSpliceAndGatingHead",
    "PretrainedTurnoverSinkHead",
    "SequenceEmbeddingHead",
    "SpliceAndGatingHead",
    "TranslationSourceHead",
    "TurnoverSinkHead",
    "build_default_registry",
    "build_pretrained_wave1_registry",
]
