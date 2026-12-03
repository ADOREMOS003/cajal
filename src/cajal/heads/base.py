"""Abstract interface and license-compliance policy for Cajal predictor heads."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from cajal.schemas import (
    CellularContext,
    HeadSlot,
    ModelLicensePolicy,
    ParameterShift,
    SequenceSliceBundle,
    UsageMode,
)

PERMISSIVE_OPEN_POLICY = ModelLicensePolicy(
    license_id="MIT_or_Apache-2.0",
    allows_downstream_ml_training=True,
    allows_commercial_use=True,
    allows_external_llm_prompting=True,
    notes="Open-weights permissive model; safe for training Cajal plant, GFlowNets, and LLM ingestion.",
)

ALPHAGENOME_RESTRICTED_POLICY = ModelLicensePolicy(
    license_id="AlphaGenome-API-ToS",
    allows_downstream_ml_training=False,
    allows_commercial_use=False,
    allows_external_llm_prompting=False,
    notes=(
        "AlphaGenome ToS: non-commercial research inference only; outputs must NOT be used "
        "to train downstream ML models (neural SDEs, hypernetworks, GFlowNets, or LLMs)."
    ),
)


class LicensePolicyViolationError(PermissionError):
    """Raised when a PredictorHead's ToS forbids the requested UsageMode."""


class PredictorHead(ABC):
    """Base contract implemented by all 7 sequence-to-function predictor heads."""

    slot: HeadSlot
    model_name: str
    model_version: str
    wave: Literal[1, 2, 3]
    license_policy: ModelLicensePolicy = PERMISSIVE_OPEN_POLICY

    def validate_usage_mode(self, mode: UsageMode) -> None:
        """Enforce upstream model Terms of Service before running or exporting predictions."""
        if (
            mode == UsageMode.DOWNSTREAM_ML_TRAINING
            and not self.license_policy.allows_downstream_ml_training
        ):
            raise LicensePolicyViolationError(
                f"{self.model_name} ({self.license_policy.license_id}) prohibits "
                f"training downstream ML models. Swap in an open-weights head (e.g., Borzoi) "
                f"or set usage_mode=UsageMode.NONCOMMERCIAL_INFERENCE_ONLY for zero-shot benchmarking."
            )
        if (
            mode == UsageMode.LLM_AGENT_INGESTION
            and not self.license_policy.allows_external_llm_prompting
        ):
            raise LicensePolicyViolationError(
                f"{self.model_name} ({self.license_policy.license_id}) prohibits "
                f"routing outputs into external LLM APIs that may train on prompts."
            )

    @abstractmethod
    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        """Map paired WT/Mutant sequence slices to typed ParameterShift distributions."""
