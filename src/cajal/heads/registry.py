"""7-slot PredictorRegistry managing Cajal's sequence-to-parameter plug-in heads."""

from __future__ import annotations

from cajal.heads.base import PredictorHead
from cajal.schemas import HeadSlot, UsageMode


class PredictorRegistry:
    """Typed registry enforcing the 7-slot Cajal architecture and model license compliance."""

    def __init__(self) -> None:
        self._heads: dict[HeadSlot, PredictorHead] = {}

    def register(self, head: PredictorHead, *, overwrite: bool = True) -> None:
        if head.slot in self._heads and not overwrite:
            existing = self._heads[head.slot]
            raise ValueError(
                f"Slot {head.slot} is already occupied by {existing.model_name} "
                f"(pass overwrite=True to swap)."
            )
        self._heads[head.slot] = head

    def get(self, slot: HeadSlot) -> PredictorHead | None:
        return self._heads.get(slot)

    def active_heads(
        self,
        max_wave: int = 3,
        usage_mode: UsageMode | None = None,
    ) -> list[PredictorHead]:
        """Return registered heads up to `max_wave`, verifying `usage_mode` ToS compliance."""
        ordered: list[PredictorHead] = []
        for slot in HeadSlot:
            head = self._heads.get(slot)
            if head is not None and head.wave <= max_wave:
                if usage_mode is not None:
                    head.validate_usage_mode(usage_mode)
                ordered.append(head)
        return ordered

    def missing_slots(self) -> list[HeadSlot]:
        return [slot for slot in HeadSlot if slot not in self._heads]

    def summary_table(self) -> list[dict[str, str | int | bool]]:
        rows: list[dict[str, str | int | bool]] = []
        for slot in HeadSlot:
            head = self._heads.get(slot)
            if head is None:
                rows.append(
                    {
                        "slot": slot.value,
                        "status": "empty",
                        "model": "-",
                        "wave": 0,
                        "license": "-",
                        "ml_train_ok": False,
                    }
                )
            else:
                rows.append(
                    {
                        "slot": slot.value,
                        "status": "registered",
                        "model": f"{head.model_name}@{head.model_version}",
                        "wave": head.wave,
                        "license": head.license_policy.license_id,
                        "ml_train_ok": head.license_policy.allows_downstream_ml_training,
                    }
                )
        return rows
