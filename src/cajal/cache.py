"""Content-addressed cache for expensive sequence-to-function head predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from cajal.schemas import CellularContext, ParameterShift, SequenceSliceBundle


class PredictionCache:
    """In-memory + optional JSON disk cache keyed by variant, slice digest, context, and model."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._memory: dict[str, list[ParameterShift]] = {}
        self._cache_dir = cache_dir
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def make_key(
        bundle: SequenceSliceBundle,
        context: CellularContext,
        model_name: str,
        model_version: str,
    ) -> str:
        raw = (
            f"{bundle.variant.variant_id}|{bundle.transcript.transcript_id}|"
            f"{bundle.slice_sha256}|{context.species}|{context.cell_type}|"
            f"{context.developmental_stage}|{model_name}|{model_version}"
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> list[ParameterShift] | None:
        if key in self._memory:
            self.hits += 1
            return self._memory[key]
        if self._cache_dir is not None:
            path = self._cache_dir / f"{key}.json"
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                shifts = [ParameterShift.model_validate(item) for item in payload]
                self._memory[key] = shifts
                self.hits += 1
                return shifts
        self.misses += 1
        return None

    def put(self, key: str, shifts: list[ParameterShift]) -> None:
        self._memory[key] = shifts
        if self._cache_dir is not None:
            path = self._cache_dir / f"{key}.json"
            payload = [s.model_dump(mode="json") for s in shifts]
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
