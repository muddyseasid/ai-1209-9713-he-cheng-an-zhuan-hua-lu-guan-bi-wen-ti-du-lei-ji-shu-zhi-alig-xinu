"""Primary reformer multi-row tube skin ingestion contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TubeSkinSample:
    """Single infrared pyrometer and process measurement for one reformer tube."""

    bank_id: str
    row_code: str
    tube_no: int
    scan_seq: int
    ts_ms: int
    skin_temp_c: float
    steam_carbon_ratio: float
    flue_gas_temp_c: float
    tube_pressure_mpa: float
    burner_firing_pct: float
    creep_damage_rate: float
    slot_padded: bool = False

    def feature_vector(self) -> tuple[float, float, float, float, float]:
        """Return the ordered five-feature tuple for scaling and gradient steps."""
        return (
            float(self.skin_temp_c),
            float(self.steam_carbon_ratio),
            float(self.flue_gas_temp_c),
            float(self.tube_pressure_mpa),
            float(self.burner_firing_pct),
        )


@dataclass(frozen=True)
class WindowSpec:
    """Inclusive timestamp admission window with bounded late-arrival grace."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 5000

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise ValueError("late_grace_ms must be >= 0")


@dataclass(frozen=True)
class RowMicroBatch:
    """Fixed-width micro-batch chunk containing real and optional padded slots."""

    chunk_index: int
    samples: tuple[TubeSkinSample, ...]
    real_count: int
    padded_count: int


@dataclass(frozen=True)
class IngestionReport:
    """Result of window filtering, canonical sorting, and micro-batch chunking."""

    accepted_samples: tuple[TubeSkinSample, ...]
    chunks: tuple[RowMicroBatch, ...]
    future_rejected: int
    expired_rejected: int
    malformed_rejected: int
    total_input: int


def canonical_sample_key(sample: TubeSkinSample) -> tuple[str, str, int, int, int]:
    """Stable sort key ensuring order invariance across batching topologies."""
    return (
        sample.bank_id,
        sample.row_code,
        int(sample.tube_no),
        int(sample.scan_seq),
        int(sample.ts_ms),
    )


def sample_from_mapping(raw: dict[str, Any]) -> TubeSkinSample:
    """Construct a TubeSkinSample from a JSON-like mapping."""
    return TubeSkinSample(
        bank_id=str(raw["bank_id"]).strip(),
        row_code=str(raw["row_code"]).strip(),
        tube_no=int(raw["tube_no"]),
        scan_seq=int(raw["scan_seq"]),
        ts_ms=int(raw["ts_ms"]),
        skin_temp_c=float(raw["skin_temp_c"]),
        steam_carbon_ratio=float(raw["steam_carbon_ratio"]),
        flue_gas_temp_c=float(raw["flue_gas_temp_c"]),
        tube_pressure_mpa=float(raw["tube_pressure_mpa"]),
        burner_firing_pct=float(raw["burner_firing_pct"]),
        creep_damage_rate=float(raw["creep_damage_rate"]),
        slot_padded=bool(raw.get("slot_padded", False)),
    )


def sample_to_dict(sample: TubeSkinSample) -> dict[str, Any]:
    """Serialize a TubeSkinSample into a plain dictionary."""
    return {
        "bank_id": sample.bank_id,
        "row_code": sample.row_code,
        "tube_no": sample.tube_no,
        "scan_seq": sample.scan_seq,
        "ts_ms": sample.ts_ms,
        "skin_temp_c": sample.skin_temp_c,
        "steam_carbon_ratio": sample.steam_carbon_ratio,
        "flue_gas_temp_c": sample.flue_gas_temp_c,
        "tube_pressure_mpa": sample.tube_pressure_mpa,
        "burner_firing_pct": sample.burner_firing_pct,
        "creep_damage_rate": sample.creep_damage_rate,
        "slot_padded": sample.slot_padded,
    }
