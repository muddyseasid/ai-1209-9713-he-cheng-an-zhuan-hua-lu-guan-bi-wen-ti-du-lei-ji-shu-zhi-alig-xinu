"""Public facade for primary reformer row ingestion and window validation."""

from reformer_tube_acc.furnace_row_in.contracts import (
    IngestionReport,
    RowMicroBatch,
    TubeSkinSample,
    WindowSpec,
    canonical_sample_key,
    sample_from_mapping,
    sample_to_dict,
)
from reformer_tube_acc.furnace_row_in.service import FurnaceRowInService

__all__ = [
    "FurnaceRowInService",
    "IngestionReport",
    "RowMicroBatch",
    "TubeSkinSample",
    "WindowSpec",
    "canonical_sample_key",
    "sample_from_mapping",
    "sample_to_dict",
]
