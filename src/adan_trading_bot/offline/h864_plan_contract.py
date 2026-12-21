"""Strict date filtering and fixed geometry for the h864 research dataset."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SPLIT_RANGES = {
    "train": ("2017-01-01", "2022-01-01"),
    "val": ("2022-01-01", "2024-01-01"),
}
TEST_START = pd.Timestamp("2024-01-01")
H864_BARS = 864
H864_SL_ATR_MULT = 1.5
H864_SL_MIN = 0.017
H864_SL_MAX = 0.025
H864_TP_R = 2.0
H864_FEES_R_MAX = 0.30


def read_authorized_parquet(path: str | Path, split: str) -> pd.DataFrame:
    """Read only TRAIN or VAL rows through PyArrow predicate pushdown.

    The source is required to store a timestamp index in pandas parquet
    metadata. There is deliberately no unfiltered pandas fallback.
    """
    if split not in SPLIT_RANGES:
        raise ValueError(f"Unauthorized split: {split}")
    path = Path(path)
    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata.metadata or {}
    pandas_metadata = metadata.get(b"pandas")
    if pandas_metadata is None:
        raise ValueError("Parquet lacks pandas index metadata; refusing unfiltered read")
    index_columns = json.loads(pandas_metadata).get("index_columns", [])
    if len(index_columns) != 1 or not isinstance(index_columns[0], str):
        raise ValueError("Expected one named timestamp index; refusing unfiltered read")
    timestamp_column = index_columns[0]
    if timestamp_column not in parquet.schema_arrow.names:
        raise ValueError("Timestamp index column absent from parquet schema")
    timestamp_type = parquet.schema_arrow.field(timestamp_column).type
    if not pa.types.is_timestamp(timestamp_type):
        raise ValueError("Timestamp index must be Arrow timestamp")

    start, end = (pd.Timestamp(value) for value in SPLIT_RANGES[split])
    if timestamp_type.tz:
        start = start.tz_localize(timestamp_type.tz)
        end = end.tz_localize(timestamp_type.tz)
    table = pq.read_table(
        path,
        filters=[
            (timestamp_column, ">=", start.to_pydatetime()),
            (timestamp_column, "<", end.to_pydatetime()),
        ],
    )
    frame = table.to_pandas()
    if not isinstance(frame.index, pd.DatetimeIndex):
        if timestamp_column not in frame.columns:
            raise ValueError("Filtered parquet did not restore its timestamp index")
        frame = frame.set_index(timestamp_column)
    if frame.empty:
        raise ValueError(f"No authorized rows for {split}")
    if frame.index.min() < start or frame.index.max() >= end:
        raise ValueError(f"PyArrow date predicate failed for {split}")
    if frame.index.max() >= TEST_START:
        raise AssertionError("TEST rows crossed the pre-pandas filter")
    return frame


def source_split_sha256(frame: pd.DataFrame) -> str:
    """Hash only the already-filtered split, never the full source parquet."""
    digest = hashlib.sha256()
    digest.update(json.dumps([str(name) for name in frame.columns]).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def h864_geometry(atr_fraction: float) -> tuple[float, float, int]:
    """Return fixed (SL fraction, TP multiple, horizon) for the h864 task."""
    if not np.isfinite(atr_fraction) or atr_fraction <= 0:
        raise ValueError("ATR fraction must be finite and positive")
    sl_fraction = float(np.clip(
        H864_SL_ATR_MULT * atr_fraction, H864_SL_MIN, H864_SL_MAX
    ))
    return sl_fraction, H864_TP_R, H864_BARS
