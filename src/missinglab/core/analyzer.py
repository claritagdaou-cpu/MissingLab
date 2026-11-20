"""Pure pandas missing-data summary functions (no GUI dependencies)."""

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class DatasetSummary:
    """Basic quality statistics for a loaded tabular dataset."""

    rows: int
    columns: int
    total_cells: int
    missing_cells: int
    missing_percent: float
    columns_with_missing: int

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def summarize_dataset(df: pd.DataFrame) -> DatasetSummary:
    """Compute dataset-level missingness; supports empty DataFrames safely."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    rows, columns = df.shape
    total = rows * columns
    missing = int(df.isna().sum().sum())
    return DatasetSummary(
        rows=rows,
        columns=columns,
        total_cells=total,
        missing_cells=missing,
        missing_percent=round(100 * missing / total, 2) if total else 0.0,
        columns_with_missing=int(df.isna().any(axis=0).sum()),
    )


def column_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing entries per column without changing the source data."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    counts = df.isna().sum(axis=0)
    percent = (counts / len(df) * 100) if len(df) else counts.astype(float)
    return pd.DataFrame({
        "column": [str(name) for name in df.columns],
        "dtype": [str(dtype) for dtype in df.dtypes],
        "missing_count": counts.to_numpy(dtype=int),
        "missing_percent": percent.round(2).to_numpy(dtype=float),
    })
