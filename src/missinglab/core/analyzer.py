"""missing-data summary functions (no GUI dependencies)."""

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class DatasetSummary:
    """it stores the overall statistics of a dataset"""
    """for example, it stores the nb of rows and cols"""
    """total number of cells, nb and % of missing cells"""
    """nb of cols containing missing values"""
    rows: int
    columns: int
    total_cells: int
    missing_cells: int
    missing_percent: float
    columns_with_missing: int

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    """the previous function to_dict is used only
    to transform the results into a python dictionary"""

def summarize_dataset(df: pd.DataFrame) -> DatasetSummary:
    """Compute dataset-level missingness; supports empty DataFrames safely."""
    """"it calculates the overall missing data statistics """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    rows, columns = df.shape
    total = rows * columns #calculating the total nb of elements 
    missing = int(df.isna().sum().sum()) #counts all missing values in the dataset
    return DatasetSummary(
        rows=rows,
        columns=columns,
        total_cells=total,
        missing_cells=missing,
        missing_percent=round(100 * missing / total, 2) if total else 0.0,
        columns_with_missing=int(df.isna().any(axis=0).sum()),
    )
"""return all these statistics to the GUI"""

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

#TILL NOW: we are calculating the overall missingness, missingness per column
#and displaying the results 

#In the next function we will define, we will check every cell in the dataset
#so it returns true if the missing value is actually missing
#false if the value exists
#this step gives us information about the dataset so we can draw the heatmap


def missingness_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    return df.isna()
