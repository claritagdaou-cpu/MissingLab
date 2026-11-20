"""CSV loader with friendly errors and a non-destructive read policy."""

from pathlib import Path
import pandas as pd


class DatasetLoadError(ValueError):
    """Raised when a source CSV cannot be imported."""


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV, interpreting common blanks as missing values.

    We intentionally do not coerce column types or modify the source file.
    Non-UTF-8 inputs should be re-exported as UTF-8 for this initial release.
    """
    source = Path(path)
    if source.suffix.lower() != ".csv":
        raise DatasetLoadError("Please select a .csv file.")
    if not source.is_file():
        raise DatasetLoadError(f"File not found: {source}")
    try:
        frame = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError as exc:
        raise DatasetLoadError("The file is not UTF-8. Save it as UTF-8 CSV and try again.") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, ValueError) as exc:
        raise DatasetLoadError(f"Unable to read CSV: {exc}") from exc
    if frame.empty or frame.shape[1] == 0:
        raise DatasetLoadError("The CSV contains no data rows. Please choose another file.")
    return frame
