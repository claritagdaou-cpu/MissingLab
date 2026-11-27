"""CSV loader with friendly errors and a non-destructive read policy."""

from pathlib import Path 
#the previous line helps pyhton work with file paths
import pandas as pd
#this one is used for dataframes

class DatasetLoadError(ValueError):
    """instead of allowing the application to continue with
    #an unsupported file 
    #we want it to raise an error"""

def load_csv(path: str | Path) -> pd.DataFrame:
    """this function actually takes a file path and returns 
    the dataset as a pandas dataframe"""
    """it receives the paths through the app"""
    source = Path(path)
    if source.suffix.lower() != ".csv":
        raise DatasetLoadError("Please select a .csv file.")
    """then we want to check the extension
    we want to ensure first it is an excel file"""
    if not source.is_file():
        raise DatasetLoadError(f"File not found: {source}")
    """checking whether the file exists"""
    try:
        frame = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
        """ if it's a csv file read it """
        """handling the encoding problem"""
    except UnicodeDecodeError as exc:
        raise DatasetLoadError("The file is not UTF-8. Save it as UTF-8 CSV and try again.") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, ValueError) as exc:
        raise DatasetLoadError(f"Unable to read CSV: {exc}") from exc
    """check whether the dataset have data or no"""
    if frame.empty or frame.shape[1] == 0:
        raise DatasetLoadError("The CSV contains no data rows. Please choose another file.")
    return frame
"""finally returning the dataset"""
