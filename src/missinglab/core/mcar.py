
import pandas as pd
from pyampute.exploration.mcar_statistical_tests import MCARTest

#the purpose of this function is to help users understand whether the missing values
# in their dataset are consistent with being completely random
# so we will check the dataset
#check for missing values
#check data types
#run the test
#interpret the results

import pandas as pd
from pyampute.exploration.mcar_statistical_tests import MCARTest


def run_mcar_test(df: pd.DataFrame) -> dict:
    """Run Little's MCAR test using numerical columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if df.empty:
        raise ValueError("Dataset cannot be empty")

    if not df.isna().any().any():
        raise ValueError("Dataset has no missing values")

    # Select numerical columns only.
    numeric_df = df.select_dtypes(include="number")

    # Remove columns that contain only missing values.
    numeric_df = numeric_df.dropna(axis=1, how="all")

    if numeric_df.empty:
        raise ValueError("No usable numerical columns found")

    if not numeric_df.isna().any().any():
        raise ValueError("No missing values found in numerical columns")

    # Record which columns are included and excluded.
    included_columns = numeric_df.columns.tolist()
    excluded_columns = [
        column for column in df.columns
        if column not in included_columns
    ]

    test = MCARTest(method="little")
    p_value = test.little_mcar_test(numeric_df)

    if pd.isna(p_value):
        raise ValueError("MCAR test could not calculate a valid p-value")

    if not 0 <= p_value <= 1:
        raise ValueError("MCAR test returned an invalid p-value")

    if p_value <= 0.05:
        interpretation = (
            "Reject MCAR: evidence suggests data is not MCAR."
        )
    else:
        interpretation = (
            "Do not reject MCAR: insufficient evidence against MCAR."
        )

    return {
        "p_value": float(p_value),
        "significance_level": 0.05,
        "interpretation": interpretation,
        "included_columns": included_columns,
        "excluded_columns": excluded_columns
    }