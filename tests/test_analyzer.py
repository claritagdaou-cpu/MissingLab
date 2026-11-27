import pandas as pd
import pytest
from missinglab.core.analyzer import (
    column_missingness,
    summarize_dataset,
    missingness_matrix
)
#the goal of the following functions is to make sure the application
# will behave correctly in normal situations and unusual situations
#if the fille has missing values, we need accurate statistics
#if it has no missing values
#if it is empty
#if the input is invalid...
# we want to check if summarize_dataset() will correct;y calculates the 
#missing data statistics when a dataset contains both numbers, text and missing values
def test_summary_mixed_missing_data():
    df = pd.DataFrame({"age": [24.0, None, 31.0], "group": ["A", "B", None]})
    summary = summarize_dataset(df)
    assert (summary.rows, summary.columns, summary.total_cells) == (3, 2, 6)
    assert summary.missing_cells == 2
    assert summary.missing_percent == 33.33
    assert summary.columns_with_missing == 2
    assert summary.to_dict()["rows"] == 3

# checks that a complete dataset has a missing percentage of 0%
def test_no_missing_values():
    assert summarize_dataset(pd.DataFrame({"x": [1, 2]})).missing_percent == 0

#checks if the functions handles empty df without crashing
def test_empty_frame():
    summary = summarize_dataset(pd.DataFrame())
    assert summary.total_cells == summary.missing_cells == 0
    assert column_missingness(pd.DataFrame()).empty

#Checks that when a dataset has columns but no observations, 
#the function returns 0% missingness for each column instead of 
# dividing by zero.
def test_empty_rows_with_columns():
    table = column_missingness(pd.DataFrame(columns=["a", "b"]))
    assert table["missing_percent"].tolist() == [0.0, 0.0]


def test_column_summary():
    df = pd.DataFrame({"a": [1, None, None, 4], "b": ["x", "y", "z", "w"]})
    result = column_missingness(df)
    assert result["missing_count"].tolist() == [2, 0]
    assert result["missing_percent"].tolist() == [50.0, 0.0]
    assert result["column"].tolist() == ["a", "b"]


@pytest.mark.parametrize("func", [summarize_dataset, column_missingness])
def test_invalid_input(func):
    with pytest.raises(TypeError):
        func([1, 2, 3])

#now we need to test the function missingness_matrix we already defined in analyzer.py

def test_missingness_matrix():
    df = pd.DataFrame({
        "age": [20, None, 25],
        "grade": [80, 90, None]
    })

    result = missingness_matrix(df)

    assert result["age"].tolist() == [False, True, False]
    assert result["grade"].tolist() == [False, False, True]
