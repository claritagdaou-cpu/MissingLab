#after defining the function of the test in mcar.py 
#and before applying it to the gui application
# we need to test it to check if it is working correctly
#if it returns a pvalue between 0 and 1
# if it provides correct interpretation based on the pvalue
#if it rejects invalid inputs 
#if it handles errors from the statistical library properly

import pandas as pd
import pytest

from missinglab.core.mcar import run_mcar_test


def test_mcar_test_returns_valid_p_value():
    df = pd.DataFrame({
        "age": [20, 21, None, 23, 24, 25, None, 27, 28, 29],
        "grade": [80, None, 75, 90, 85, None, 88, 92, 79, 95],
        "hours": [2, 3, 4, None, 5, 6, 3, 4, None, 5]
    })

    result = run_mcar_test(df)

    assert 0 <= result["p_value"] <= 1
    assert "interpretation" in result


def test_mcar_test_rejects_dataset_without_missing_values():
    df = pd.DataFrame({
        "age": [20, 21, 22],
        "grade": [80, 90, 85]
    })

    with pytest.raises(ValueError):
        run_mcar_test(df)


def test_mcar_test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        run_mcar_test([1, 2, 3])


def test_mcar_test_rejects_empty_dataset():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        run_mcar_test(df)