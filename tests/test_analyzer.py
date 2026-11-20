import pandas as pd
import pytest
from missinglab.core.analyzer import column_missingness, summarize_dataset


def test_summary_mixed_missing_data():
    df = pd.DataFrame({"age": [24.0, None, 31.0], "group": ["A", "B", None]})
    summary = summarize_dataset(df)
    assert (summary.rows, summary.columns, summary.total_cells) == (3, 2, 6)
    assert summary.missing_cells == 2
    assert summary.missing_percent == 33.33
    assert summary.columns_with_missing == 2
    assert summary.to_dict()["rows"] == 3


def test_no_missing_values():
    assert summarize_dataset(pd.DataFrame({"x": [1, 2]})).missing_percent == 0


def test_empty_frame():
    summary = summarize_dataset(pd.DataFrame())
    assert summary.total_cells == summary.missing_cells == 0
    assert column_missingness(pd.DataFrame()).empty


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
