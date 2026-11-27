import pandas as pd
import pytest
from missinglab.io.loader import DatasetLoadError, load_csv

# this creates a temporary CSV containing two students 
# imports it using load_csv
# checks if everything is working 
def test_load_csv_and_missing_values(tmp_path):
    source = tmp_path / "test.csv"
    source.write_text("age,city\n23,Saida\n,Beirut\n", encoding="utf-8")
    frame = load_csv(source)
    assert frame.shape == (2, 2)
    assert pd.isna(frame.loc[1, "age"])

# we want to check here if the loader correctly reads the CSV files 
# preserves their column names
def test_load_utf8_bom(tmp_path):
    source = tmp_path / "bom.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8-sig")
    assert load_csv(source).columns.tolist() == ["a", "b"]

# checking that selecting an excel file raises an error 
# since the current loader only supports CSV
def test_reject_other_extension(tmp_path):
    with pytest.raises(DatasetLoadError, match=".csv"):
        load_csv(tmp_path / "example.xlsx")

#Checks that the loader reports an error when the selected file does not exist.
def test_missing_file(tmp_path):
    with pytest.raises(DatasetLoadError, match="File not found"):
        load_csv(tmp_path / "missing.csv")

# we want here to check if an empty file is handeled and raise the expected error
def test_empty_csv(tmp_path):
    source = tmp_path / "empty.csv"
    source.write_text("", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="Unable to read CSV"):
        load_csv(source)

#checking if the CSV contains column names and no rows are rejected 
def test_headers_only_csv(tmp_path):
    source = tmp_path / "headers.csv"
    source.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="no data rows"):
        load_csv(source)

# checking if the loader raises the appropriate error if a file contains an nvalid data
def test_bad_encoding(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_bytes(b"col\n\xff\n")
    with pytest.raises(DatasetLoadError, match="UTF-8"):
        load_csv(source)
