
import pandas as pd
import random
import pytest
from missinglab.core.patterns import simulate_missingness_conditional
from missinglab.core.patterns import missingness_indicators
from missinglab.core.patterns import co_missingness
from missinglab.core.patterns import missingness_predictors
from missinglab.core.patterns import analyze_missingness_patterns
from missinglab.core.patterns import (
    categorical_missingness_predictors
)
from missinglab.core.patterns import simulate_missingness
from missinglab.core.patterns import extract_missingness_patterns
from missinglab.core.patterns import compare_missingness_patterns
from missinglab.core.patterns import calculate_mixed_distance
def test_missingness_indicators():
    df = pd.DataFrame({
        "age": [20, None, 25],
        "grade": [80, 90, None]
    })

    result = missingness_indicators(df)

    assert result["age"].tolist() == [0, 1, 0]
    assert result["grade"].tolist() == [0, 0, 1]


def test_co_missingness():

    df = pd.DataFrame({
        "age": [20, None, 22, 21, None],
        "study_hours": [4, 5, None, 3, None],
        "quiz_score": [85, 90, None, 78, 88]
    })

    result = co_missingness(df)

    age_study = result[
        (result["column_1"] == "age") &
        (result["column_2"] == "study_hours")
    ]

    assert age_study.iloc[0]["co_missing_count"] == 1
    assert round(
        age_study.iloc[0]["jaccard_similarity"], 4
    ) == 0.3333

def test_missingness_predictors():

    df = pd.DataFrame({
        "study_hours": [2, 4, 6, 8, 10],
        "quiz_score": [80, None, 70, None, 60],
        "age": [20, 21, 22, 23, 24]
    })

    result = missingness_predictors(df)

    assert not result.empty

    assert "target_column" in result.columns
    assert "predictor_column" in result.columns
    assert "correlation" in result.columns
    assert "observations" in result.columns

    assert "quiz_score" in result["target_column"].values

def test_categorical_missingness_predictors():

    df = pd.DataFrame({
        "major": [
            "DS", "DS", "CS", "CS",
            "Biology", "Biology"
        ],
        "quiz_score": [
            80, None, 75, None, 90, 85
        ],
        "age": [20, 21, 22, 23, 24, 25]
    })

    result = categorical_missingness_predictors(df)

    assert not result.empty

    assert "target_column" in result.columns
    assert "predictor_column" in result.columns
    assert "cramers_v" in result.columns

    assert "quiz_score" in result["target_column"].values
    assert "major" in result["predictor_column"].values

    assert result["cramers_v"].between(0, 1).all()

def test_analyze_missingness_patterns():

    df = pd.DataFrame({
        "age": [20, None, 22, 21, None],
        "study_hours": [4, 5, None, 3, None],
        "major": ["DS", "CS", "DS", "CS", "DS"],
        "quiz_score": [85, 90, None, 78, 88]
    })

    result = analyze_missingness_patterns(df)

    assert "co_missingness" in result
    assert "numerical_predictors" in result
    assert "categorical_predictors" in result

    assert isinstance(result["co_missingness"], pd.DataFrame)
    assert isinstance(result["numerical_predictors"], pd.DataFrame)
    assert isinstance(result["categorical_predictors"], pd.DataFrame)

def test_extract_missingness_patterns():

    df = pd.DataFrame({
        "age": [20, None, 22, None, 24],
        "study_hours": [4, 5, None, 5, 3],
        "quiz_score": [85, None, 70, None, 90]
    })

    result = extract_missingness_patterns(df)

    assert len(result) == 3

    assert "frequency" in result.columns

    assert result["frequency"].sum() == 5

    assert sorted(result["frequency"].tolist()) == [1, 2, 2]


def test_simulate_missingness():

    df = pd.DataFrame({
        "age": [20, None, 22, None, 24],
        "study_hours": [4, 5, None, 5, 3],
        "quiz_score": [85, None, 70, None, 90]
    })

    original = df.copy(deep=True)

    result = simulate_missingness(
        df,
        n_rows=5,
        random_state=42
    )

    assert len(result) == 5

    assert result.isna().any().any()

    assert df.equals(original)

    # Same seed should produce the same result
    second_result = simulate_missingness(
        df,
        n_rows=5,
        random_state=42
    )

    pd.testing.assert_frame_equal(result, second_result)


def test_simulate_missingness_without_complete_rows():

    df = pd.DataFrame({
        "age": [None, 20],
        "grade": [80, None]
    })

    with pytest.raises(ValueError, match="No complete rows"):
        simulate_missingness(df)


def test_simulate_missingness_without_missing_values():

    df = pd.DataFrame({
        "age": [20, 21, 22],
        "grade": [80, 90, 85]
    })

    with pytest.raises(ValueError, match="no missingness patterns"):
        simulate_missingness(df)


def test_simulate_missingness_with_empty_dataframe():

    df = pd.DataFrame()

    with pytest.raises(ValueError, match="cannot be empty"):
        simulate_missingness(df)


def test_simulate_missingness_with_zero_rows():

    df = pd.DataFrame({
        "age": [20, None, 22],
        "grade": [80, 90, None]
    })

    with pytest.raises(ValueError, match="greater than zero"):
        simulate_missingness(df, n_rows=0)


def test_simulate_missingness_with_invalid_rows():

    df = pd.DataFrame({
        "age": [20, None, 22],
        "grade": [80, 90, None]
    })

    with pytest.raises(TypeError, match="must be an integer"):
        simulate_missingness(df, n_rows="five")



def test_compare_missingness_patterns():
    original = pd.DataFrame({
        "age": [20, None, 22, 23],
        "score": [80, None, 90, None],
        "hours": [2, 3, None, 4]
    })

    simulated = pd.DataFrame({
        "age": [20, None, 22, 23],
        "score": [80, None, 90, 85],
        "hours": [2, 3, None, None]
    })

    result = compare_missingness_patterns(original, simulated)

    # Check the returned sections
    assert "overall" in result
    assert "by_column" in result
    assert "patterns" in result
    assert "co_missingness" in result

    # Check overall missingness
    assert result["overall"]["original_missing_percent"] == pytest.approx(33.333333)
    assert result["overall"]["simulated_missing_percent"] == pytest.approx(33.333333)

    # Check column comparison
    assert "age" in result["by_column"].index
    assert "difference" in result["by_column"].columns

    # Check joint patterns
    assert "original_proportion" in result["patterns"].columns
    assert "simulated_proportion" in result["patterns"].columns

    # Check co-missingness comparison
    assert "jaccard_difference" in result["co_missingness"].columns


def test_compare_missingness_patterns_with_different_columns():
    original = pd.DataFrame({"age": [20, None]})
    simulated = pd.DataFrame({"score": [80, None]})

    with pytest.raises(ValueError):
        compare_missingness_patterns(original, simulated)


def test_compare_missingness_patterns_with_empty_data():
    original = pd.DataFrame({"age": []})
    simulated = pd.DataFrame({"age": [20]})

    with pytest.raises(ValueError):
        compare_missingness_patterns(original, simulated)


def test_calculate_mixed_distance():
    reference = pd.DataFrame({
        "age": [20, 30, 40],
        "hours": [2, 4, 6],
        "major": ["Science", "Business", "Science"]
    })

    target = pd.Series({
        "age": 20,
        "hours": 2,
        "major": "Science"
    })

    donor = pd.Series({
        "age": 30,
        "hours": 4,
        "major": "Business"
    })

    distance = calculate_mixed_distance(
        target, donor, reference,
        ["age", "hours", "major"]
    )

    assert distance == pytest.approx(2 / 3)


def test_calculate_mixed_distance_same_rows():
    reference = pd.DataFrame({
        "age": [20, 30],
        "major": ["Science", "Business"]
    })

    row = pd.Series({"age": 20, "major": "Science"})

    distance = calculate_mixed_distance(
        row, row, reference, ["age", "major"]
    )

    assert distance == 0.0


def test_calculate_mixed_distance_with_missing_values():
    reference = pd.DataFrame({
        "age": [20, 30],
        "major": ["Science", "Business"]
    })

    target = pd.Series({"age": 20, "major": None})
    donor = pd.Series({"age": 30, "major": "Business"})

    distance = calculate_mixed_distance(
        target, donor, reference, ["age", "major"]
    )

    assert distance == pytest.approx(1.0)

def test_calculate_mixed_distance_without_comparable_values():
    reference = pd.DataFrame({
        "age": [20, 30],
        "major": ["Science", "Business"]
    })

    target = pd.Series({"age": None, "major": None})
    donor = pd.Series({"age": 30, "major": "Business"})

    distance = calculate_mixed_distance(
        target, donor, reference, ["age", "major"]
    )

    assert distance is None


def test_calculate_mixed_distance_invalid_column():
    reference = pd.DataFrame({"age": [20, 30]})

    target = pd.Series({"age": 20})
    donor = pd.Series({"age": 30})

    with pytest.raises(ValueError):
        calculate_mixed_distance(
            target, donor, reference, ["height"]
        )

def test_simulation_quality():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "hours": [2, 3, 4, 5, 6, 7],
        "grade": [80, 85, 90, 95, 88, 92]
    })

    df.loc[0, "age"] = pd.NA
    df.loc[1, "hours"] = pd.NA
    df.loc[2, ["age", "grade"]] = pd.NA

    simulated = simulate_missingness(
        df,
        n_rows=3,
        random_state=42
    )

    comparison = compare_missingness_patterns(
        df,
        simulated
    )
    print(comparison)
    assert "overall" in comparison
    assert "by_column" in comparison
    assert "patterns" in comparison
    assert "co_missingness" in comparison

    assert 0 <= simulated.isna().mean().mean() <= 1

def create_conditional_test_data():
    """Create a dataset with numerical and categorical predictors."""

    df = pd.DataFrame({
        "age": [
            20, 21, 22, 23, 24, 25, 26, 27,
            28, 29, 30, 31, 32, 33, 34, 35
        ],
        "employment": [
            "Student", "Student", "Employed", "Employed",
            "Student", "Employed", "Student", "Employed",
            "Student", "Employed", "Student", "Employed",
            "Student", "Employed", "Student", "Employed"
        ],
        "education": [
            "Bachelor", "Bachelor", "Master", "Master",
            "Bachelor", "Master", "Bachelor", "Master",
            "Bachelor", "Master", "Bachelor", "Master",
            "Bachelor", "Master", "Bachelor", "Master"
        ],
        "grade": [
            80, 85, 90, 75, 88, 92, 78, 83,
            95, 87, 82, 91, 79, 86, 89, 84
        ]
    })

    # Introduce different missingness patterns.
    df.loc[[0, 4, 8], "grade"] = pd.NA
    df.loc[[1, 5, 9], "age"] = pd.NA
    df.loc[[2, 6, 10], ["age", "grade"]] = pd.NA
    df.loc[[3, 7, 11], "education"] = pd.NA

    return df


def test_simulate_missingness_conditional():
    df = create_conditional_test_data()

    result = simulate_missingness_conditional(
        df,
        predictor_columns=["employment", "education", "age"],
        n_rows=10,
        random_state=42,
        n_estimators=20
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 10
    assert list(result.columns) == list(df.columns)

    # The simulation should generate missing values.
    assert result.isna().any().any()

    # The original dataset must remain unchanged.
    assert df.equals(create_conditional_test_data())


def test_simulate_missingness_conditional_reproducibility():
    df = create_conditional_test_data()

    first_result = simulate_missingness_conditional(
        df,
        predictor_columns=["employment", "age"],
        n_rows=10,
        random_state=42,
        n_estimators=20
    )

    second_result = simulate_missingness_conditional(
        df,
        predictor_columns=["employment", "age"],
        n_rows=10,
        random_state=42,
        n_estimators=20
    )

    pd.testing.assert_frame_equal(first_result, second_result)


def test_simulate_missingness_conditional_without_missing_values():
    df = pd.DataFrame({
        "age": [20, 21, 22],
        "grade": [80, 90, 85]
    })

    with pytest.raises(ValueError, match="No missingness patterns"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age"]
        )


def test_simulate_missingness_conditional_without_complete_rows():
    df = pd.DataFrame({
        "age": [None, 20, None],
        "grade": [80, None, None]
    })

    with pytest.raises(ValueError, match="No complete rows"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age"]
        )


def test_simulate_missingness_conditional_with_empty_dataframe():
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="cannot be empty"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age"]
        )


def test_simulate_missingness_conditional_with_invalid_predictors():
    df = create_conditional_test_data()

    with pytest.raises(TypeError, match="list or tuple"):
        simulate_missingness_conditional(
            df,
            predictor_columns="age"
        )


def test_simulate_missingness_conditional_without_predictors():
    df = create_conditional_test_data()

    with pytest.raises(ValueError, match="At least one predictor"):
        simulate_missingness_conditional(
            df,
            predictor_columns=[]
        )


def test_simulate_missingness_conditional_with_duplicate_predictors():
    df = create_conditional_test_data()

    with pytest.raises(ValueError, match="duplicates"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age", "age"]
        )


def test_simulate_missingness_conditional_with_unknown_predictor():
    df = create_conditional_test_data()

    with pytest.raises(ValueError, match="does not exist"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["height"]
        )


def test_simulate_missingness_conditional_with_invalid_n_rows():
    df = create_conditional_test_data()

    with pytest.raises(TypeError, match="must be an integer"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age"],
            n_rows="ten"
        )


def test_simulate_missingness_conditional_with_zero_rows():
    df = create_conditional_test_data()

    with pytest.raises(ValueError, match="greater than zero"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age"],
            n_rows=0
        )


def test_simulate_missingness_conditional_with_invalid_estimators():
    df = create_conditional_test_data()

    with pytest.raises(TypeError, match="must be an integer"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age"],
            n_estimators="one hundred"
        )


def test_simulate_missingness_conditional_with_zero_estimators():
    df = create_conditional_test_data()

    with pytest.raises(ValueError, match="greater than zero"):
        simulate_missingness_conditional(
            df,
            predictor_columns=["age"],
            n_estimators=0
        )