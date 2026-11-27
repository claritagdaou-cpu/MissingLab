
import pandas as pd
import random
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
def missingness_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return 1 for missing values and 0 for observed values."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    return df.isna().astype(int)

def co_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate how often pairs of columns are missing together."""

    indicators = missingness_indicators(df)

    results = []

    columns = indicators.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            column_1 = columns[i]
            column_2 = columns[j]

            missing_1 = indicators[column_1]
            missing_2 = indicators[column_2]

            both_missing = (
                (missing_1 == 1) & (missing_2 == 1)
            ).sum()

            either_missing = (
                (missing_1 == 1) | (missing_2 == 1)
            ).sum()

            if either_missing == 0:
                similarity = 0.0
            else:
                similarity = both_missing / either_missing

            results.append({
                "column_1": column_1,
                "column_2": column_2,
                "co_missing_count": int(both_missing),
                "jaccard_similarity": float(similarity)
            })

    return pd.DataFrame(results)


def missingness_predictors(df: pd.DataFrame) -> pd.DataFrame:
    """Measure associations between numerical columns and missingness."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    indicators = missingness_indicators(df)

    results = []

    for target in df.columns:

        # Skip columns without missing values
        if indicators[target].sum() == 0:
            continue

        # Skip columns that are entirely missing
        if indicators[target].sum() == len(df):
            continue

        for predictor in df.select_dtypes(include="number").columns:

            # A column cannot predict its own missingness
            if predictor == target:
                continue

            data = pd.DataFrame({
                "predictor": df[predictor],
                "missing": indicators[target]
            }).dropna()

            # Not enough observations
            if len(data) < 2:
                correlation = None

            # No variation in the predictor or indicator
            elif (
                data["predictor"].nunique() < 2
                or data["missing"].nunique() < 2
            ):
                correlation = None

            else:
                correlation = data["predictor"].corr(
                    data["missing"]
                )

            results.append({
                "target_column": target,
                "predictor_column": predictor,
                "correlation": correlation,
                "observations": len(data)
            })

    return pd.DataFrame(results)


def categorical_missingness_predictors(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Measure associations between categorical columns and missingness."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    indicators = missingness_indicators(df)

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns

    results = []

    for target in df.columns:

        # The target must contain both missing and observed values
        if indicators[target].nunique() < 2:
            continue

        for predictor in categorical_columns:

            # A column cannot predict its own missingness
            if predictor == target:
                continue

            data = pd.DataFrame({
                "category": df[predictor],
                "missing": indicators[target]
            }).dropna()

            table = pd.crosstab(
                data["category"],
                data["missing"]
            )

            # We need at least two categories and two missingness groups
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue

            observed = table.to_numpy()
            total = observed.sum()

            row_totals = observed.sum(axis=1)
            column_totals = observed.sum(axis=0)

            expected = (
                row_totals.reshape(-1, 1)
                * column_totals.reshape(1, -1)
                / total
            )

            chi_square = (
                ((observed - expected) ** 2) / expected
            ).sum()

            denominator = total * min(
                table.shape[0] - 1,
                table.shape[1] - 1
            )

            cramers_v = (chi_square / denominator) ** 0.5

            results.append({
                "target_column": target,
                "predictor_column": predictor,
                "cramers_v": float(cramers_v),
                "observations": int(total),
                "minimum_expected_frequency": float(expected.min())
            })

    return pd.DataFrame(results)


def analyze_missingness_patterns(df: pd.DataFrame) -> dict:
    """Combine all missingness pattern analysis results."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    results = {
        "co_missingness": co_missingness(df),
        "numerical_predictors": missingness_predictors(df),
        "categorical_predictors": categorical_missingness_predictors(df)
    }

    return results


def extract_missingness_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Extract distinct missingness patterns and their frequencies."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    indicators = missingness_indicators(df)

    if indicators.empty or len(indicators.columns) == 0:
        return pd.DataFrame(
            columns=list(df.columns) + ["frequency"]
        )

    patterns = (
        indicators
        .value_counts()
        .reset_index(name="frequency")
    )

    return patterns


def simulate_missingness(df, n_rows=None, random_state=42):
    """Simulate missing values using observed pattern frequencies."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if df.empty or len(df.columns) == 0:
        raise ValueError("DataFrame cannot be empty")

    complete_rows = df.loc[df.notna().all(axis=1)]

    if complete_rows.empty:
        raise ValueError("No complete rows available for simulation")

    if n_rows is None:
        n_rows = len(complete_rows)

    if isinstance(n_rows, bool) or not isinstance(n_rows, int):
        raise TypeError("n_rows must be an integer")

    if n_rows <= 0:
        raise ValueError("n_rows must be greater than zero")

    # Extract the original missingness patterns
    # Check whether the dataset contains missing values
    if not df.isna().any().any():
        raise ValueError("no missingness patterns available")

    # Extract the original missingness patterns
    patterns = extract_missingness_patterns(df)

    if patterns.empty:
        raise ValueError("No missingness patterns available")

    # Prepare pattern frequencies
    pattern_records = patterns.drop(
        columns=["frequency"]
    ).to_dict("records")

    weights = patterns["frequency"].tolist()

    # Create reproducible random generators
    rng = random.Random(random_state)

    selected_rows = complete_rows.sample(
        n=n_rows,
        replace=n_rows > len(complete_rows),
        random_state=random_state
    ).copy()

    selected_rows = selected_rows.reset_index(drop=True)

    # Assign patterns according to their original frequencies
    selected_patterns = rng.choices(
        pattern_records,
        weights=weights,
        k=n_rows
    )

    simulated_rows = selected_rows.copy()

    # Apply the selected missingness patterns
    for row_index, pattern in enumerate(selected_patterns):

        for column in df.columns:

            if pattern[column] == 1:
                simulated_rows.iat[
                    row_index,
                    simulated_rows.columns.get_loc(column)
                ] = pd.NA

    return simulated_rows


def compare_missingness_patterns(original_df, simulated_df):
    """Compare missingness patterns in the original and simulated datasets."""

    if not isinstance(original_df, pd.DataFrame):
        raise TypeError("Original data must be a pandas DataFrame")

    if not isinstance(simulated_df, pd.DataFrame):
        raise TypeError("Simulated data must be a pandas DataFrame")

    if list(original_df.columns) != list(simulated_df.columns):
        raise ValueError("Both datasets must have the same columns")

    if original_df.empty or simulated_df.empty:
        raise ValueError("Both datasets must contain rows")

    # 1. Compare overall missingness
    original_overall = original_df.isna().sum().sum() / original_df.size * 100
    simulated_overall = simulated_df.isna().sum().sum() / simulated_df.size * 100

    overall = {
        "original_missing_percent": original_overall,
        "simulated_missing_percent": simulated_overall,
        "difference": abs(original_overall - simulated_overall)
    }

    # 2. Compare missingness in each column
    original_rates = original_df.isna().mean() * 100
    simulated_rates = simulated_df.isna().mean() * 100

    by_column = pd.DataFrame({
        "original_missing_percent": original_rates,
        "simulated_missing_percent": simulated_rates
    })

    by_column["difference"] = (
        by_column["original_missing_percent"]
        - by_column["simulated_missing_percent"]
    ).abs()

    # 3. Compare joint missingness patterns
    original_patterns = extract_missingness_patterns(original_df)
    simulated_patterns = extract_missingness_patterns(simulated_df)

    columns = list(original_df.columns)

    original_patterns["proportion"] = (
        original_patterns["frequency"] / len(original_df)
    )

    simulated_patterns["proportion"] = (
        simulated_patterns["frequency"] / len(simulated_df)
    )

    original_patterns = original_patterns.set_index(columns)["proportion"]
    simulated_patterns = simulated_patterns.set_index(columns)["proportion"]

    patterns = pd.DataFrame({
        "original_proportion": original_patterns,
        "simulated_proportion": simulated_patterns
    }).fillna(0)

    patterns["difference"] = (
        patterns["original_proportion"]
        - patterns["simulated_proportion"]
    ).abs()

    patterns = patterns.reset_index()

    # 4. Compare co-missingness
    original_co = co_missingness(original_df)
    simulated_co = co_missingness(simulated_df)

    co_missing = original_co.merge(
        simulated_co,
        on=["column_1", "column_2"],
        how="outer",
        suffixes=("_original", "_simulated")
    ).fillna(0)

    co_missing["jaccard_difference"] = (
        co_missing["jaccard_similarity_original"]
        - co_missing["jaccard_similarity_simulated"]
    ).abs()

    return {
        "overall": overall,
        "by_column": by_column,
        "patterns": patterns,
        "co_missingness": co_missing
    }

def calculate_mixed_distance(target_row, donor_row, reference_df, predictor_columns):
    """Calculate the distance between two rows with numerical and categorical data."""

    if not isinstance(reference_df, pd.DataFrame):
        raise TypeError("Reference data must be a pandas DataFrame")

    if not isinstance(predictor_columns, (list, tuple)):
        raise TypeError("Predictor columns must be a list or tuple")

    distances = []

    for column in predictor_columns:

        if column not in reference_df.columns:
            raise ValueError(f"Column '{column}' does not exist")

        target_value = target_row[column]
        donor_value = donor_row[column]

        if pd.isna(target_value) or pd.isna(donor_value):
            continue

        if pd.api.types.is_numeric_dtype(reference_df[column]):
            column_min = reference_df[column].min()
            column_max = reference_df[column].max()
            value_range = column_max - column_min

            if value_range == 0:
                distance = 0.0 if target_value == donor_value else 1.0
            else:
                distance = abs(target_value - donor_value) / value_range

        else:
            distance = 0.0 if target_value == donor_value else 1.0

        distances.append(float(distance))

    if len(distances) == 0:
        return None

    return sum(distances) / len(distances)



def simulate_missingness_by_employment(
    df,
    n_rows=None,
    random_state=42
):
    """Simulate missingness using employment-specific pattern frequencies."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if df.empty or len(df.columns) == 0:
        raise ValueError("DataFrame cannot be empty")

    if "employment" not in df.columns:
        raise ValueError("Employment column is required")

    if not df["employment"].notna().any():
        raise ValueError("Employment column contains no observed values")

    if not df.isna().any().any():
        raise ValueError("No missingness patterns available")

    complete_rows = df.dropna()

    if complete_rows.empty:
        raise ValueError("No complete rows available")

    if n_rows is None:
        n_rows = len(complete_rows)

    if isinstance(n_rows, bool) or not isinstance(n_rows, int):
        raise TypeError("n_rows must be an integer")

    if n_rows <= 0:
        raise ValueError("n_rows must be greater than zero")

    rng = random.Random(random_state)

    # Select complete rows to receive simulated missingness
    simulated_rows = complete_rows.sample(
        n=n_rows,
        replace=n_rows > len(complete_rows),
        random_state=random_state
    ).copy()

    simulated_rows = simulated_rows.reset_index(drop=True)

    # Learn missingness patterns separately for each employment category
    employment_patterns = {}

    for employment_status in complete_rows["employment"].unique():

        group = df[df["employment"] == employment_status]

        patterns = extract_missingness_patterns(group)

        if patterns.empty:
            continue

        employment_patterns[employment_status] = patterns

    if not employment_patterns:
        raise ValueError("No usable employment-specific patterns found")

    # Apply patterns according to the employment status of each row
    for row_index, row in simulated_rows.iterrows():

        employment_status = row["employment"]

        if employment_status not in employment_patterns:
            continue

        patterns = employment_patterns[employment_status]

        pattern_records = patterns.drop(
            columns=["frequency"]
        ).to_dict("records")

        weights = patterns["frequency"].tolist()

        selected_pattern = rng.choices(
            pattern_records,
            weights=weights,
            k=1
        )[0]

        for column in df.columns:

            if selected_pattern[column] == 1:
                simulated_rows.at[row_index, column] = pd.NA

    return simulated_rows




def simulate_missingness_conditional(
    df,
    predictor_columns,
    n_rows=None,
    random_state=42,
    n_estimators=200
):
    """
    Simulate missingness using a Random Forest model.

    The model learns the relationship between predictor values
    and observed joint missingness patterns.

    Probability calibration helps preserve the original overall
    frequency of missingness patterns when generating new rows.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if df.empty or len(df.columns) == 0:
        raise ValueError("DataFrame cannot be empty")

    if not df.isna().any().any():
        raise ValueError("No missingness patterns available")

    if not isinstance(predictor_columns, (list, tuple)):
        raise TypeError("Predictor columns must be a list or tuple")

    if len(predictor_columns) == 0:
        raise ValueError("At least one predictor column is required")

    if len(set(predictor_columns)) != len(predictor_columns):
        raise ValueError("Predictor columns must not contain duplicates")

    for column in predictor_columns:
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist")

    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int):
        raise TypeError("n_estimators must be an integer")

    if n_estimators <= 0:
        raise ValueError("n_estimators must be greater than zero")

    complete_rows = df.dropna()

    if complete_rows.empty:
        raise ValueError("No complete rows available for simulation")

    if n_rows is None:
        n_rows = len(complete_rows)

    if isinstance(n_rows, bool) or not isinstance(n_rows, int):
        raise TypeError("n_rows must be an integer")

    if n_rows <= 0:
        raise ValueError("n_rows must be greater than zero")

    # Create a label representing the missingness pattern of each row.
    indicators = missingness_indicators(df)

    pattern_labels = indicators.astype(str).agg(
        "".join,
        axis=1
    )

    # Prepare numerical and categorical predictors.
    numerical_columns = df[predictor_columns].select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = [
        column
        for column in predictor_columns
        if column not in numerical_columns
    ]

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True
            ))
        ])

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessing = ColumnTransformer(
        transformers=transformers
    )

    # Build the Random Forest model.
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        ))
    ])

    # Train using the original observations.
    # Prepare the training data for scikit-learn.
    X_train = df[predictor_columns].copy()

    # Convert pandas missing values into NumPy-compatible NaN values.
    X_train = X_train.astype(object).where(
        pd.notna(X_train),
        np.nan
    )

    y_train = pattern_labels

    model.fit(X_train, y_train)

    # Select complete rows.
    simulated_rows = complete_rows.sample(
        n=n_rows,
        replace=n_rows > len(complete_rows),
        random_state=random_state
    ).copy()

    simulated_rows = simulated_rows.reset_index(drop=True)

    # Predict missingness-pattern probabilities.
    probabilities = model.predict_proba(
        simulated_rows[predictor_columns]
    )

    pattern_classes = model.named_steps[
        "classifier"
    ].classes_

    # Calculate the original frequency of each pattern.
    original_frequencies = (
        pattern_labels.value_counts(normalize=True)
        .reindex(pattern_classes, fill_value=0)
        .to_numpy(dtype=float)
    )

    # Calibrate predicted probabilities to the original frequencies.
    probabilities = probabilities.astype(float)

    probabilities += 1e-12
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    target_frequencies = original_frequencies.copy()

    target_frequencies /= target_frequencies.sum()

    for _ in range(500):

        current_frequencies = probabilities.mean(axis=0)

        probabilities *= (
            target_frequencies
            / np.maximum(current_frequencies, 1e-12)
        )

        probabilities /= probabilities.sum(
            axis=1,
            keepdims=True
        )

        difference = np.max(
            np.abs(
                probabilities.mean(axis=0) - target_frequencies
            )
        )

        if difference < 1e-8:
            break

    # Generate missingness patterns.
    rng = random.Random(random_state)

    simulated_patterns = []

    for row_probabilities in probabilities:

        selected_pattern = rng.choices(
            pattern_classes.tolist(),
            weights=row_probabilities.tolist(),
            k=1
        )[0]

        simulated_patterns.append(selected_pattern)

    # Apply the selected patterns to the complete rows.
    for row_index, pattern in enumerate(simulated_patterns):

        for column_index, column in enumerate(df.columns):

            if pattern[column_index] == "1":
                simulated_rows.at[row_index, column] = pd.NA

    return simulated_rows
