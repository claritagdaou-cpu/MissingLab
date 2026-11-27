
import numpy as np
import pandas as pd

from missinglab.core.patterns import (
    simulate_missingness,
    simulate_missingness_by_employment,
    simulate_missingness_conditional,
    compare_missingness_patterns,
    categorical_missingness_predictors
)


# ==================================================
# 1. CREATE A COMPLETE DATASET
# ==================================================

def create_dataset(seed=42, n_rows=1000):

    rng = np.random.default_rng(seed)

    return pd.DataFrame({
        "age": rng.integers(18, 65, n_rows),
        "income": rng.integers(1000, 10000, n_rows),
        "study_hours": rng.uniform(1, 40, n_rows),
        "education": rng.choice(
            ["High School", "Bachelor", "Master"],
            n_rows
        ),
        "employment": rng.choice(
            ["Student", "Employed", "Unemployed"],
            n_rows
        )
    })


# ==================================================
# 2. CREATE THREE MISSINGNESS SCENARIOS
# ==================================================

def create_scenarios(complete_df, seed=42):

    rng = np.random.default_rng(seed)

    # MCAR: missingness is randomly assigned
    mcar_df = complete_df.copy()

    for column in ["age", "income", "study_hours", "education"]:
        mask = rng.random(len(mcar_df)) < 0.10
        mcar_df.loc[mask, column] = np.nan

    # MAR: missingness depends on employment
    mar_df = complete_df.copy()

    mar_df.loc[
        (mar_df["employment"] == "Employed")
        & (rng.random(len(mar_df)) < 0.30),
        "income"
    ] = np.nan

    mar_df.loc[
        (mar_df["employment"] == "Student")
        & (rng.random(len(mar_df)) < 0.30),
        "study_hours"
    ] = np.nan

    # Mixed: some columns MCAR, others MAR
    mixed_df = complete_df.copy()

    mixed_df.loc[
        rng.random(len(mixed_df)) < 0.10,
        "age"
    ] = np.nan

    mixed_df.loc[
        rng.random(len(mixed_df)) < 0.10,
        "education"
    ] = np.nan

    mixed_df.loc[
        (mixed_df["employment"] == "Employed")
        & (rng.random(len(mixed_df)) < 0.30),
        "income"
    ] = np.nan

    mixed_df.loc[
        (mixed_df["employment"] == "Student")
        & (rng.random(len(mixed_df)) < 0.30),
        "study_hours"
    ] = np.nan

    return {
        "MCAR": mcar_df,
        "MAR": mar_df,
        "Mixed": mixed_df
    }


# ==================================================
# 3. CALCULATE ASSOCIATION DIFFERENCES
# ==================================================

def get_association_difference(original_df, simulated_df):

    original_results = categorical_missingness_predictors(
        original_df
    )

    simulated_results = categorical_missingness_predictors(
        simulated_df
    )

    comparisons = []

    for target in ["income", "study_hours"]:

        original_value = original_results[
            (original_results["target_column"] == target)
            & (
                original_results["predictor_column"]
                == "employment"
            )
        ]["cramers_v"]

        simulated_value = simulated_results[
            (simulated_results["target_column"] == target)
            & (
                simulated_results["predictor_column"]
                == "employment"
            )
        ]["cramers_v"]

        if not original_value.empty and not simulated_value.empty:

            comparisons.append(
                abs(
                    original_value.iloc[0]
                    - simulated_value.iloc[0]
                )
            )

    if not comparisons:
        return np.nan

    return float(np.mean(comparisons))


# ==================================================
# 4. RUN ONE SIMULATION METHOD
# ==================================================

def evaluate_method(original_df, simulated_df, method_name, scenario):

    comparison = compare_missingness_patterns(
        original_df,
        simulated_df
    )

    return {
        "scenario": scenario,
        "method": method_name,
        "original_missing_percent": (
            comparison["overall"]["original_missing_percent"]
        ),
        "simulated_missing_percent": (
            comparison["overall"]["simulated_missing_percent"]
        ),
        "overall_difference": (
            comparison["overall"]["difference"]
        ),
        "average_column_difference": (
            comparison["by_column"]["difference"].mean()
        ),
        "average_pattern_difference": (
            comparison["patterns"]["difference"].mean()
        ),
        "employment_association_difference": (
            get_association_difference(
                original_df,
                simulated_df
            )
        )
    }


# ==================================================
# 5. RUN THE COMPLETE VALIDATION
# ==================================================

complete_df = create_dataset()

scenarios = create_scenarios(complete_df)

random_seeds = [0, 42, 123, 2026, 999]

all_results = []

for scenario_name, original_df in scenarios.items():

    print("\n" + "=" * 60)
    print("SCENARIO:", scenario_name)
    print("=" * 60)

    print("\nOriginal missing values:")
    print(original_df.isna().sum())

    # Run repeated experiments
    for seed in random_seeds:

        # Method 1: Baseline
        baseline_df = simulate_missingness(
            original_df,
            n_rows=1000,
            random_state=seed
        )

        all_results.append(
            evaluate_method(
                original_df,
                baseline_df,
                "Baseline",
                scenario_name
            )
        )

        # Method 2: Employment-based
        employment_df = simulate_missingness_by_employment(
            original_df,
            n_rows=1000,
            random_state=seed
        )

        all_results.append(
            evaluate_method(
                original_df,
                employment_df,
                "Employment-based",
                scenario_name
            )
        )

        # Method 3: Random Forest with one predictor
        forest_one_df = simulate_missingness_conditional(
            original_df,
            predictor_columns=["employment"],
            n_rows=1000,
            random_state=seed
        )

        all_results.append(
            evaluate_method(
                original_df,
                forest_one_df,
                "Random Forest - Employment",
                scenario_name
            )
        )

        # Method 4: Random Forest with multiple predictors
        forest_multi_df = simulate_missingness_conditional(
            original_df,
            predictor_columns=[
                "employment",
                "education",
                "age"
            ],
            n_rows=1000,
            random_state=seed
        )

        all_results.append(
            evaluate_method(
                original_df,
                forest_multi_df,
                "Random Forest - Multiple Predictors",
                scenario_name
            )
        )


# ==================================================
# 6. DISPLAY ALL RESULTS
# ==================================================

results_df = pd.DataFrame(all_results)

print("\n\nCOMPLETE VALIDATION RESULTS")
print(results_df.round(4).to_string(index=False))


# ==================================================
# 7. SUMMARIZE RESULTS BY SCENARIO AND METHOD
# ==================================================

summary_df = (
    results_df.groupby(["scenario", "method"])
    .agg({
        "overall_difference": ["mean", "std"],
        "average_column_difference": "mean",
        "average_pattern_difference": "mean",
        "employment_association_difference": "mean"
    })
)

print("\n\nVALIDATION SUMMARY")
print(summary_df.round(4).to_string())


# ==================================================
# 8. EXPORT RESULTS
# ==================================================

results_df.to_csv(
    "simulation_validation_results.csv",
    index=False
)

summary_df.to_csv(
    "simulation_validation_summary.csv"
)

print("\nResults saved successfully:")
print("- simulation_validation_results.csv")
print("- simulation_validation_summary.csv")
