import os
import matplotlib.pyplot as plt

from .config import DATA_PATH
from .data_preparation import load_meps_data, prepare_modeling_data
from .evaluation import (
    make_train_test_split, run_baseline_experiments,
    tune_models, evaluate_tuned_models
)

def main():
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    raw = load_meps_data(DATA_PATH)
    modeling_df, longitudinal_df, adult_df = prepare_modeling_data(raw)
    print("Original sample:", len(raw))
    print("Longitudinal sample:", len(longitudinal_df))
    print("Adult sample:", len(adult_df))
    print("Modeling sample with observed target:", len(modeling_df))

    train_df, test_df, y_train, y_test = make_train_test_split(modeling_df)
    print("Training records:", len(train_df), "| Test records:", len(test_df))

    baseline_df, fitted_baseline = run_baseline_experiments(
        train_df, test_df, y_train, y_test
    )
    baseline_df = baseline_df.sort_values("RMSE").reset_index(drop=True)
    baseline_df.to_csv("results/tables/baseline_model_results.csv", index=False)
    print("\nBaseline results:\n", baseline_df.round(3).to_string(index=False))

    lasso_search, gb_search = tune_models(train_df, y_train)
    print("\nLASSO best parameters:", lasso_search.best_params_)
    print("LASSO cross-validation RMSE:", round(-lasso_search.best_score_, 2))
    print("Gradient Boosting best parameters:", gb_search.best_params_)
    print("Gradient Boosting cross-validation RMSE:", round(-gb_search.best_score_, 2))

    tuned_df, fitted_tuned = evaluate_tuned_models(
        train_df, test_df, y_train, y_test
    )
    tuned_df.to_csv("results/tables/tuned_model_results.csv", index=False)
    print("\nTuned test results:\n", tuned_df.round(3).to_string(index=False))

    group_c = baseline_df[
        baseline_df["Feature Group"] == "C - All Selected Predictors"
    ][["Model", "RMSE"]]
    tuned_for_merge = tuned_df.copy()
    tuned_for_merge["Model"] = tuned_for_merge["Model"].replace({
        "Baseline OLS": "OLS", "Tuned LASSO": "LASSO",
        "Tuned Gradient Boosting": "Gradient Boosting"
    })
    comparison = group_c.merge(
        tuned_for_merge[["Model", "RMSE"]], on="Model",
        suffixes=("_Baseline", "_Tuned")
    )
    comparison.to_csv("results/tables/baseline_vs_tuned_rmse.csv", index=False)

    plot_data = baseline_df.sort_values("RMSE")
    plt.figure(figsize=(12, 6))
    labels = plot_data["Model"] + " - " + plot_data["Feature Group"].str[0]
    plt.bar(labels, plot_data["RMSE"])
    plt.title("Test RMSE Across Models and Feature Groups")
    plt.xlabel("Model and Feature Group")
    plt.ylabel("RMSE ($)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig("results/figures/baseline_test_rmse.png", dpi=200)
    plt.close()
    print("\nCompleted. See results/tables and results/figures.")

if __name__ == "__main__":
    main()
