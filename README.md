# Predicting Future Healthcare Expenditures Using Longitudinal U.S. Healthcare Data

CS655 Machine Learning Final Project.

## Project overview
This project evaluates whether previous healthcare expenditures, demographic characteristics, insurance information, and selected health conditions can predict future healthcare expenditures. It compares Ordinary Least Squares (OLS), LASSO, and Gradient Boosting regression using the MEPS Panel 28 Longitudinal Data File (2023–2024).

**Research question:** To what extent can previous healthcare expenditures, demographic characteristics, and clinical information predict future healthcare expenditures, and how do OLS, LASSO, and Gradient Boosting compare in predictive performance?

## Dataset
The project uses the Medical Expenditure Panel Survey (MEPS) Panel 28 Longitudinal Data File (HC-257), named `h257.dta`.

- Official documentation: https://meps.ahrq.gov/data_stats/download_data/pufs/h257/h257doc.shtml
- Download the public-use file from AHRQ and place `h257.dta` in `data/`.
- The raw data file is not included in this repository.
- MEPS is a public-use household survey, not an insurer's private claims database.

## Repository contents
- `notebooks/machine_learning_final.ipynb`: original submitted notebook, preserved.
- `src/`: modular data preparation, preprocessing, model definitions, evaluation, and run script.
- `data/README.md`: instructions for obtaining the MEPS data.
- `results/`: generated tables and figures.

## Feature groups and target
- **Group A:** 2023 total expenditure (`TOTEXPY1`).
- **Group B:** Group A plus age, sex, race, education, and insurance indicators.
- **Group C:** Group B plus hypertension, coronary heart disease, diabetes, and asthma.
- **Target:** 2024 total expenditure (`TOTEXPY2`).

## Methods
The project selects the longitudinal sample (`YEARIND == 1`) and adults age 18+. Applicable MEPS special response codes (`-1`, `-7`, `-8`, `-15`) are treated as missing values. The data is split 80/20 using `random_state=42`.

Numeric predictors use median imputation and standardization. Categorical predictors use most-frequent imputation and one-hot encoding. Preprocessing is fitted within each pipeline using training data only.

The three baseline models are OLS (`LinearRegression`), LASSO (`alpha=1.0`, `max_iter=10000`), and Gradient Boosting (100 estimators, learning rate 0.05, maximum depth 2). All three models are evaluated across all three feature groups, for nine baseline experiments.

LASSO and Gradient Boosting are tuned on Group C training data using five-fold shuffled K-fold cross-validation (`random_state=42`) and `GridSearchCV`, with negative RMSE as the scoring metric. The held-out test set is reserved for final evaluation. Performance metrics are MAE, RMSE, and R².

## Run the modular analysis
1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Download `h257.dta` and place it in `data/`.
4. From the repository root, run: `python -m src.run_analysis`

Generated tables are saved in `results/tables/`; a baseline RMSE chart is saved in `results/figures/`.

The notebook is preserved as submitted. Its original first data-loading cell expects `h257.dta` in the notebook's current working directory. If running it from this repository, adjust that path to `../data/h257.dta` from the `notebooks/` directory.

## Limitations
MEPS is a survey of the U.S. civilian noninstitutionalized population; survey weights and the complex survey design are not incorporated into the predictive model. Expenditure is highly right-skewed, and very high expenditures remain difficult to predict. The analysis is predictive and does not establish causal relationships.
