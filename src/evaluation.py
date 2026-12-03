import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline

from .config import FEATURE_GROUPS, FEATURES_C, RANDOM_STATE, TEST_SIZE, TARGET
from .models import create_baseline_models, create_tuned_models
from .preprocessing import create_preprocessor

def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }

def make_train_test_split(modeling_df):
    train_idx, test_idx = train_test_split(
        modeling_df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    train_df, test_df = modeling_df.loc[train_idx], modeling_df.loc[test_idx]
    return train_df, test_df, train_df[TARGET], test_df[TARGET]

def run_baseline_experiments(train_df, test_df, y_train, y_test):
    rows, fitted = [], {}
    for group_name, feature_list in FEATURE_GROUPS.items():
        for model_name, model in create_baseline_models().items():
            pipeline = Pipeline([
                ("preprocessor", create_preprocessor(feature_list)),
                ("model", clone(model))
            ])
            pipeline.fit(train_df[feature_list], y_train)
            pred = pipeline.predict(test_df[feature_list])
            row = {"Feature Group": group_name, "Model": model_name}
            row.update(calculate_metrics(y_test, pred))
            rows.append(row)
            fitted[(group_name, model_name)] = pipeline
    return pd.DataFrame(rows), fitted

def tune_models(train_df, y_train):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    X_train_c = train_df[FEATURES_C]

    lasso_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(FEATURES_C)),
        ("model", __import__("sklearn.linear_model", fromlist=["Lasso"]).Lasso(max_iter=20000))
    ])
    lasso_search = GridSearchCV(
        lasso_pipeline, {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1
    )
    lasso_search.fit(X_train_c, y_train)

    from sklearn.ensemble import GradientBoostingRegressor
    gb_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(FEATURES_C)),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE))
    ])
    gb_grid = {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [1, 2, 3]
    }
    gb_search = GridSearchCV(
        gb_pipeline, gb_grid, scoring="neg_root_mean_squared_error",
        cv=cv, n_jobs=-1
    )
    gb_search.fit(X_train_c, y_train)
    return lasso_search, gb_search

def evaluate_tuned_models(train_df, test_df, y_train, y_test):
    rows, fitted = [], {}
    for name, model in create_tuned_models().items():
        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(FEATURES_C)),
            ("model", clone(model))
        ])
        pipeline.fit(train_df[FEATURES_C], y_train)
        pred = pipeline.predict(test_df[FEATURES_C])
        row = {"Model": name}
        row.update(calculate_metrics(y_test, pred))
        rows.append(row)
        fitted[name] = pipeline
    return pd.DataFrame(rows), fitted
