from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import GradientBoostingRegressor

def create_baseline_models():
    return {
        "OLS": LinearRegression(),
        "LASSO": Lasso(alpha=1.0, max_iter=10000, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=2, random_state=42
        )
    }

def create_tuned_models():
    return {
        "Baseline OLS": LinearRegression(),
        "Tuned LASSO": Lasso(alpha=100, max_iter=20000),
        "Tuned Gradient Boosting": GradientBoostingRegressor(
            n_estimators=50, learning_rate=0.05, max_depth=2, random_state=42
        )
    }
