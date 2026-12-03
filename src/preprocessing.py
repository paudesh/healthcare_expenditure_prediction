from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from .config import NUMERIC_FEATURES, CATEGORICAL_FEATURES

def create_preprocessor(feature_list):
    numeric_cols = [col for col in NUMERIC_FEATURES if col in feature_list]
    categorical_cols = [col for col in CATEGORICAL_FEATURES if col in feature_list]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_transformer, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_transformer, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")
