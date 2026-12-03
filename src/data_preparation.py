import pandas as pd
from .config import SPECIAL_CODES, TARGET, FEATURES_C

def load_meps_data(path):
    # Keep underlying numeric codes rather than converting Stata labels to categories.
    return pd.read_stata(path, convert_categoricals=False)

def prepare_modeling_data(df):
    required = ["YEARIND", "AGEY1X", TARGET] + FEATURES_C
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required MEPS variables are missing: {missing}")

    longitudinal_df = df[df["YEARIND"] == 1].copy()
    adult_df = longitudinal_df[longitudinal_df["AGEY1X"] >= 18].copy()

    special_variables = [
        "EDUCYR", "HIBPDXY1", "CHDDXY1", "DIABDXY1_M18",
        "ASTHDXY1", "PRVEVY1", "MCREVY1", "MCDEVY1"
    ]
    adult_df.loc[:, special_variables] = adult_df[special_variables].replace(SPECIAL_CODES, float("nan"))

    modeling_df = adult_df[FEATURES_C + [TARGET]].copy()
    modeling_df = modeling_df.dropna(subset=[TARGET])
    return modeling_df, longitudinal_df, adult_df
