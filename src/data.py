"""Loading, cleaning and splitting the Online Shoppers Purchasing Intention data."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    """Read the UCI CSV exactly as distributed (12,330 rows, 18 columns)."""
    df = pd.read_csv(path)
    # These two columns are stored as text (TRUE/FALSE); turn them into real True/False values
    for col in ["Weekend", "Revenue"]:
        df[col] = df[col].astype(str).str.upper().map({"TRUE": True, "FALSE": False})
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and add three session-level features.

    Exact duplicates are removed so that an identical row cannot appear in both
    the training and the test set, which would make test scores look better.
    """
    out = df.drop_duplicates().reset_index(drop=True).copy()
    out["TotalPages"] = out[config.PAGE_COUNTS].sum(axis=1)
    out["TotalDuration"] = out[config.DURATIONS].sum(axis=1)
    # Average seconds per page; sessions with zero pages get 0 instead of dividing by zero
    out["AvgTimePerPage"] = (out["TotalDuration"] / out["TotalPages"].where(out["TotalPages"] > 0)).fillna(0.0)
    out["Weekend"] = out["Weekend"].astype(int)
    # Keep the months in calendar order in tables and charts
    out["Month"] = pd.Categorical(out["Month"], categories=config.MONTH_ORDER, ordered=True)
    return out


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def split(df: pd.DataFrame, drop_page_values: bool = False, random_state: int = config.RANDOM_STATE):
    """Three-way stratified split: 60% train, 20% validation, 20% test.

    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    Models are fitted on the training set, tuned, compared and given a cutoff
    on the validation set, and scored once on the test set. `random_state`
    defaults to the project seed (42); other values give a different split.
    """
    X = df.drop(columns=[config.TARGET])
    if drop_page_values:
        X = X.drop(columns=[config.PAGE_VALUES])
    y = df[config.TARGET].astype(int)
    # First set aside 20% as the test set
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state)
    # Then split the remaining 80% into 60% train and 20% validation (0.25 x 80% = 20%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=random_state)
    return X_train, X_val, X_test, y_train, y_val, y_test
