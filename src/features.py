"""Preprocessing with make_column_transformer.

* Logistic regression and KNN: numeric columns are standardized with StandardScaler.
* Tree models: numeric columns are passed through unchanged (trees do not need scaling).
* All models: Month, VisitorType and the four integer-coded columns are one-hot encoded.
  Codes that never appear in the training data are ignored.
"""
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

ENGINEERED = ["TotalPages", "TotalDuration", "AvgTimePerPage"]


def numeric_columns(include_page_values: bool = True):
    cols = config.PAGE_COUNTS + config.DURATIONS + config.RATES + [config.SPECIAL_DAY] + ENGINEERED + config.BINARY
    if include_page_values:
        cols = cols + [config.PAGE_VALUES]
    return cols


def categorical_columns():
    return config.OTHER_CATEGORIES + config.CODED_CATEGORIES


def make_preprocessor(scale: bool, include_page_values: bool = True):
    numeric_step = StandardScaler() if scale else "passthrough"
    return make_column_transformer(
        (numeric_step, numeric_columns(include_page_values)),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns()),
    )
