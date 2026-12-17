"""The models, the settings we try for each, and how we pick the best setting.

There are three single models (logistic regression, KNN, a decision tree) and
four ensembles (bagging, random forest, AdaBoost, gradient boosting). Each model
is a Pipeline (preprocessing + model). We fit every setting on
the training set and keep the one with the highest lift in the top 20% of the
validation set, the same score we use to compare models.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config, evaluate
from .features import make_preprocessor

SEED = config.RANDOM_STATE

SPECS = {
    "Logistic Regression": dict(
        kind="single", scale=True,
        estimator=LogisticRegression(max_iter=5000),
        grid={},  # default settings
    ),
    "KNN": dict(
        kind="single", scale=True,
        estimator=KNeighborsClassifier(),
        grid={"n_neighbors": [5, 15, 25, 51, 101, 151]},
    ),
    "Decision Tree": dict(
        kind="single", scale=False,
        estimator=DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        grid={"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [1, 10, 25, 50]},
    ),
    "Bagging": dict(
        kind="ensemble", scale=False,
        estimator=BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                                    n_estimators=200, random_state=SEED, n_jobs=-1),
        grid={"estimator__max_depth": [5, 8, None], "max_samples": [0.5, 0.75, 1.0]},
    ),
    "Random Forest": dict(
        kind="ensemble", scale=False,
        estimator=RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        grid={"max_depth": [6, 10, None], "max_features": ["sqrt", 0.5],
              "min_samples_leaf": [1, 5, 10]},
    ),
    "AdaBoost": dict(
        kind="ensemble", scale=False,
        estimator=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
                                     random_state=SEED),
        grid={"n_estimators": [100, 200], "learning_rate": [0.1, 0.5, 1.0],
              "estimator__max_depth": [1, 2, 3]},
    ),
    "Gradient Boosting": dict(
        kind="ensemble", scale=False,
        estimator=GradientBoostingClassifier(random_state=SEED),
        grid={"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
              "max_depth": [2, 3], "subsample": [0.8, 1.0]},
    ),
}

ENSEMBLES = [name for name, spec in SPECS.items() if spec["kind"] == "ensemble"]


def build_pipeline(name: str, include_page_values: bool = True, params: dict | None = None) -> Pipeline:
    spec = SPECS[name]
    # Step 1 prepares the columns (scaling, one-hot encoding), step 2 is the model itself
    pipe = Pipeline([("prep", make_preprocessor(spec["scale"], include_page_values)),
                     ("model", clone(spec["estimator"]))])
    if params:
        # Settings are passed to the model step, hence the 'model__' prefix
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
    return pipe


def settings(name: str):
    """Every combination of the settings in the model's grid, as a list of dicts."""
    grid = SPECS[name]["grid"]
    return [dict(zip(grid, combo)) for combo in itertools.product(*grid.values())]


def tune(name: str, X_train, y_train, X_val, y_val, include_page_values: bool = True):
    """Fit every setting on the training set and keep the one with the highest
    validation lift in the top 20%. Returns the fitted pipeline, its settings,
    and a table of every setting tried."""
    tried, best = [], None
    # Try every combination of settings in the grid
    for params in settings(name):
        pipe = build_pipeline(name, include_page_values, params).fit(X_train, y_train)
        # Score it on the validation set, never on the test set
        lift = evaluate.lift_at(y_val, pipe.predict_proba(X_val)[:, 1], 0.20)
        tried.append({**params, "val lift@20%": lift})
        if best is None or lift > best[0]:
            best = (lift, params, pipe)
    return {"pipe": best[2], "params": best[1], "tried": tried}


def blend(probabilities: list) -> np.ndarray:
    """Soft vote: the average of several models' predicted probabilities."""
    return np.mean(probabilities, axis=0)


def baseline():
    """Gives every session the training purchase rate as its probability."""
    return DummyClassifier(strategy="prior")


def feature_importance(pipe: Pipeline, columns) -> pd.Series:
    """The fitted tree model's `feature_importances_`, with the one-hot columns of
    each categorical variable added back together so there is one value per
    original column."""
    # Column names after preprocessing, e.g. 'Month_Nov', without the step prefix
    names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    columns = list(columns)
    # Map each one-hot column back to its original column (Month_Nov -> Month);
    # an exact match comes first so that ProductRelated_Duration is not mistaken for ProductRelated
    original = {n: n if n in columns else next((c for c in columns if n.startswith(f"{c}_")), n)
                for n in names}
    return imp.groupby(original).sum().sort_values(ascending=False)
