"""Evaluation tools: accuracy, precision and recall at a cutoff,
lift and gains, and a profit curve built from a cost-benefit matrix."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score


def at_cutoff(y_true, proba, cutoff=0.5) -> dict:
    # A session counts as a predicted purchase if its probability is at least the cutoff
    pred = (np.asarray(proba) >= cutoff).astype(int)
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred)}


def _ranked(y_true, proba):
    """True labels sorted from the highest to the lowest predicted probability."""
    # argsort(-proba) orders the sessions from most to least likely to buy
    return np.asarray(y_true)[np.argsort(-np.asarray(proba), kind="stable")]


def lift_at(y_true, proba, pct=0.20) -> float:
    """Purchase rate among the top `pct` of sessions, divided by the overall purchase rate."""
    ranked = _ranked(y_true, proba)
    n_top = int(np.ceil(pct * len(ranked)))
    # Purchase rate in the top group divided by the purchase rate overall
    return ranked[:n_top].mean() / ranked.mean()


def capture_at(y_true, proba, pct=0.20) -> float:
    """Share of all purchases found in the top `pct` of sessions (one point on the gains curve)."""
    ranked = _ranked(y_true, proba)
    n_top = int(np.ceil(pct * len(ranked)))
    # Buyers in the top group divided by all buyers
    return ranked[:n_top].sum() / ranked.sum()


def gains_curve(y_true, proba):
    """x: share of sessions targeted; y: share of all purchases captured."""
    ranked = _ranked(y_true, proba)
    n = np.arange(0, len(ranked) + 1)
    return n / len(ranked), np.concatenate([[0], np.cumsum(ranked)]) / ranked.sum()


def summarize(y_true, proba, cutoff=0.5) -> dict:
    out = at_cutoff(y_true, proba, cutoff)
    out.update({"lift@20%": lift_at(y_true, proba, 0.20), "captured@20%": capture_at(y_true, proba, 0.20)})
    return out


def profit_curve(y_true, proba, benefit_tp, cost_fp):
    """Profit from targeting the top k sessions, for every k (an expected-value
    calculation repeated at every cutoff).

    Cost-benefit matrix: a targeted buyer is worth `benefit_tp`, a targeted
    non-buyer costs `cost_fp`, and sessions that are not targeted are worth 0.
    Returns a DataFrame with the share targeted, the probability cutoff that
    produces it, and the total profit and profit per session.
    """
    proba = np.asarray(proba)
    # Sort sessions from most to least likely to buy
    order = np.argsort(-proba, kind="stable")
    ranked = np.asarray(y_true)[order]
    # Each targeted session adds benefit_tp if it buys and subtracts cost_fp if not
    gains = np.where(ranked == 1, benefit_tp, -cost_fp)
    # Running total: profit from targeting the top 0, 1, 2, ... sessions
    profit = np.concatenate([[0.0], np.cumsum(gains)])
    # The probability of the last session targeted is the cutoff that produces that point
    cutoff = np.concatenate([[1.0], proba[order]])
    n = len(ranked)
    return pd.DataFrame({"share_targeted": np.arange(n + 1) / n, "cutoff": cutoff,
                         "profit": profit, "profit_per_session": profit / n})


def best_point(curve: pd.DataFrame) -> pd.Series:
    return curve.loc[curve["profit"].idxmax()]
