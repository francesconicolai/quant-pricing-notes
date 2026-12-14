"""Learn an interpolation correction from other expiries at one quote time.

No time series, saved weights or target-expiry quotes are needed to train.
All folds of a pricing test reuse the same fit. A second, disjoint masking
exercise on the other expiries supplies the training observations.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import gaps
from .learning import _tree
from .market import expiry_pair
from .quotes import sample

CANDIDATES = (
    "cubic",
    "quad4",
    "quad7",
    "quad11",
    "poly7",
    "poly11",
    "iv2",
    "basis_iv",
    "basis_quad4",
    "natural",
    "akima",
    "shape",
    "pool",
)


def offsets(x):
    # A missing candidate contributes zero deviation from log-strike IV.
    return np.nan_to_num(x[list(CANDIDATES)].to_numpy(float)).clip(-4, 4)


def blend(x, label, weight):
    """Fit nonnegative weights. Any remaining share stays on linear IV."""
    features = offsets(x)
    p = features.shape[1]
    w = weight / weight.sum()

    def loss(a):
        diff = features @ a - label
        norm = np.hypot(diff, 0.03)
        return w @ norm + 0.002 * (a @ a), features.T @ (w * diff / norm) + 0.004 * a

    fit = minimize(
        loss,
        np.zeros(p),
        method="SLSQP",
        jac=True,
        constraints={"type": "ineq", "fun": lambda a: 1 - a.sum(), "jac": lambda a: -np.ones(p)},
        bounds=[(0.0, 1.0)] * p,
        options={"ftol": 1e-9, "maxiter": 150},
    )
    if (
        not fit.success
        or not np.isfinite(fit.x).all()
        or fit.x.sum() > 1 + 1e-7
        or fit.x.min() < -1e-7
    ):
        raise ArithmeticError("Could not fit the visible SPX expiries")
    return fit.x


def _base(x, weights):
    # VIX has much smaller cross sections. Use a robust median of five
    # curvature estimates instead of estimating thirteen more coefficients.
    return x["shape"].to_numpy(float) if weights is None else offsets(x) @ weights


@dataclass
class SliceModel:
    expiries: tuple
    rows: int
    weights: np.ndarray | None
    tree: object

    def predict(self, mask):
        x = gaps.features(mask)
        correction = _base(x, self.weights) + self.tree.predict(
            x[self.tree.feature_names_], thread_count=1
        )
        return np.maximum(0, x.linear.to_numpy() + x.norm.to_numpy() * correction)


@dataclass
class Peers:
    date: pd.Timestamp
    pair: tuple
    run: int
    models: dict

    def validate(self, w):
        if self.date != w.date or self.pair != (w.expiry, w.expiry + pd.Timedelta(days=30)):
            raise ValueError("Other-expiry model belongs to a different quote session or pair")
        if any(set(m.expiries).intersection(self.pair) for m in self.models.values()):
            raise ValueError("A requested expiry is in the calibration sample")

    def estimate(self, m):
        asset = "VIX" if m.obs.kind == "V" else "SPX"
        expected = self.pair[0 if asset == "VIX" else 1]
        if (
            asset not in self.models
            or not m.visible.date.eq(self.date).all()
            or not m.visible.ticker.eq(asset).all()
            or not m.visible.exdate.eq(expected).all()
        ):
            raise ValueError("Missing or mismatched same-session estimator")
        return self.models[asset].predict(m)

    def details(self):
        return {
            a: dict(
                rows=q.rows,
                dates=[str(d.date()) for d in q.expiries],
                weights=None
                if q.weights is None
                else dict(zip(CANDIDATES, q.weights.tolist(), strict=True)),
            )
            for a, q in self.models.items()
        }


def _examples(q, run):
    for fold in range(5):
        try:
            if run == 1:
                m = sample(q, fold=fold)
            else:
                targets, wings = gaps.mask(q, fold, run)
                m = sample(q[~q.k.isin(wings)], targets=targets)
        except ValueError as exc:
            if str(exc).startswith(("Too few", "Insufficient", "No bracketed", "Nonpositive")):
                continue
            raise
        keep = m.hidden.scored.to_numpy(bool)
        if keep.any():
            x = gaps.features(m).loc[keep].copy()
            x["label"] = (m.hidden.mid.to_numpy()[keep] - x.linear) / x.norm
            yield x.astype("float32")


def _fit(root, group, target, run):
    # Deterministic selection before looking at spreads or calibration losses.
    ordered = sorted(group.exdate.unique(), key=lambda d: (abs((pd.Timestamp(d) - target).days), d))
    outputs = []
    dates = []
    for expiry in ordered[:4]:
        rows = list(_examples(group[group.exdate == expiry], run))
        if rows:
            outputs.extend(rows)
            dates.append(pd.Timestamp(expiry))
    if len(dates) < 2 or sum(map(len, outputs)) < 24:
        raise ValueError(f"Need two other {root} expiries with at least 24 usable labels in total")
    x = pd.concat(outputs, ignore_index=True)
    y = x.pop("label").to_numpy(float)
    if not np.isfinite(y).all():
        raise ArithmeticError("Unusable peer prices")
    n = x.norm.to_numpy(float)
    weights = np.sqrt(n / np.median(n)).clip(0.4, 3)
    shape = blend(x, y, np.sqrt(n / np.median(n)).clip(0.3, 3.5)) if root == "SPX" else None
    residue = (y - _base(x, shape)).clip(-10, 10)
    if not np.isfinite(residue).all():
        raise ArithmeticError("Nonfinite peer targets")
    tree = _tree()(
        iterations=128,
        depth=5,
        learning_rate=0.06,
        loss_function="MAE",
        l2_leaf_reg=4,
        random_seed=700,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
        border_count=64,
        allow_const_label=True,
    )
    tree.fit(x, residue, sample_weight=weights)
    return SliceModel(tuple(dates), len(x), shape, tree)


def train(day, expiry=None, run=1, assets=("SPX", "VIX")):
    """Exclude both target dates from both markets before any fitted statistic."""
    if run not in (1, 3) or not assets or not set(assets) <= {"SPX", "VIX"}:
        raise ValueError("Choose SPX or VIX and single strikes or runs of three")
    if "minute" in day and day.minute.nunique() != 1:
        raise ValueError("Use a single quote clock")
    pair = expiry_pair(day, expiry)
    visible = day.loc[~day.exdate.isin(pair) & day.dte.between(7, 135)]
    result = {}
    with threadpool_limits(limits=1):
        for a in assets:
            t = pair[0] if a == "VIX" else pair[1]
            result[a] = _fit(a, visible.loc[visible.ticker.eq(a)], t, run)
    return Peers(day.date.iat[0], pair, run, result)
