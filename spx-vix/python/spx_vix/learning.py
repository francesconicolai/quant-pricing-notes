"""Optional strike correction. Fit only on earlier complete sessions.

Keep the point estimator separate from the joint probability calibration.
This makes comparisons against tick-rounded IV use the same projection.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import gaps
from .market import session
from .quotes import sample

ROOTS = ("SPX", "VIX")
LAYER_SIZES = {"SPX": ((6, 720), (6, 610)), "VIX": ((6, 500), (5, 480))}


def _tree():
    try:
        from catboost import CatBoostRegressor
    except ImportError as e:
        raise ImportError("Install spx-vix[learn] to train or load price corrections") from e
    return CatBoostRegressor


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Models:
    through: pd.Timestamp
    blocks: bool
    trees: dict
    examples: dict

    def estimate(self, m):
        if not len(m.request.k):
            return np.empty(0)
        if self.through >= m.visible.date.iat[0]:
            raise ValueError("Training dates overlap pricing")
        asset = "VIX" if m.obs.kind == "V" else "SPX"
        x = gaps.features(m) if self.blocks else m.x
        predictions = []
        for j, tree in enumerate(self.trees[asset]):
            errors = tree.predict(x[tree.feature_names_], thread_count=1)
            if self.blocks:
                errors = j * x["shape"].to_numpy() + x.scale.to_numpy() * errors
            predictions.append(errors)
        shift = np.average(predictions, axis=0, weights=gaps.MIX if self.blocks else None)
        return np.maximum(0.0, x.linear.to_numpy() + x.norm.to_numpy() * shift)

    def save(self, directory):
        folder = Path(directory)
        folder.mkdir(exist_ok=False, parents=True)
        hashes = {}
        for root in ROOTS:
            for j, tree in enumerate(self.trees[root]):
                target = folder / f"{root}_{j}.cbm"
                tree.save_model(str(target))
                hashes[target.name] = _digest(target)
        meta = dict(
            through=str(self.through.date()),
            blocks=self.blocks,
            examples=self.examples,
            sha256=hashes,
        )
        (folder / "models.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory):
        """Read trusted local CatBoost weights and check for accidental changes."""
        folder = Path(directory)
        data = json.loads((folder / "models.json").read_text(encoding="utf-8"))
        if type(data["blocks"]) is not bool:
            raise ValueError("Unknown correction type")
        trees = {k: [] for k in ROOTS}
        for asset in ROOTS:
            for i in range(2 if data["blocks"] else 1):
                p = folder / f"{asset}_{i}.cbm"
                if _digest(p) != data["sha256"][p.name]:
                    raise ValueError(f"Altered model {p.name}")
                trees[asset].append(_tree()().load_model(str(p)))
        return cls(session(data["through"]), data["blocks"], trees, data["examples"])


def _rows(panel, asset, blocks):
    data = panel.loc[panel.ticker.eq(asset)]
    lo, hi = (
        (7, 105 if blocks else 65)
        if asset == "VIX"
        else (37 if blocks else 35, 135 if blocks else 96)
    )
    runs = (
        [(3, 0), (3, 2), (5, 4)] if blocks else [(1, i) for i in range(5 if asset == "VIX" else 2)]
    )
    for (d, _), q in data[data.dte.between(lo, hi)].groupby(["date", "exdate"]):
        for length, fold in runs:
            try:
                if blocks:
                    targets, wings = gaps.mask(q, fold, length)
                    m = sample(q[~q.k.isin(wings)], targets=targets)
                else:
                    m = sample(q, fold=fold)
            except ValueError as exc:
                if str(exc).startswith(("Too few", "Insufficient", "No bracketed", "Nonpositive")):
                    continue
                raise
            keep = m.hidden.scored.to_numpy(bool)
            if not keep.any():
                continue
            x = (gaps.features(m) if blocks else m.x).loc[keep].copy()
            x["label"] = (m.hidden.mid.to_numpy()[keep] - x.linear) / x.norm
            if not np.isfinite(x.label).all():
                raise ArithmeticError("Invalid quote label")
            yield x.astype("float32").assign(date=d)


def train(panel, through, blocks=False, iterations=None, threads=2):
    """Train either the ordinary estimator or the two estimators for missing runs."""
    through = session(through)
    if iterations is not None and (not isinstance(iterations, int) or not 1 <= iterations <= 5000):
        raise ValueError("Iterations must be in [1,5000]")
    train_days = panel[panel.date <= through]
    trees = {k: [] for k in ROOTS}
    sizes = {}
    for asset in ROOTS:
        batches = list(_rows(train_days, asset, blocks))
        if not batches or sum(map(len, batches)) < 20:
            raise ValueError(f"Need more eligible training quotes for {asset}")
        records = pd.concat(batches, ignore_index=True)
        dates = records.pop("date")
        target = records.pop("label")
        if dates.max() > through:
            raise ArithmeticError("Training cutoff breached")
        sizes[asset] = len(records)
        x = records
        shapes = LAYER_SIZES[asset] if blocks else ((6, 820),)
        for j, (depth, n) in enumerate(shapes):
            if blocks:
                y = ((target - j * x["shape"]) / x.scale).clip(-20, 20)
                weight = (
                    (x.norm / x.norm.median()).pow(0.6).clip(0.35, 4)
                    * x.scale
                    * np.where(dates.dt.year >= through.year - 2, 1.4, 1.0)
                )
            else:
                y = target.clip(-10, 10)
                weight = np.sqrt(x.norm.to_numpy() / x.norm.median()).clip(0.4, 3)
                weight *= np.where(dates.dt.year >= through.year - 2, 1.45, 1.0)
            tree = _tree()(
                iterations=n if iterations is None else iterations,
                depth=depth,
                learning_rate=0.065,
                loss_function="MAE",
                l2_leaf_reg=5 if blocks else 4,
                random_seed=700 + j if blocks else 7307,
                thread_count=threads,
                allow_writing_files=False,
                verbose=False,
            )
            trees[asset].append(tree.fit(x, y, sample_weight=weight))
    return Models(through, blocks, trees, sizes)
