"""Cross-check the published aggregates without access to individual quotes."""

from pathlib import Path

import numpy as np
import pandas as pd

from .cash import audit_moments, sensitivity
from .evaluation import comparisons

COMPONENTS = "mean_spread mean_fees mean_impact mean_financing mean_reserve".split()
RULES = "full smile matched_smile delta cost_smile historical".split()


def _nonnegative(df, fields, *, whole=False, allow_missing=False):
    arr = df[fields].to_numpy(float)
    if allow_missing:
        arr = arr[~np.isnan(arr)]
    if not np.isfinite(arr).all() or (arr < 0).any() or (whole and (arr % 1 != 0).any()):
        raise ValueError(f"Invalid fields {fields}")


def _keys(df, fields):
    if df.empty or df[fields].isna().any().any() or df.duplicated(fields).any():
        raise ValueError(f"Missing or repeated keys {fields}")


def _check_values(df, groups, fields):
    _nonnegative(df, fields, allow_missing=True)
    counts = df.groupby(groups)[fields].count()
    available = counts.eq(df.groupby(groups).size(), axis=0)
    if not (available | counts.eq(0)).all().all():
        raise ValueError("Unpaired observations within a sample")


QUOTES = ("model", "linear_iv", "rounded_iv", "rounded_cubic")


def _price_ranges(df):
    columns = [c for c in df if c.endswith(("_inside", "_outside", "_p95")) or c == "mean_half"]
    if not columns:
        return
    _check_values(df, ["sample", "asset"], columns)
    for label in QUOTES:
        hit = label + "_inside"
        gap = label + "_outside"
        if hit not in df and gap not in df:
            continue
        if hit not in df or gap not in df or label not in df:
            raise ValueError("Incomplete price diagnostics")
        matched = df[hit].notna()
        if not matched.equals(df[gap].notna()) or df.loc[matched, label].isna().any():
            raise ValueError("Mismatched price diagnostics")
        counts = df.loc[matched, hit] * df.loc[matched, "count"]
        if (
            (df[hit] > 1).any()
            or (df[gap] > df[label] + 1e-8).any()
            or not np.allclose(counts, np.rint(counts), atol=1e-5, rtol=0)
        ):
            raise ValueError("Invalid inside rate or pricing distance")
        if "mean_half" in df and (df[label] > df["mean_half"] + df[gap] + 1e-8).any():
            raise ValueError("Average premium error exceeds distance plus half-spread")


def price_diagnostics(df):
    """Per-date averages. Inside is a fraction and outside is in index points."""
    rows = []
    for (sample, asset), g in df.groupby(["sample", "asset"]):
        for label in QUOTES:
            key = label + "_inside"
            if key not in g or g[key].isna().all():
                continue
            row = dict(
                sample=sample,
                asset=asset,
                model=label,
                dates=len(g),
                inside=g[key].mean(),
                distance=g[label + "_outside"].mean(),
                mae=g[label].mean(),
            )
            for column, name in ((label + "_p95", "mean_daily_p95"), ("mean_half", "mean_half")):
                if column in g and g[column].notna().all():
                    row[name] = g[column].mean()
            rows.append(row)
    return rows


def _same_cases(df):
    """The two estimators may differ. All common controls must match day by day."""
    history = df[df["sample"].str.startswith("history_")].copy()
    if history.empty:
        return
    if "same_close" not in df or not df["same_close"].notna().equals(
        df["sample"].str.startswith("history_")
    ):
        raise ValueError("Missing or unexpected alternate estimate")
    keys = ["sample", "date", "asset"]
    history["sample"] = history["sample"].str.replace(r"^history_", "peers_", regex=True)
    a = history.set_index(keys).sort_index()
    b = df[df["sample"].isin(set(history["sample"]))].set_index(keys).sort_index()
    fields = [
        f
        for f in df
        if f in ["count", "mean_half", "quadratic_iv", "pchip_iv", "limited_iv"]
        or f.startswith(("linear_iv", "rounded_iv", "rounded_cubic"))
    ]
    if (
        not a.index.equals(b.index)
        or not np.allclose(a.same_close, b.model, rtol=2.0e-8, atol=1.0e-9)
        or not np.allclose(a[fields], b[fields], rtol=2.0e-8, atol=1.0e-9)
    ):
        raise ValueError("The history and same-close estimates have different controls")


def audit(pricing, hedge, execution, coverage):
    """Reconcile paired values, dates, charges, lot counts and scheduled starts.

    This tests accounting consistency. Only the original tapes can check
    contract selection, historical executions and individual model fits.
    """
    _keys(pricing, ["sample", "date", "asset"])
    _keys(hedge, ["sample", "date"])
    _keys(execution, ["sample", "model"])
    _keys(coverage, ["sample"])
    _nonnegative(pricing, ["count"], whole=True)
    if (
        (pricing["count"] < 1).any()
        or set(pricing.asset) != {"SPX", "VIX"}
        or not (pricing.groupby(["sample", "date"]).size() == 2).all()
    ):
        raise ValueError("Expected both markets at each pricing date")
    _nonnegative(pricing, ["model", "linear_iv"])
    optional = [
        x
        for x in ("pchip_iv", "quadratic_iv", "rounded_cubic", "same_close", "raw", "standalone")
        if x in pricing
    ]
    _check_values(pricing, ["sample", "asset"], ["limited_iv", "rounded_iv", *optional])
    _price_ranges(pricing)
    _same_cases(pricing)
    _nonnegative(hedge, ["full", "smile", "matched_smile"])
    _check_values(hedge, ["sample"], RULES)

    long = hedge.melt(
        id_vars=["date", "sample"], value_vars=RULES, var_name="model", value_name="error"
    ).dropna()
    observed = (
        long.assign(square=long.error**2)
        .groupby(["sample", "model"], as_index=False)
        .agg(count=("date", "size"), ms=("square", "mean"), worst=("error", "max"))
    )
    match = execution.merge(observed, on=["sample", "model"], how="outer", validate="1:1")
    if not match.dates.eq(match["count"]).all() or not np.allclose(
        match.rms, np.sqrt(match.ms), rtol=2e-8, atol=1e-8
    ):
        raise ValueError("Inconsistent paired RMS or book count")
    _nonnegative(match, ["largest_loss", "rms", "mean_cost", *COMPONENTS])
    if (match.largest_loss > match.worst + 1.0e-5).any() or (
        match["tail"] > match.largest_loss + 1.0e-5
    ).any():
        raise ValueError("Reported loss exceeds the feasible maximum")
    if not np.allclose(match.mean_cost, match[COMPONENTS].sum(axis=1), rtol=2.0e-8, atol=1.0e-8):
        raise ValueError("Trading costs do not reconcile")
    lots = "requested missed open_lots cover_lots contingent_lots mark_only_books mark_only_observations".split()
    _nonnegative(match, lots, whole=True, allow_missing=True)
    if (
        (match.requested.isna() != match.missed.isna()).any()
        or (match.missed > match.requested).any()
        or (match.contingent_lots + match.cover_lots > match.requested - match.missed).any()
        or (match.mark_only_books > match.dates).any()
        or (match.mark_only_books > match.mark_only_observations).any()
    ):
        raise ValueError("Inconsistent fills or mark-only counts")
    audit_moments(execution)
    _nonnegative(coverage, ["scheduled", "complete", "missing", "failed"], whole=True)
    known = hedge.groupby("sample").size()
    scheduled = set(
        x
        for x in known.index
        if x.startswith(
            (
                "portable_",
                "protected_",
                "complete_",
                "impact_",
                "reference_",
                "original_",
                "diversified_",
            )
        )
    )
    if (
        set(coverage["sample"]) != scheduled
        or not (coverage.scheduled == coverage.complete + coverage.failed + coverage.missing).all()
        or not coverage["sample"].map(known).eq(coverage.complete).all()
    ):
        raise ValueError("Scheduled starts do not reconcile")
    return dict(
        price_rows=len(pricing),
        hedge_rows=len(hedge),
        executions=len(execution),
        schedules=len(coverage),
    )


def _others(x):
    """Sum over every other date. Avoid cancelling a single extreme loss."""
    return np.r_[0.0, np.cumsum(x[:-1])] + np.r_[np.cumsum(x[:0:-1])[::-1], 0.0]


def influence(frame, scores, *, hedge=False):
    """Delete each whole date in turn with all controls paired.

    Diagnose concentration in the headline metric. The minimum and maximum
    over these deletions are sensitivity checks, not confidence limits.
    """
    power = 2 if hedge else 1
    candidate = "full" if hedge else "model"
    keys = ["sample"] if hedge else ["sample", "asset"]
    groups = {k: g.sort_values("date") for k, g in frame.groupby(keys)}
    out = []
    for score in scores:
        key = tuple(score[k] for k in keys)
        g = groups[key]
        if len(g) < 2:
            continue
        control = score["control"]
        x, y = (np.abs(g[k].to_numpy(float)) ** power for k in [candidate, control])
        i, j = int(x.argmax()), int(y.argmax())
        a, b = ((_others(z) / (len(g) - 1)) ** (1 / power) for z in (x, y))
        valid = b > 0
        gain = np.full(len(g), np.nan)
        gain[valid] = 100 * (1 - a[valid] / b[valid])

        def date(index):
            return pd.Timestamp(g.date.iloc[index]).date().isoformat()

        out.append(
            dict(
                **dict(zip(keys, key, strict=True)),
                control=control,
                n=len(g),
                largest_date=date(i),
                largest_share=float(x[i] / x.sum()) if x.sum() else None,
                control_date=date(j),
                control_share=float(y[j] / y.sum()) if y.sum() else None,
                model_without=float(a[i]),
                baseline_without=float(b[i]),
                gain_without=float(gain[i]) if valid[i] else None,
                min_gain=float(np.nanmin(gain)) if valid.any() else None,
                min_date=date(int(np.nanargmin(gain))) if valid.any() else None,
                max_gain=float(np.nanmax(gain)) if valid.any() else None,
                max_date=date(int(np.nanargmax(gain))) if valid.any() else None,
                undefined=int((~valid).sum()),
            )
        )
    return out


def check(directory, block=10, samples=None, *, with_influence=False, cost_scales=None):
    """Always validate the full package before filtering the displayed scores."""
    directory = Path(directory)
    p, h, e, c = [
        pd.read_csv(directory / (name + ".csv"))
        for name in ("pricing_errors", "hedge_errors", "execution_summary", "coverage")
    ]
    for df in (p, h):
        df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d")
    report = {"audit": audit(p, h, e, c)}
    if samples:
        missing = set(samples) - set(p["sample"]) - set(h["sample"])
        if missing:
            raise ValueError(f"Unknown samples {sorted(missing)}")
        p, h, e, c = [df[df["sample"].isin(samples)] for df in (p, h, e, c)]
    for name, df in [("pricing", p), ("hedge", h)]:
        if not df.empty:
            scores = comparisons(df, name == "hedge", block).to_dict("records")
            report[name + "_scores"] = scores
            if with_influence:
                report[name + "_influence"] = influence(df, scores, hedge=name == "hedge")
    if not p.empty:
        report["quote_bands"] = price_diagnostics(p)
    if not e.empty:
        report["execution"] = e.to_dict("records")
        report["coverage"] = c.to_dict("records")
        if cost_scales is not None:
            report.update(sensitivity(e, cost_scales))
    elif cost_scales is not None:
        raise ValueError("Select at least one hedge experiment for the cost analysis")
    return report
