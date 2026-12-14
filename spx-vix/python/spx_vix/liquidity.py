"""Post-fit capacity checks for masked quotes. Never used to form a prediction."""

import numpy as np
import pandas as pd

KEYS = ["date", "ticker", "exdate", "k", "cp"]


class Turnover:
    """Reported daily volume of each exact contract. Missing history counts as zero."""

    def __init__(self, volume, calendar):
        self.dates = pd.DatetimeIndex(calendar)
        if self.dates.hasnans or not self.dates.is_monotonic_increasing or not self.dates.is_unique:
            raise ValueError("Expected an ordered trading calendar")
        qty = volume["volume"].to_numpy(float)
        if (
            volume[KEYS].isna().any().any()
            or not volume.cp.isin(("C", "P")).all()
            or not np.isfinite(qty).all()
            or (qty < 0).any()
            or (qty % 1 != 0).any()
            or not volume.date.isin(self.dates).all()
        ):
            raise ValueError("Need whole volumes for valid dated contracts")
        self.volume = volume.set_index(KEYS, verify_integrity=True).volume.sort_index()

    @classmethod
    def from_panel(cls, panel):
        daily = panel[panel.ticker.isin(["SPX", "VIX"])]
        volumes = pd.concat(
            [daily[KEYS[:-1]].assign(cp=cp, volume=daily[cp + "volume"]) for cp in ("C", "P")],
            ignore_index=True,
        )
        return cls(volumes, sorted(panel.date.unique()))

    def capacity(self, scored, date, expiry):
        """Return the planned and observed ten percent limits on scored OTM rights."""
        pos = self.dates.get_loc(date)
        n = len(scored)
        if pos < 10:
            raise ValueError("Need ten previous market sessions for the volume check")
        if (
            not n
            or not scored.asset.isin(["SPX", "VIX"]).all()
            or not scored.right.isin(["C", "P"]).all()
            or scored.duplicated(["asset", "strike"]).any()
        ):
            raise ValueError("Expected one scored right per market and strike")
        expiries = pd.Timestamp(expiry) + pd.to_timedelta(
            np.where(scored.asset.eq("SPX"), 30, 0), unit="D"
        )
        dates = self.dates[pos - 10 : pos + 1]
        index = pd.MultiIndex.from_arrays(
            [
                dates.repeat(n),
                *[
                    np.tile(col, len(dates))
                    for col in (scored.asset, expiries, scored.strike, scored.right)
                ],
            ],
            names=KEYS,
        )
        qty = self.volume.reindex(index).to_numpy(float).reshape(len(dates), n)
        if not np.isfinite(qty[-1]).all():
            raise ValueError("Current scored series has no volume record")
        prior = np.quantile(np.nan_to_num(qty[:-1]), 0.25, axis=0)
        return pd.DataFrame(
            {
                "prior_lots": np.minimum(25, np.floor(prior / 10)),
                "observed_lots": np.minimum(25, np.floor(qty[-1] / 10)),
                "volume": qty[-1],
            },
            index=scored.index,
        )

    def filter(self, scored, date, expiry, lots):
        """Keep tight quotes with both prior and observed capacity for the specified size.

        Require ten scored contracts on each side of the study so that
        both markets share dates. A rejection is an explicit coverage event.
        """
        if not isinstance(lots, int) or isinstance(lots, bool) or not 1 <= lots <= 25:
            raise ValueError("Use a whole size between one and 25 lots")
        row = dict(date=date, lots=lots, total=len(scored), eligible_spx=0, eligible_vix=0)
        if self.dates.get_loc(date) < 10:
            return scored.iloc[:0], dict(**row, status="insufficient_history")
        caps = self.capacity(scored, date, expiry)
        if "volume" in scored and not np.array_equal(caps.volume, scored.volume):
            raise ArithmeticError("Scored turnover differs from underlying series")
        tight = scored.ask - scored.bid <= 0.05 * (scored.ask + scored.bid) + 1.0e-10
        keep = scored.loc[tight & (caps.prior_lots >= lots) & (caps.observed_lots >= lots)]
        row["eligible_spx"] = int(keep.asset.eq("SPX").sum())
        row["eligible_vix"] = int(keep.asset.eq("VIX").sum())
        if min(row["eligible_spx"], row["eligible_vix"]) < 10:
            return scored.iloc[:0], dict(**row, status="too_few_strikes")
        return keep, dict(**row, status="ok")
