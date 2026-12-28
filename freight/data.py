"""Load the provided files, repair inputs, and describe the daily market."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
TREND_START = pd.Timestamp("2025-01-01")
# Shape of the quarter-end climb, read off the January to August residuals.
RAMP_DAYS, RAMP_POWER = 35, 1.5


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    future = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    return train, future


def market_calendar(frames: list[pd.DataFrame], jump: float = 0.045) -> pd.DataFrame:
    """Daily market index split into sudden level shifts and everything else.

    A shift is a run of week-on-week changes above `jump`; comparing the same
    weekday removes the weekly cycle. Its size is that change minus the drift
    seen in the week before.
    """
    daily = pd.concat(frames).groupby("date").market_index.mean().asfreq("D").interpolate()
    change = daily.diff(7)
    shift = pd.Series(0.0, index=daily.index)
    big = change.abs() > jump
    starts = change.index[big & ~big.shift(1, fill_value=False)]
    last = None
    for day in starts:
        if last is not None and (day - last).days < 14:
            continue
        window = change[day : day + pd.Timedelta(days=6)]
        drift = change[day - pd.Timedelta(days=7) : day - pd.Timedelta(days=1)].median()
        shift[day] = window.median() - (0.0 if np.isnan(drift) else drift)
        last = day
    level = shift.cumsum()
    return pd.DataFrame({"market": daily, "market_jump": level, "market_smooth": daily - level})


def prepare(frame: pd.DataFrame, calendar: pd.DataFrame, typical_weight: pd.Series) -> pd.DataFrame:
    """Repair inputs and add model features. `quote_signal` is deliberately not used."""
    out = frame.copy()
    out["weight_missing"] = out.weight.isna()
    out["weight"] = out.weight.abs().fillna(out.equipment.map(typical_weight))
    day = calendar.reindex(out.date)
    for column in calendar:
        out[column] = day[column].to_numpy()
    out["market_missing"] = out.market_index.isna()
    out["market_load"] = (out.market_index - out.market).fillna(0.0)
    out["log_distance"] = np.log(out.distance)
    out["trend"] = (out.date - TREND_START).dt.days / 365
    quarter_end = out.date.dt.to_period("Q").dt.end_time.dt.normalize()
    out["ramp"] = (1 - (quarter_end - out.date).dt.days / RAMP_DAYS).clip(0, 1) ** RAMP_POWER
    return out


def typical_weight(train: pd.DataFrame) -> pd.Series:
    return train.assign(weight=train.weight.abs()).groupby("equipment").weight.median()


def december_inputs(reference: pd.DataFrame) -> pd.DataFrame:
    """The chart file has no coordinates or market index; coordinates come from the city name."""
    chart = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    city = reference.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
    for side in ("pickup", "delivery"):
        chart[f"{side}_lat"] = chart[side].map(city.pickup_lat)
        chart[f"{side}_lon"] = chart[side].map(city.pickup_lon)
    return chart.assign(market_index=np.nan)
