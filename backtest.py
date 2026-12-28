"""Forward-in-time tests: model contest, outside-data tests and unseen-city test.

Every fold trains on the past and predicts the next two months, like the real task.
Scores cover all loads; the "normal" columns leave out corrupted prices, which no
model can predict. Results go to outputs/backtest_*.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from freight.data import DATA, OUTPUTS, load, market_calendar, prepare, typical_weight
from freight.model import EQUIPMENT, RateModel

FOLDS = {
    "May-Jun": ("2025-05-01", "2025-07-01"),
    "Jul-Aug": ("2025-07-01", "2025-09-01"),
    "Sep-Oct": ("2025-09-01", "2025-11-01"),
}
NORMAL = 0.35  # |log error| of the final model; corrupted prices are off by more than 2x
LOAD_INPUTS = ["log_distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", *EQUIPMENT]
MARKET_INPUTS = ["market", "market_load", "weekday"]


def fold(train: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    past = train[train.date < start]
    test = train[(train.date >= start) & (train.date < end)]
    calendar = market_calendar([past, test])
    weight = typical_weight(past)
    return prepare(past, calendar, weight), prepare(test, calendar, weight)


def score(actual: np.ndarray, predicted: np.ndarray, normal: np.ndarray) -> dict[str, float]:
    error = np.abs(predicted - actual)
    return {
        "mae_all": error.mean(),
        "rmse_all": np.sqrt((error**2).mean()),
        "mape_all": (error / actual).mean() * 100,
        "median_ape_all": np.median(error / actual) * 100,
        "mae_normal": error[normal].mean(),
        "rmse_normal": np.sqrt((error[normal] ** 2).mean()),
        "mape_normal": (error / actual)[normal].mean() * 100,
        "bias_normal": np.median((predicted / actual - 1)[normal]) * 100,
    }


def as_table(f: pd.DataFrame) -> pd.DataFrame:
    return f.assign(weekday=f.date.dt.dayofweek, **{e: (f.equipment == e).astype(int) for e in EQUIPMENT})


def contest(past: pd.DataFrame, test: pd.DataFrame, final: RateModel) -> dict[str, np.ndarray]:
    """Common alternatives, all given the same cleaned rows and inputs as the final model."""
    past, test = as_table(past[final.kept]), as_table(test)
    per_mile = np.log(past.posted_rate / past.distance)
    inputs = LOAD_INPUTS + MARKET_INPUTS
    boost = dict(n_estimators=600, learning_rate=0.05, random_state=0)
    models = {
        "Random forest": RandomForestRegressor(200, min_samples_leaf=5, n_jobs=-1, random_state=0),
        "XGBoost": XGBRegressor(max_depth=6, **boost),
        "LightGBM": LGBMRegressor(num_leaves=31, verbose=-1, **boost),
        "CatBoost": CatBoostRegressor(
            iterations=1500, learning_rate=0.05, verbose=0, random_seed=0, allow_writing_files=False
        ),
        "Neural network": make_pipeline(
            StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=200, random_state=0)
        ),
    }
    out = {}
    band = [0, 100, 200, 400, 800, 1500, 2500, np.inf]
    typical = per_mile.groupby([past.equipment, pd.cut(past.distance, band)], observed=True).median()
    keys = pd.MultiIndex.from_arrays([test.equipment, pd.cut(test.distance, band)])
    out["Typical price per mile"] = np.exp(typical.reindex(keys).to_numpy()) * test.distance.to_numpy()
    for name, model in models.items():
        out[name] = np.exp(model.fit(past[inputs], per_mile).predict(test[inputs])) * test.distance.to_numpy()
    dated = [*inputs, "trend", "ramp"]
    for name in ("XGBoost", "LightGBM"):
        predicted = models[name].fit(past[dated], per_mile).predict(test[dated])
        out[f"{name} with date"] = np.exp(predicted) * test.distance.to_numpy()

    # Trees cannot continue a trend, so give them prices with the time effects removed.
    time_columns = ["trend", "ramp", *(f"ramp_{e}" for e in EQUIPMENT)]
    for frame in (past, test):
        for e in EQUIPMENT:
            frame[f"ramp_{e}"] = frame[e] * frame.ramp
    design = lambda f: np.column_stack(
        [np.ones(len(f)), f.log_distance, f.log_distance**2, f[list(EQUIPMENT)], f.weight / 1e4]
        + [f[["market_smooth", "market_jump"]], f[time_columns]]
    ).astype(float)
    beta = np.linalg.lstsq(design(past), per_mile, rcond=None)[0]
    trees = LGBMRegressor(num_leaves=31, verbose=-1, **boost).fit(past[inputs], per_mile - design(past) @ beta)
    out["Linear + LightGBM"] = np.exp(design(test) @ beta + trees.predict(test[inputs])) * test.distance.to_numpy()

    out["Final model"] = final.predict(test)
    left = np.log(past.posted_rate) - np.log(final.predict(past))
    extra = LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=200, verbose=-1)
    extra.fit(past[LOAD_INPUTS], left)
    out["Final model + LightGBM"] = out["Final model"] * np.exp(extra.predict(test[LOAD_INPUTS]))
    return out


REGIONS = {
    "new_england": "Boston,Hartford,Providence",
    "central_atlantic": "Albany,Allentown,Baltimore,Buffalo,Harrisburg,New York,Philadelphia,Pittsburgh,Syracuse,"
    "Rochester,Washington,Newark",
    "lower_atlantic": "Atlanta,Savannah,Jacksonville,Charleston,Columbia,Charlotte,Greensboro,Raleigh,Richmond,"
    "Norfolk,Miami,Tampa,Orlando,Roanoke",
    "gulf_coast": "Albuquerque,Amarillo,Austin,Baton Rouge,Birmingham,Corpus Christi,Dallas,El Paso,Fort Worth,"
    "Houston,Jackson,Laredo,Little Rock,Lubbock,Mobile,Montgomery,New Orleans,San Antonio,Shreveport",
    "rocky_mountain": "Boise,Denver,Salt Lake City",
    "west_coast_ex_ca": "Las Vegas,Phoenix,Portland,Reno,Seattle,Spokane,Tucson",
    "california": "Bakersfield,Fresno,Los Angeles,Sacramento,San Diego,San Francisco,Stockton",
}
REGION_OF = {city: region for region, cities in REGIONS.items() for city in cities.split(",")}
OUTSIDE = {
    "+ regional diesel price": ("diesel",),
    "+ days near a holiday": ("near_holiday",),
    "+ weather (snow, rain, wind, freezing)": ("snow", "rain", "wind", "freezing"),
    "+ quote_signal": ("quote_signal", "quote_bend"),
}


def add_outside(f: pd.DataFrame) -> pd.DataFrame:
    """Diesel (published before the load date), federal holidays, observed weather, quote_signal."""
    f = f.copy()
    diesel = pd.read_csv(DATA / "diesel_weekly_eia.csv", parse_dates=["week_of"], index_col="week_of")
    # Monday prices are published by Wednesday at the latest, so they are usable from Thursday.
    week = (diesel.index + pd.Timedelta(days=3)).searchsorted(f.date, side="right") - 1
    sides = [
        diesel.columns.get_indexer(f[s].map(REGION_OF).fillna("midwest")) for s in ("pickup", "delivery")
    ]
    f["diesel"] = np.mean([diesel.to_numpy()[week, s] for s in sides], axis=0)
    events = pd.read_csv(DATA / "calendar_2025.csv", parse_dates=["date"]).date
    f["near_holiday"] = np.min([np.abs((f.date - d).dt.days) for d in events], axis=0) <= 2
    weather = pd.read_csv(DATA / "weather_daily.csv", parse_dates=["date"]).set_index(["city", "date"])
    at = [weather.reindex(pd.MultiIndex.from_arrays([f[s], f.date])) for s in ("pickup", "delivery")]
    f["snow"] = np.maximum(*(a.snow_cm.to_numpy() for a in at))
    f["rain"] = np.maximum(*(a.rain_mm.to_numpy() for a in at)) / 10
    f["wind"] = np.maximum(*(a.gust_kmh.to_numpy() for a in at)) / 100
    f["freezing"] = np.minimum(*(a.tmin_c.to_numpy() for a in at)) < -5
    f["quote_bend"] = (f.quote_signal - 2.05).abs()
    return f


def main() -> None:
    train, _ = load()
    models, outside, unseen = [], [], []
    for name, (start, end) in FOLDS.items():
        past, test = (add_outside(f) for f in fold(train, start, end))
        final = RateModel().fit(past)
        actual, base = test.posted_rate.to_numpy(), final.predict(test)
        normal = np.abs(np.log(actual / base)) < NORMAL
        for model, predicted in contest(past, test, final).items():
            models.append({"test": name, "model": model, "loads": len(test), **score(actual, predicted, normal)})
        outside.append({"test": name, "inputs": "Final model", **score(actual, base, normal)})
        for label, extra in OUTSIDE.items():
            predicted = RateModel(extra).fit(past).predict(test)
            outside.append({"test": name, "inputs": label, **score(actual, predicted, normal)})
        print(name, "done", flush=True)

    # Eight validation cities never appear in training, so hide eight at a time and price their loads.
    cities = np.random.default_rng(0).permutation(np.unique(train.pickup))
    for hidden in np.split(cities, 8):
        touches = lambda f: f.pickup.isin(hidden) | f.delivery.isin(hidden)
        model = RateModel().fit(past[~touches(past)])
        rows = test[touches(test)]
        ok = normal[touches(test).to_numpy()]
        for kind, m in (("hidden from training", model), ("seen in training", final)):
            unseen.append({"cities": ", ".join(hidden), "city": kind, **score(rows.posted_rate.to_numpy(), m.predict(rows), ok)})

    OUTPUTS.mkdir(exist_ok=True)
    for frame, name, key in ((models, "models", "model"), (outside, "outside_data", "inputs"), (unseen, "unseen_cities", "city")):
        frame = pd.DataFrame(frame)
        frame.to_csv(OUTPUTS / f"backtest_{name}.csv", index=False)
        print(frame.groupby(key, sort=False)[["mae_all", "rmse_all", "mape_all", "mae_normal", "rmse_normal", "mape_normal", "bias_normal"]].mean().round(3).to_string(), "\n")
    for frame, key in ((models, "model"), (outside, "inputs")):
        print(pd.DataFrame(frame).pivot_table(index=key, columns="test", values="mape_normal", sort=False).round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
