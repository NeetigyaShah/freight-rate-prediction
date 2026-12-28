"""Train on January to October, then price the 12,000 validation loads and the December lane."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight.data import DATA, OUTPUTS, ROOT, december_inputs, load, market_calendar, prepare, typical_weight
from freight.model import BAD_PRICE_LOG_ERROR, RateModel

CHART_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]


def save_clean_copies(past: pd.DataFrame, ahead: pd.DataFrame, kept: np.ndarray, columns: list[str]) -> None:
    """The repaired tables, with flags in place of deleted rows. The raw files stay as supplied."""
    folder = DATA / "clean"
    folder.mkdir(exist_ok=True)
    flags = ["weight_missing", "market_missing"]
    for frame, name in ((past.assign(bad_price=~kept), "train_test_clean"), (ahead, "validation_clean")):
        frame = frame.assign(market_index=frame.market + frame.market_load)
        extra = [c for c in (*flags, "bad_price") if c in frame]
        frame[[c for c in columns if c in frame] + extra].round({"market_index": 5}).to_csv(folder / f"{name}.csv", index=False)


def forward_error_band(past: pd.DataFrame) -> tuple[float, float]:
    """5% and 95% points of the error on September and October, for a model that stops in August."""
    test = past[past.date >= "2025-09-01"]
    error = np.log(test.posted_rate / RateModel().fit(past[past.date < "2025-09-01"]).predict(test))
    return tuple(np.exp(np.quantile(error[error.abs() < BAD_PRICE_LOG_ERROR], [0.05, 0.95])))


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    train, future = load()
    calendar = market_calendar([train, future])
    weight = typical_weight(train)
    past, ahead = prepare(train, calendar, weight), prepare(future, calendar, weight)
    model = RateModel().fit(past)
    save_clean_copies(past, ahead, model.kept, list(train.columns))

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    price = pd.Series(model.predict(ahead).round(2), index=ahead.load_id)
    pd.DataFrame({"load_id": template.load_id, "predicted_rate": template.load_id.map(price)}).to_csv(
        ROOT / "validation_predictions.csv", index=False
    )

    chart = prepare(december_inputs(pd.concat([train, future])), calendar, weight)
    chart["predicted_rate"] = model.predict(chart).round(2)
    chart[CHART_COLUMNS].assign(date=chart.date.dt.strftime("%Y-%m-%d")).to_csv(DATA / "december_chart_inputs.csv", index=False)

    low, high = forward_error_band(past)
    detail = pd.DataFrame(
        {
            "date": chart.date,
            "predicted_rate": chart.predicted_rate,
            "low_90": (chart.predicted_rate * low).round(2),
            "high_90": (chart.predicted_rate * high).round(2),
            "without_quarter_end_climb": model.predict(chart.assign(ramp=0.0)).round(2),
        }
    )
    detail.to_csv(OUTPUTS / "december_detail.csv", index=False)

    figure, axis = plt.subplots(figsize=(10, 4.2), dpi=160)
    axis.fill_between(detail.date, detail.low_90, detail.high_90, color="#bfdbfe", label="Range for 9 of 10 normal loads")
    axis.plot(detail.date, detail.predicted_rate, color="#1d4ed8", marker="o", ms=4, label="Prediction")
    axis.plot(detail.date, detail.without_quarter_end_climb, color="#64748b", ls="--", label="If the quarter-end climb does not repeat")
    axis.set(ylabel="Price ($)", title="Lexington to Fort Wayne, December 2025")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(OUTPUTS / "december_range.png")

    print("Corrupted prices left out of training:", (~model.kept).sum())
    print("Validation price per mile, median:", round((price.to_numpy() / ahead.distance).median(), 3))
    print("90% band:", round(low, 4), round(high, 4))
    print(detail.to_string(index=False))


if __name__ == "__main__":
    main()
