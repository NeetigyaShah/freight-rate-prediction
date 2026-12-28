"""Additive model of log(rate): price drivers plus shrunken city and lane effects.

Shrinkage strengths are variance ratios estimated from the training rows (EM), so
there is nothing to hand-tune. A city or lane never seen in training contributes
zero, leaving the smooth map surface to price it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg, sparse

EQUIPMENT = ("Reefer", "Flatbed")
WEIGHT_KNOTS = (14_000, 20_000, 25_000, 30_000, 35_000, 40_000)
LOG_DISTANCE_CENTRE = np.log(1000.0)
# Corrupted prices are off by more than 2x; normal loads stay within about 10%.
BAD_PRICE_LOG_ERROR = 0.35


def _drivers(f: pd.DataFrame) -> np.ndarray:
    d = f.log_distance.to_numpy() - LOG_DISTANCE_CENTRE
    w = f.weight.to_numpy()
    kind = [(f.equipment == e).to_numpy(float) for e in EQUIPMENT]
    ramp = f.ramp.to_numpy()
    # Distance, truck type and weight.
    columns = [np.ones(len(f)), d, d**2, d**3, *kind, w / 1e4]
    columns += [np.maximum(w - knot, 0) / 1e4 for knot in WEIGHT_KNOTS]
    # The market: its smooth part, its sudden jumps, and this load's own difference.
    for name in ("market_smooth", "market_jump", "market_load"):
        market = f[name].to_numpy()
        columns += [market, market * d]
    # Time: the yearly rise, the climb at each quarter end, and the day of the week.
    columns += [f.trend.to_numpy(), ramp, *(k * ramp for k in kind)]
    columns += [(f.date.dt.dayofweek == i).to_numpy(float) for i in range(1, 7)]
    # Place on the map, which also prices cities the model has never seen.
    for side in ("pickup", "delivery"):
        lat, lon = f[f"{side}_lat"].to_numpy() / 10 - 3.6, f[f"{side}_lon"].to_numpy() / 10 + 9.1
        columns += [lat, lon, lat * lon, lat**2, lon**2]
    return np.column_stack(columns)


class RateModel:
    def __init__(self, extra: tuple[str, ...] = (), map_scale: float = 6.0, em_steps: int = 15):
        """`extra` adds linear columns; the ablation study uses it to test outside data."""
        self.extra, self.map_scale, self.em_steps = list(extra), map_scale, em_steps

    def _design(self, f: pd.DataFrame) -> sparse.csr_matrix:
        blocks = [sparse.csr_matrix(np.column_stack([_drivers(f), f[self.extra].to_numpy(float)]))]
        for side in ("pickup", "delivery"):
            xy = f[[f"{side}_lat", f"{side}_lon"]].to_numpy()
            gap = ((xy[:, None, :] - self.centres[None]) ** 2).sum(-1)
            blocks.append(sparse.csr_matrix(np.exp(-gap / (2 * self.map_scale**2))))
        for index, labels in self._labels(f):
            code = index.get_indexer(labels)
            known = np.flatnonzero(code >= 0)
            blocks.append(
                sparse.csr_matrix((np.ones(len(known)), (known, code[known])), shape=(len(f), len(index)))
            )
        return sparse.hstack(blocks).tocsr()

    def _labels(self, f: pd.DataFrame):
        return zip(self.levels, (f.pickup, f.delivery, f.pickup + ">" + f.delivery))

    def fit(self, f: pd.DataFrame) -> RateModel:
        y = np.log(f.posted_rate.to_numpy())
        rpm = y - f.log_distance.to_numpy()
        # A robust per-mile screen first, so the first fit is not dragged by bad prices.
        keep = np.abs(rpm - np.median(rpm)) < 0.6
        for _ in range(3):
            self._fit_rows(f[keep], y[keep])
            now = np.abs(y - self._log(f)) < BAD_PRICE_LOG_ERROR
            if (now == keep).all():
                break
            keep = now
        self.kept = keep
        return self

    def _fit_rows(self, f: pd.DataFrame, y: np.ndarray) -> None:
        cities = f.drop_duplicates("pickup")
        self.centres = cities[["pickup_lat", "pickup_lon"]].to_numpy()
        self.levels = [pd.Index(np.unique(s)) for s in (f.pickup, f.delivery, f.pickup + ">" + f.delivery)]
        X = self._design(f)
        fixed = X.shape[1] - 2 * len(self.centres) - sum(map(len, self.levels))
        edges = np.cumsum([fixed, len(self.centres), len(self.centres), *map(len, self.levels)])
        blocks = [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]
        # Each load has one lane, so the lane block is diagonal and can be eliminated,
        # leaving a few hundred unknowns instead of several thousand.
        cut = edges[-2]
        XtX, Xty = (X.T @ X).tocsr(), X.T @ y
        main, cross, lanes = XtX[:cut, :cut].toarray(), XtX[:cut, cut:].toarray(), XtX.diagonal()[cut:]
        noise, spread = 0.02**2, [0.01**2] * len(blocks)
        for _ in range(self.em_steps):
            penalty = np.full(X.shape[1], 1e-9)
            for block, tau in zip(blocks, spread):
                penalty[block] = noise / max(tau, 1e-10)
            lane_total = lanes + penalty[cut:]
            shared = cross / lane_total
            A = main + np.diag(penalty[:cut]) - shared @ cross.T
            inverse = linalg.cho_solve(linalg.cho_factor(A, lower=True), np.eye(cut))
            top = inverse @ (Xty[:cut] - shared @ Xty[cut:])
            beta = np.concatenate([top, (Xty[cut:] - cross.T @ top) / lane_total])
            variance = np.concatenate([np.diag(inverse), 1 / lane_total + ((inverse @ shared) * shared).sum(0)])
            used = len(beta) - (penalty * variance).sum()
            sse = ((y - X @ beta) ** 2).sum()
            spread = [(beta[b] @ beta[b] + noise * variance[b].sum()) / (b.stop - b.start) for b in blocks]
            noise = sse / (len(y) - used)
        self.beta, self.noise_sd, self.fixed = beta, noise**0.5, fixed
        self.effect_sd = dict(zip(("map_pickup", "map_delivery", "pickup", "delivery", "lane"), np.sqrt(spread)))

    def _log(self, f: pd.DataFrame) -> np.ndarray:
        return self._design(f) @ self.beta

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        return np.exp(self._log(f))
