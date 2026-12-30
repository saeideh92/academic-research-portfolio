import os

import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = "PATH_TO_MEASUREMENT_DATA"
OUT_DIR = "output"

for folder in ("frames", "results", "figures"):
    os.makedirs(os.path.join(OUT_DIR, folder), exist_ok=True)

SERVICES = ("position", "ma", "tcp", "http", "dns")
NAME = {"position": "Position Report", "ma": "MA Request", "tcp": "TCP", "http": "HTTP", "dns": "DNS"}
OPS = (0, 1, 2)
OPERATOR = {0: "A", 1: "B", 2: "C"}

# delay limits in ms
OP_LIMIT = {"position": 500, "ma": 500, "tcp": 500, "http": 1000, "dns": 500}
SOFT_LIMIT = {"position": 400, "ma": 400, "tcp": 400, "http": 900, "dns": 400}

# an operator is acceptable if both values are above these limits
MIN_RSRP = -100
MIN_RSRQ = -15

EAST_LON = 25.7
GAP_S = 600          # a longer gap starts a new temporal cluster
BLOCK = "10min"      # bootstrap blocks
N_BOOT = 2000
SEED = 20220629


# files

def save_frame(df, name):
    df.to_pickle(os.path.join(OUT_DIR, "frames", name + ".pkl"))


def load_frame(name):
    return pd.read_pickle(os.path.join(OUT_DIR, "frames", name + ".pkl"))


def save_result(df, name):
    df.to_csv(os.path.join(OUT_DIR, "results", name + ".csv"), index=False)


def load_result(name):
    return pd.read_csv(os.path.join(OUT_DIR, "results", name + ".csv"))


# radio state

def acceptable(df, op):
    rsrp, rsrq = df[f"rsrp_{op}"], df[f"rsrq_{op}"]
    ok = (rsrp > MIN_RSRP) & (rsrq > MIN_RSRQ)
    return ok.astype(float).where(rsrp.notna() & rsrq.notna())


def n_acceptable(df):
    # NaN if one of the operators has no value
    return pd.concat([acceptable(df, op) for op in OPS], axis=1).sum(axis=1, min_count=3)


def same_cell(df, a, b):
    cols = [f"lteFrequency_{a}", f"ltePci_{a}", f"lteFrequency_{b}", f"ltePci_{b}"]
    same = (df[cols[0]] == df[cols[2]]) & (df[cols[1]] == df[cols[3]])
    return same.astype(float).where(df[cols].notna().all(axis=1))


def tail_label(delay, q=0.995):
    return (delay >= delay.quantile(q)).astype(int)


def cluster_number(times):
    # times must be sorted
    return (times.diff().dt.total_seconds() > GAP_S).cumsum()


# block bootstrap

def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def block_codes(df, length=BLOCK):
    key = df["session"].astype(str) + "|" + df["t"].dt.floor(length).astype(str)
    return pd.factorize(key)[0]


def block_sums(blocks, *columns):
    # first column: number of rows in the block, then the sum of each column
    blocks = np.unique(blocks, return_inverse=True)[1]
    sums = [np.bincount(blocks)]
    sums += [np.bincount(blocks, weights=np.asarray(c, float)) for c in columns]
    return np.column_stack(sums).astype(float)


def bootstrap(sums, statistic):
    value = statistic(np.asarray(sums.sum(axis=0)).ravel())
    n = sums.shape[0]
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N_BOOT)
    draws = [statistic(np.asarray(weights[i:i + 250] @ sums)) for i in range(0, N_BOOT, 250)]
    return value, np.concatenate(draws)


def interval(draws):
    if draws.ndim == 2:
        return np.array([interval(draws[:, i]) for i in range(draws.shape[1])]).T
    draws = draws[np.isfinite(draws)]
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def mean_ci(x, blocks):
    value, draws = bootstrap(block_sums(blocks, x), lambda s: ratio(s[..., 1], s[..., 0]))
    return (value, *interval(draws))


def lift_ci(condition, y, blocks):
    # P(y | condition) / P(y), rows with an unknown condition are left out
    condition, y = np.asarray(condition, float), np.asarray(y, float)
    known = ~np.isnan(condition)
    condition, y = condition[known], y[known]
    sums = block_sums(blocks[known], condition, y, condition * y)
    value, draws = bootstrap(sums, lambda s: ratio(ratio(s[..., 3], s[..., 1]), ratio(s[..., 2], s[..., 0])))
    return (value, *interval(draws))


def mantel_haenszel(df, exposed, event, blocks, cell=None, lat0=None):
    # risk ratio inside the same grid cells (cell size in metres), or without cells
    if cell is None:
        strata = np.zeros(len(df), int)
    else:
        strata = np.unique(grid(df["lat"], df["lon"], cell, lat0), return_inverse=True)[1]
    blocks = np.unique(blocks, return_inverse=True)[1]
    exposed, event = np.asarray(exposed, bool), np.asarray(event, float)
    n = strata.max() + 1
    shape = (blocks.max() + 1, n)

    def table(rows, weights):
        return sparse.coo_matrix((weights[rows], (blocks[rows], strata[rows])), shape=shape)

    ones = np.ones(len(df))
    sums = sparse.hstack([table(exposed, ones), table(exposed, event),
                          table(~exposed, ones), table(~exposed, event)]).tocsr()

    def risk_ratio(s):
        n1, x1, n0, x0 = (s[..., i * n:(i + 1) * n] for i in range(4))
        both = (n1 > 0) & (n0 > 0)
        total = n1 + n0
        a = np.where(both, ratio(x1 * n0, total), 0).sum(axis=-1)
        b = np.where(both, ratio(x0 * n1, total), 0).sum(axis=-1)
        return ratio(a, b)

    value, draws = bootstrap(sums, risk_ratio)
    totals = np.asarray(sums.sum(axis=0)).ravel()
    n1, n0 = totals[:n], totals[2 * n:3 * n]
    compared = (n1 + n0)[(n1 > 0) & (n0 > 0)].sum() / (n1 + n0).sum()
    return (value, *interval(draws), 100 * compared)


# positions

def grid(lat, lon, size, lat0=None):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if lat0 is None:
        lat0 = np.nanmean(lat)
    x = np.floor(lon * np.cos(np.radians(lat0)) * 111320 / size).astype(int)
    y = np.floor(lat * 110574 / size).astype(int)
    return np.char.add(np.char.add(x.astype(str), "_"), y.astype(str))


def haversine(lat1, lon1, lat2, lon2):
    # distance in metres
    lat1, lon1, lat2, lon2 = (np.radians(v) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def travelled_distance(radio):
    d = radio[["t", "session", "lat", "lon"]].dropna().sort_values(["session", "t"]).reset_index(drop=True)
    before = d.groupby("session")[["t", "lat", "lon"]].shift()
    step = haversine(before["lat"], before["lon"], d["lat"], d["lon"]).fillna(0)
    seconds = (d["t"] - before["t"]).dt.total_seconds().fillna(0).clip(lower=1)
    step[step > 60 * seconds] = 0      # jumps in the GNSS position
    d["distance"] = step.groupby(d["session"]).cumsum()
    return d.sort_values("t").reset_index(drop=True)
