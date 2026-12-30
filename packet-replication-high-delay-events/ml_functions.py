import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from digirail_common import OPS, SEED, acceptable, block_codes, n_acceptable

MODELS = ("xgb", "xgb_reg", "logreg", "rf")


# features

def add_speed_features(d, limit):
    fast = (d["speed_ms"] >= limit).astype(float).where(d["speed_ms"].notna())
    for op in OPS:
        for k in ("rsrp", "rsrq"):
            drop = (-d[f"d_{k}_{op}"]).clip(lower=0)
            d[f"speed_x_{k}_{op}"] = d["speed_ms"] * drop
            d[f"fast_x_{k}_{op}"] = fast * drop
    return d


def add_link_features(d):
    a, b, c = (acceptable(d, op).fillna(0) for op in OPS)
    d["n_acceptable"] = n_acceptable(d)
    # B and C count as one network when they are on the same cell
    networks = a + np.where(d["shared"] == 1, np.maximum(b, c), b + c)
    d["n_networks"] = networks.where(d["n_acceptable"].notna())
    for k in ("rsrp", "rsrq"):
        levels = np.sort(d[[f"{k}_{op}" for op in OPS]].fillna(-np.inf), axis=1)
        d[f"{k}_second"] = np.where(np.isfinite(levels[:, 1]), levels[:, 1], np.nan)
    return d


def add_past_features(d):
    # only past values of the same session
    spec = {"rsrq_best": ("min", "mean"), "rsrp_best": ("min", "mean"), "n_acceptable": ("min", "mean"),
            "n_networks": ("min",), "any_handover": ("sum",), "any_signal_loss": ("sum",), "shared": ("mean",)}
    parts = []
    for _, s in d.groupby("session"):
        x, new = s.set_index("t"), {}
        for seconds in (30, 120):
            window = x[list(spec)].rolling(f"{seconds}s", closed="both", min_periods=1)
            for column, functions in spec.items():
                for f in functions:
                    new[f"{column}_{f}{seconds}"] = getattr(window[column], f)().to_numpy()
        last = s["t"].where(s["any_handover"] == 1).ffill()
        new["since_handover"] = (s["t"] - last).dt.total_seconds().clip(upper=600).to_numpy()
        for k in ("rsrq", "rsrp"):
            best = x[f"{k}_best"]
            first = best.rolling("30s", closed="both", min_periods=1).apply(lambda v: v[0], raw=True)
            new[f"{k}_trend30"] = (best - first).to_numpy()
        parts.append(pd.DataFrame(new, index=s.index))
    past = pd.concat(parts).reindex(d.index)
    return pd.concat([d, past], axis=1), list(past)


def add_delay_history(d):
    delay = d.groupby("session")["delay"]
    d["last_delay"] = delay.shift(1)
    d["max_last5"] = delay.transform(lambda s: s.shift(1).rolling(5, min_periods=1).max())
    d["mean_last30"] = delay.transform(lambda s: s.shift(1).rolling(30, min_periods=1).mean())
    return d


def feature_sets(past):
    radio = [f"{k}_label_{op}" for op in OPS for k in ("rsrp", "rsrq")]
    radio += [f"{n}_{k}_poor" for k in ("rsrq", "rsrp") for n in ("any", "two", "all")]
    radio += [f"{c}_{op}" for op in OPS for c in ("d_rsrp", "d_rsrq", "rsrp_drop", "rsrq_drop", "handover", "freq_change")]
    radio += ["any_handover", "two_handover", "speed_ms"]
    radio += [f"{c}_x_{k}_{op}" for op in OPS for k in ("rsrp", "rsrq") for c in ("speed", "fast")]

    link = ["n_acceptable", "n_networks", "shared", "n_valid", "rsrp_best", "rsrq_best", "rsrp_second", "rsrq_second",
            "rsrp_worst", "rsrq_worst", "n_rsrq_poor", "n_rsrp_poor"]
    link += [f"{k}_{op}" for op in OPS for k in ("rsrp", "rsrq")] + past
    history = ["last_delay", "max_last5", "mean_last30"]
    return {"45": radio, "41": link, "3": history, "44": link + history}


# models

def make_model(name, y):
    if name == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=(y == 0).sum() / (y == 1).sum(), eval_metric="logloss",
                             random_state=42, n_jobs=2)
    if name == "xgb_reg":
        # MA has too few high delays for a large min_child_weight
        weight = 20 if y.sum() >= 200 else 2
        return XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7,
                             min_child_weight=weight, reg_lambda=10, eval_metric="logloss", random_state=42, n_jobs=2)
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    if name == "logreg":
        return make_pipeline(imputer, StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    return make_pipeline(imputer, RandomForestClassifier(n_estimators=500, max_depth=5, min_samples_leaf=2,
                                                         class_weight="balanced", random_state=42, n_jobs=2))


def fit_predict(train, test, features, model):
    if train["q995"].sum() == 0:
        return np.zeros(len(test))
    m = make_model(model, train["q995"]).fit(train[features], train["q995"])
    return m.predict_proba(test[features])[:, 1]


# validation

def leave_one_day_out(d, features, model, limit_from_train=False):
    score = np.full(len(d), np.nan)
    for day in sorted(d["day"].unique()):
        test = (d["day"] == day).to_numpy()
        train_rows, test_rows = d[~test], d[test]
        if limit_from_train:
            limit = train_rows["speed_ms"].quantile(0.75)
            train_rows = add_speed_features(train_rows.copy(), limit)
            test_rows = add_speed_features(test_rows.copy(), limit)
        score[test] = fit_predict(train_rows, test_rows, features, model)
    return score


def random_split(d, features, model):
    train, test = train_test_split(d, test_size=0.3, random_state=42, stratify=d["q995"])
    return roc_auc_score(test["q995"], fit_predict(train, test, features, model))


def blocked_folds(d, features, model, seed, k=5):
    # 30-min blocks; training rows closer than 10 min to a test row are not used
    block = d["session"].astype(str) + "|" + d["t"].dt.floor("30min").astype(str)
    names, number = np.unique(block, return_inverse=True)
    fold = np.random.default_rng(seed).integers(0, k, len(names))[number]
    seconds = d["t"].astype("int64").to_numpy() / 1e9
    session = d["session"].astype(str).to_numpy()
    score = np.full(len(d), np.nan)
    for f in range(k):
        test, train = fold == f, fold != f
        for s in np.unique(session[test]):
            times = np.sort(seconds[test & (session == s)])
            rows = np.flatnonzero(train & (session == s))
            after = np.searchsorted(times, seconds[rows])
            gap = np.minimum(np.abs(seconds[rows] - times[np.clip(after - 1, 0, len(times) - 1)]),
                             np.abs(seconds[rows] - times[np.clip(after, 0, len(times) - 1)]))
            train[rows[gap <= 600]] = False
        score[test] = fit_predict(d[train], d[test], features, model)
    return score


# metrics

def auc_interval(y, score, blocks, n=200):
    groups = pd.Series(range(len(y))).groupby(blocks).apply(np.array).to_list()
    rng, draws = np.random.default_rng(SEED), []
    for _ in range(n):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[rows].sum() > 0:
            draws.append(roc_auc_score(y[rows], score[rows]))
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def metrics(d, score):
    y = d["q995"].to_numpy()
    lo, hi = auc_interval(y, score, block_codes(d))
    daily = [roc_auc_score(y[rows], score[rows]) for rows in d.groupby("day").indices.values() if y[rows].sum() > 0]
    rank = pd.Series(score).groupby(d["day"].to_numpy()).rank(pct=True)
    result = {"AUC": roc_auc_score(y, score), "AUC_lo": lo, "AUC_hi": hi,
              "AP_lift": average_precision_score(y, score) / y.mean(),
              "day_mean": np.mean(daily), "day_min": np.min(daily), "day_max": np.max(daily),
              "within_day": roc_auc_score(y, rank)}

    # onset: more than 60 s after the previous high delay of the session
    high = d[d["q995"] == 1]
    gap = high.groupby("session")["t"].diff().dt.total_seconds()
    onset = high.index[~(gap <= 60)]
    for name, rows in (("onset", onset), ("continuation", high.index.difference(onset))):
        use = (d["q995"] == 0) | d.index.isin(rows)
        # not calculated for fewer than 10 high delays
        result[name] = roc_auc_score(y[use], score[use]) if len(rows) >= 10 else np.nan
    return result
