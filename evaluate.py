from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
PAIRS_FILE = ROOT / "data" / "processed" / "pairs.parquet"
PRED_DIR = ROOT / "results" / "predictions"

LLM_SUBSET_SIZE = 1000
SEED = 42
N_BOOT = 1000
KEYS = ["case_id", "justice"]
COUNT_COLS = ["n_utts_pet", "n_utts_resp", "n_words_pet", "n_words_resp"]


def load_pairs():
    return pd.read_parquet(PAIRS_FILE)


def train_test(pairs):
    train = pairs[pairs["split"] == "train"].reset_index(drop=True)
    test = pairs[pairs["split"] == "test"].reset_index(drop=True)
    return train, test


def llm_subset(test):
    sizes = test.groupby("case_id").size().sort_index()
    order = np.random.default_rng(SEED).permutation(sizes.index.to_numpy())
    n_cases = int(np.searchsorted(sizes[order].cumsum().to_numpy(), LLM_SUBSET_SIZE)) + 1
    chosen = test[test["case_id"].isin(order[:n_cases])]
    return chosen.sort_values(KEYS)[KEYS].reset_index(drop=True)


def _class_stats(y, pred):
    tp = ((pred == 1) & (y == 1)).sum()
    tn = ((pred == 0) & (y == 0)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    return tp, tn, fp, fn


def _safe_div(a, b):
    return a / b if b else 0.0


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp, tn, fp, fn = _class_stats(y, pred)
    f1_pos = _safe_div(2 * tp, 2 * tp + fp + fn)
    f1_neg = _safe_div(2 * tn, 2 * tn + fn + fp)
    return {
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (_safe_div(tp, tp + fn) + _safe_div(tn, tn + fp)) / 2,
        "macro_f1": (f1_pos + f1_neg) / 2,
    }


def cluster_bootstrap(df, metric="balanced_accuracy", pred="pred", baseline=None,
                      n_boot=N_BOOT, seed=SEED):
    def stat(d):
        value = metrics(d["vote"], d[pred])[metric]
        return value - metrics(d["vote"], d[baseline])[metric] if baseline else value

    rows_per_case = list(df.groupby("case_id").indices.values())
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.integers(0, len(rows_per_case), len(rows_per_case))
        boot[b] = stat(df.iloc[np.concatenate([rows_per_case[i] for i in drawn])])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return stat(df), lo, hi


def _within_case_wins(df, p_col):
    wins, n_pairs = [], []
    for _, d in df.groupby("case_id"):
        pos = d.loc[d["vote"] == 1, p_col].to_numpy()
        neg = d.loc[d["vote"] == 0, p_col].to_numpy()
        if len(pos) and len(neg):
            diff = pos[:, None] - neg[None, :]
            wins.append((diff > 0).sum() + 0.5 * (diff == 0).sum())
            n_pairs.append(diff.size)
    return np.array(wins), np.array(n_pairs)


def within_case_auc(df, p_col, baseline=None, n_boot=N_BOOT, seed=SEED):
    wins, n_pairs = _within_case_wins(df, p_col)
    base = _within_case_wins(df, baseline)[0] if baseline else np.zeros_like(wins)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(wins), (n_boot, len(wins)))
    totals = n_pairs[drawn].sum(axis=1)
    boot = (wins[drawn].sum(axis=1) - base[drawn].sum(axis=1)) / totals
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (wins.sum() - base.sum()) / n_pairs.sum(), lo, hi, len(wins)


def fit_and_save(name, model, grid, train, test, features=None, n_jobs=-1):
    from sklearn.model_selection import GridSearchCV, GroupKFold

    X_train = train if features is None else train[features]
    X_test = test if features is None else test[features]
    search = GridSearchCV(model, grid, cv=GroupKFold(n_splits=5), scoring="balanced_accuracy", n_jobs=n_jobs)
    search.fit(X_train, train["vote"], groups=train["case_id"])
    print(f"{name}: best {search.best_params_}, CV balanced accuracy {search.best_score_:.3f}")
    best = search.best_estimator_
    save_predictions(name, test, best.predict(X_test), best.predict_proba(X_test)[:, 1])
    return best


def save_predictions(name, test, pred, p_pet=None):
    out = test[KEYS + ["vote"]].copy()
    out["pred"] = np.asarray(pred).astype("int8")
    out["p_pet"] = np.nan if p_pet is None else np.asarray(p_pet, dtype=float)
    assert out["pred"].isin([0, 1]).all()
    assert not out.duplicated(KEYS).any()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PRED_DIR / f"{name}.parquet", index=False)
    return out


def load_predictions(value="pred"):
    test = train_test(load_pairs())[1]
    wide = test.copy()
    for f in sorted(PRED_DIR.glob("*.parquet")):
        p = pd.read_parquet(f)[KEYS + [value]].rename(columns={value: f.stem})
        wide = wide.merge(p, on=KEYS, how="left")
    return wide


def summary(methods, baseline="count"):
    wide = load_predictions()
    subsets = {"test": wide, "llm_subset": wide.merge(llm_subset(wide), on=KEYS)}
    rows = []
    for subset, df in subsets.items():
        for m in methods:
            d = df.dropna(subset=[m])
            if len(d) < len(df):
                continue
            d = d.astype({m: int})
            row = {"method": m, "subset": subset, "n": len(d)}
            for metric in ["accuracy", "balanced_accuracy", "macro_f1"]:
                est, lo, hi = cluster_bootstrap(d, metric, pred=m)
                row[metric] = f"{est:.3f} [{lo:.3f}, {hi:.3f}]"
            if baseline and m != baseline:
                est, lo, hi = cluster_bootstrap(d.astype({baseline: int}), pred=m, baseline=baseline)
                row[f"Δ bal. acc. vs {baseline}"] = f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            rows.append(row)
    return pd.DataFrame(rows).fillna("")


def volume_alignment(df):
    fewer_to_pet = df["n_words_pet"] < df["n_words_resp"]
    return pd.Series(np.select(
        [(df["n_utts_pet"] == 0) | (df["n_utts_resp"] == 0),
         df["n_words_pet"] == df["n_words_resp"],
         fewer_to_pet.astype(int) == df["vote"]],
        ["one side only", "tie", "aligned"], "misaligned"), index=df.index)


def by_group(methods, column, metric="balanced_accuracy", keys=None):
    wide = load_predictions()
    if keys is not None:
        wide = wide.merge(keys[KEYS], on=KEYS)
    groups = wide.groupby(column(wide) if callable(column) else column)
    out = pd.DataFrame({m: groups.apply(lambda d, m=m: metrics(d["vote"], d[m])[metric], include_groups=False)
                        for m in methods if wide[m].notna().all()})
    out.insert(0, "n", groups.size())
    return out
