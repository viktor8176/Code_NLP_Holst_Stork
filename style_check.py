import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import evaluate as ev

COUNT_COLS = ev.COUNT_COLS
REL_COLS = ["share_pet", "log_ratio", "share_pet_rel", "log_ratio_rel"]
C_LINEAR = {"lr__C": [0.01, 0.1, 1, 10]}
C_TFIDF = {"lr__C": [0.1, 0.3, 1, 3]}

FUNCTION_WORDS = frozenset(ENGLISH_STOP_WORDS) | {
    "didn", "doesn", "don", "isn", "wasn", "aren", "weren", "won", "wouldn", "couldn", "shouldn", "haven", "hasn",
    "well", "suppose", "really", "okay", "yes", "just", "right"}
_WORD = re.compile(r"(?u)\b\w\w+\b")


class FunctionWordAnalyzer:
    def __call__(self, text):
        words = _WORD.findall(text.lower())
        grams = [(w,) for w in words] + list(zip(words, words[1:]))
        return [" ".join(g) for g in grams if all(w in FUNCTION_WORDS for w in g)]


def tfidf(function_only=False):
    if function_only:
        return TfidfVectorizer(analyzer=FunctionWordAnalyzer(), min_df=5, sublinear_tf=True)
    return TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True)


class SideDifference(BaseEstimator, TransformerMixin):
    def __init__(self, function_only=False):
        self.function_only = function_only

    def fit(self, X, y=None):
        self.vec_ = tfidf(self.function_only).fit(pd.concat([X["text_pet"], X["text_resp"]]))
        return self

    def transform(self, X):
        return self.vec_.transform(X["text_resp"]) - self.vec_.transform(X["text_pet"])


def volume_features(df):
    out = pd.DataFrame(index=df.index)
    w_pet, w_resp = df["n_words_pet"], df["n_words_resp"]
    out["share_pet"] = (w_pet / (w_pet + w_resp)).fillna(0.5)
    out["log_ratio"] = np.log1p(w_resp) - np.log1p(w_pet)
    for c in ["share_pet", "log_ratio"]:
        out[c + "_rel"] = out[c] - out.groupby(df["case_id"])[c].transform("mean")
    return out


def volume_block():
    return make_pipeline(ColumnTransformer([("log", FunctionTransformer(np.log1p), COUNT_COLS),
                                            ("rel", "passthrough", REL_COLS)]), StandardScaler())


def justice_block():
    return OneHotEncoder(handle_unknown="ignore")


def lr():
    return LogisticRegression(class_weight="balanced", max_iter=5000)


def model(parts, grid):
    return Pipeline([("features", ColumnTransformer(parts)), ("lr", lr())]), grid


def models():
    vol = ("volume", volume_block(), COUNT_COLS + REL_COLS)
    jus = ("justice", justice_block(), ["justice"])
    side_tfidf = [("pet", tfidf(), "text_pet"), ("resp", tfidf(), "text_resp")]
    text_cols = ["text_pet", "text_resp"]
    return {
        "style_justice": model([jus], C_LINEAR),
        "style_count_rel_justice": model([vol, jus], C_LINEAR),
        "style_count_rel_tfidf_justice": model([vol, jus, *side_tfidf], C_TFIDF),
        "style_tfidf_diff": model([("diff", SideDifference(), text_cols)], C_TFIDF),
        "style_function_diff": model([("diff", SideDifference(function_only=True), text_cols)], C_TFIDF),
    }


NAMES = {
    "count": "Question counts",
    "count_rel": "Counts + relative volume",
    "tfidf": "TF-IDF n-grams (one vectorizer per side)",
    "tfidf_function": "TF-IDF, function words only",
    "style_justice": "Justice identity only",
    "style_count_rel_justice": "Counts + rel. volume + identity",
    "style_count_rel_tfidf_justice": "Counts + rel. volume + identity + TF-IDF",
    "style_tfidf_diff": "TF-IDF, difference of the sides",
    "style_function_diff": "Function words, difference of the sides",
}


def base_rates(train):
    rates = train.groupby("justice")["vote"].agg(["mean", "size"])
    rates = rates[rates["size"] >= 100]
    return rates


def stylometry(train, test, min_pairs=300):
    common = train["justice"].value_counts()
    common = common[common >= min_pairs].index
    tr, te = train[train["justice"].isin(common)], test[test["justice"].isin(common)]
    text = lambda d: d["text_pet"] + " " + d["text_resp"]
    clf = make_pipeline(tfidf(function_only=True), LogisticRegression(max_iter=5000, C=1.0))
    clf.fit(text(tr), tr["justice"])
    acc = float((clf.predict(text(te)) == te["justice"]).mean())
    majority = float(te["justice"].value_counts(normalize=True).max())
    return {"justices": len(common), "test_pairs": len(te), "accuracy": acc, "majority": majority}


def report(methods, baseline="count_rel"):
    pred, prob = ev.load_predictions("pred"), ev.load_predictions("p_pet")
    rows = []
    for m in methods:
        d = pred.astype({m: int, baseline: int})
        row = {"key": m, "method": NAMES[m], "bacc": ev.cluster_bootstrap(d, pred=m), "wc": ev.within_case_auc(prob, m)}
        if m != baseline:
            row["d_bacc"] = ev.cluster_bootstrap(d, pred=m, baseline=baseline)
            row["d_wc"] = ev.within_case_auc(prob, m, baseline=baseline)
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(t, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]"


def main():
    train, test = ev.train_test(ev.load_pairs())
    train = pd.concat([train, volume_features(train)], axis=1)
    test = pd.concat([test, volume_features(test)], axis=1)

    rates = base_rates(train)
    print(f"Anteil der Stimmen für den Petitioner pro Richter:in (train, >= 100 Paare, {len(rates)} Richter:innen): "
          f"min {rates['mean'].min():.3f}, max {rates['mean'].max():.3f}, SD {rates['mean'].std():.3f}")

    for name, (pipe, grid) in models().items():
        ev.fit_and_save(name, pipe, grid, train, test, n_jobs=2 if "tfidf" in name or "diff" in name else -1)

    methods = ["count_rel", "tfidf", "tfidf_function", *models()]
    rep = report(methods)
    prob = ev.load_predictions("p_pet")
    text_vs_identity = ev.within_case_auc(prob, "style_count_rel_tfidf_justice", baseline="style_count_rel_justice")
    sty = stylometry(train, test)

    pd.set_option("display.width", 220)
    show = rep[["method"]].copy()
    for c in ["bacc", "wc", "d_bacc", "d_wc"]:
        show[c] = rep[c].map(lambda t: fmt(t[:3], signed=c.startswith("d_")) if isinstance(t, tuple) else "–")
    print(show.to_string(index=False))
    print(f"\nWithin-case: identity + volume + TF-IDF vs. identity + volume: {fmt(text_vs_identity[:3], True)}")
    print(f"Stilometrie: Funktionswörter erkennen die Richter:in in {sty['accuracy']:.1%} der Test-Paare "
          f"({sty['justices']} Richter:innen, Mehrheitsklasse {sty['majority']:.1%})")

    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & Bal.\ acc. & $\Delta$ vs.\ counts + rel. & Within-case AUC & $\Delta$ vs.\ counts + rel. \\",
             r"\midrule"]
    for _, r in rep[~rep["key"].isin(["tfidf", "tfidf_function"])].iterrows():
        cells = [fmt(r["bacc"][:3]), fmt(r["d_bacc"][:3], True) if isinstance(r.get("d_bacc"), tuple) else "--",
                 fmt(r["wc"][:3]), fmt(r["d_wc"][:3], True) if isinstance(r.get("d_wc"), tuple) else "--"]
        lines.append(f"{r['method']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ev.ROOT / "tables" / "style_check.tex").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "base_rates": {"n_justices": len(rates), "min": rates["mean"].min(), "max": rates["mean"].max(),
                       "sd": rates["mean"].std()},
        "within_case_text_beyond_identity": list(text_vs_identity[:3]),
        "stylometry": sty,
        "rows": {r["key"]: {k: list(v[:3]) for k, v in r.items() if isinstance(v, tuple)} for _, r in rep.iterrows()},
    }
    (ev.ROOT / "results" / "style_check.json").write_text(json.dumps(summary, indent=2, default=float))
    write_numbers(summary)


def write_numbers(summary):
    rows = summary["rows"]

    def ci(t, signed=False):
        f = "{:+.3f}" if signed else "{:.3f}"
        return f"{f.format(t[0])} (CI $[{f.format(t[1])}, {f.format(t[2])}]$)"

    macros = {
        "styleRateMin": f"{summary['base_rates']['min']:.2f}",
        "styleRateMax": f"{summary['base_rates']['max']:.2f}",
        "styleJusticeWC": ci(rows["style_justice"]["wc"]),
        "styleTextBeyondIdentity": ci(summary["within_case_text_beyond_identity"], signed=True),
        "styleDiffWC": ci(rows["style_tfidf_diff"]["wc"]),
        "styleFunctionDiffWC": ci(rows["style_function_diff"]["wc"]),
        "styleFunctionDiffDelta": ci(rows["style_function_diff"]["d_wc"], signed=True),
        "styleDiffDelta": ci(rows["style_tfidf_diff"]["d_wc"], signed=True),
        "styleStylometry": f"{100 * summary['stylometry']['accuracy']:.0f}" + r"\%",
        "styleStylometryN": str(summary["stylometry"]["justices"]),
        "styleStylometryBase": f"{100 * summary['stylometry']['majority']:.0f}" + r"\%",
    }
    lines = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (ev.ROOT / "tables" / "style_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if "--numbers-only" in sys.argv:
        write_numbers(json.loads((ev.ROOT / "results" / "style_check.json").read_text()))
    else:
        main()
