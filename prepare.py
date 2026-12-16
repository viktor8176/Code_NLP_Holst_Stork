import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CORPUS_DIR = Path.home() / ".convokit" / "saved-corpora" / "supreme-corpus"
ROOT = Path(__file__).parent
CACHE_FILE = ROOT / "cache" / "utterances.parquet"
OUT_DIR = ROOT / "data" / "processed"

MIN_YEAR = 1980
TEST_SIZE = 0.2
SEED = 42

PETITIONER, RESPONDENT = 1, 0

PROCEDURAL_SHORT = re.compile(
    r"case is submitted|hear arguments? (?:next|first|now|in)|minutes? remaining"
    r"|hear (?:now )?from (?:you|mr|ms|mrs|general|counsel)"
    r"|(?:^|[.,] )(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+) minutes?[.,]"
    r"|you may (?:proceed|resume|continue|begin)|time (?:has|is) expired|resume (?:there|here) at"
    r"|have anything further|have rebuttal",
    re.IGNORECASE,
)
PROCEDURAL_MAX_WORDS = 30
_NAME = r"[A-Z][\w'\-]+"
ONLY_ADDRESS = re.compile(
    rf"(?:(?:Thank you(?: very much)?|Very well|[Cc]ounsel|[Gg]entlemen|(?:Mr|Ms|Mrs)\.? {_NAME}"
    rf"|(?:General|Justice|Chief Justice)(?: {_NAME})?|Mr\. Solicitor General|Mr\. Chief Justice)"
    rf"[\s.,?!]*)+"
)


def load_utterances(use_cache=True):
    if use_cache and CACHE_FILE.exists():
        return pd.read_parquet(CACHE_FILE)

    print("Lese utterances.jsonl ein (einmalig, danach gecacht) ...")
    rows = []
    with open(CORPUS_DIR / "utterances.jsonl", encoding="utf-8") as f:
        for line in f:
            u = json.loads(line)
            m = u["meta"]
            rows.append((
                u["id"], u["conversation_id"], m["case_id"], u["speaker"],
                m["speaker_type"], m["side"], m["timestamp"], u["text"] or "",
            ))
    df = pd.DataFrame(rows, columns=[
        "id", "conversation_id", "case_id", "speaker", "speaker_type", "side", "timestamp", "text",
    ])
    df["side"] = df["side"].astype("Int8")
    df["n_words"] = df["text"].str.split().str.len().fillna(0).astype("int32")
    df["position"] = df.groupby("conversation_id").cumcount().astype("int32")

    CACHE_FILE.parent.mkdir(exist_ok=True)
    df.to_parquet(CACHE_FILE)
    return df


def load_conversations():
    with open(CORPUS_DIR / "conversations.json", encoding="utf-8") as f:
        raw = json.load(f)
    convs = pd.DataFrame([
        {"conversation_id": cid, "case_id": m["case_id"], "win_side": m["win_side"],
         "votes_side": m["votes_side"] or {}, "advocates": m["advocates"] or {}}
        for cid, m in raw.items()
    ])
    convs["year"] = convs["case_id"].str[:4].astype(int)
    return convs


def load_votes(convs):
    per_case = convs[convs["votes_side"].map(len) > 0].groupby("case_id")["votes_side"]
    inconsistent = per_case.agg(lambda vs: any(v != vs.iloc[0] for v in vs))
    assert not inconsistent.any(), f"votes_side widersprüchlich: {list(inconsistent[inconsistent].index)}"

    votes = pd.DataFrame(
        [(case_id, justice, int(vote))
         for case_id, vs in per_case.first().items() for justice, vote in vs.items()],
        columns=["case_id", "justice", "vote"],
    )
    votes["year"] = votes["case_id"].str[:4].astype(int)
    return votes


def case_split(case_id):
    h = int(hashlib.sha256(f"{SEED}:{case_id}".encode()).hexdigest()[:8], 16) / 16**8
    return "test" if h < TEST_SIZE else "train"


def is_procedural(text, n_words):
    return bool(
        (n_words <= PROCEDURAL_MAX_WORDS and PROCEDURAL_SHORT.search(text))
        or ONLY_ADDRESS.fullmatch(text)
    )


def build(use_cache=True):
    funnel = []

    def log(step, df, justice_col="speaker"):
        pairs = len(df[["case_id", justice_col]].drop_duplicates()) if justice_col else None
        funnel.append({"Schritt": step, "Äußerungen": len(df), "Fälle": df["case_id"].nunique(),
                       "Paare": pairs})

    utts = load_utterances(use_cache)
    utts = utts[utts["case_id"].str[:4].astype(int) >= MIN_YEAR].copy()
    log(f"Alle Äußerungen ab {MIN_YEAR}", utts, justice_col=None)

    utts = utts.sort_values(["conversation_id", "position"])
    adv_side = utts["side"].where(utts["speaker_type"] == "A")
    utts["addressed_side"] = adv_side.groupby(utts["conversation_id"]).ffill()

    j = utts[utts["speaker_type"] == "J"]
    log("nur Richter:innen", j)

    j = j[j["addressed_side"].isin([PETITIONER, RESPONDENT])].copy()
    log("an Petitioner oder Respondent gerichtet", j)

    j["text"] = j["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    j["n_words"] = j["text"].str.split().str.len().fillna(0).astype("int32")
    j = j[j["n_words"] > 0]
    procedural = [is_procedural(t, n) for t, n in zip(j["text"], j["n_words"])]
    j = j[~np.array(procedural, dtype=bool)]
    log("ohne prozedurale Äußerungen", j)

    votes = load_votes(load_conversations())
    votes = votes[votes["year"] >= MIN_YEAR]
    clean = votes[votes["vote"] != -1]
    split_size = clean.groupby("case_id")["vote"].agg(["sum", "count"])
    n_minority = np.minimum(split_size["sum"], split_size["count"] - split_size["sum"]).rename("n_minority")

    j = j.rename(columns={"id": "utt_id", "speaker": "justice"})
    j = j.merge(clean[["case_id", "justice", "vote", "year"]], on=["case_id", "justice"], how="inner")
    log("mit Votum (ohne -1, ohne recused)", j, justice_col="justice")

    j = j.merge(n_minority, left_on="case_id", right_index=True)

    cases = j["case_id"].unique()
    j["split"] = j["case_id"].map({c: case_split(c) for c in cases})

    utterances = j[[
        "utt_id", "conversation_id", "case_id", "justice", "position", "addressed_side",
        "text", "n_words", "vote", "year", "n_minority", "split",
    ]].astype({"addressed_side": "int8", "vote": "int8", "n_minority": "int8"}).reset_index(drop=True)

    pairs = build_pairs(utterances)

    voted = clean[clean["case_id"].isin(cases)]
    funnel.append({"Schritt": "Referenz: alle Voten in diesen Fällen", "Äußerungen": None,
                   "Fälle": voted["case_id"].nunique(), "Paare": len(voted)})

    check(utterances, pairs)
    funnel = pd.DataFrame(funnel).astype({"Äußerungen": "Int64", "Paare": "Int64"})
    return utterances, pairs, funnel


def build_pairs(utterances):
    keys = ["case_id", "justice"]
    u = utterances.sort_values(["conversation_id", "position"])
    pairs = u.groupby(keys)[["vote", "year", "n_minority", "split"]].first()
    for side, suffix in [(PETITIONER, "pet"), (RESPONDENT, "resp")]:
        s = u[u["addressed_side"] == side].groupby(keys)
        pairs[f"text_{suffix}"] = s["text"].agg(" ".join)
        pairs[f"n_utts_{suffix}"] = s.size()
        pairs[f"n_words_{suffix}"] = s["n_words"].sum()
    pairs = pairs.fillna({"text_pet": "", "text_resp": "", "n_utts_pet": 0, "n_utts_resp": 0,
                          "n_words_pet": 0, "n_words_resp": 0})
    count_cols = ["n_utts_pet", "n_utts_resp", "n_words_pet", "n_words_resp"]
    pairs[count_cols] = pairs[count_cols].astype("int32")
    return pairs.reset_index()[[
        "case_id", "justice", "text_pet", "text_resp", "n_utts_pet", "n_utts_resp",
        "n_words_pet", "n_words_resp", "vote", "year", "n_minority", "split",
    ]]


def check(utterances, pairs):
    assert utterances["vote"].isin([0, 1]).all()
    assert utterances["addressed_side"].isin([PETITIONER, RESPONDENT]).all()
    assert not utterances[["text", "vote", "addressed_side", "split"]].isna().any().any()
    assert (utterances.groupby("case_id")["split"].nunique() == 1).all(), "Fall in train UND test"
    assert ((pairs["n_utts_pet"] + pairs["n_utts_resp"]) > 0).all()
    assert not pairs.duplicated(["case_id", "justice"]).any()
    assert pairs[["n_utts_pet", "n_utts_resp"]].sum().sum() == len(utterances)


if __name__ == "__main__":
    utterances, pairs, funnel = build(use_cache="--no-cache" not in sys.argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    utterances.to_parquet(OUT_DIR / "utterances.parquet", index=False)
    pairs.to_parquet(OUT_DIR / "pairs.parquet", index=False)

    pd.set_option("display.width", 200)
    print(funnel.to_string(index=False))
    print(f"\n{len(utterances):,} Äußerungen und {len(pairs):,} Paare nach {OUT_DIR} geschrieben.")
    print("\nPaare pro Split und Votum (1 = für Petitioner):")
    print(pd.crosstab(pairs["split"], pairs["vote"], margins=True).to_string())
