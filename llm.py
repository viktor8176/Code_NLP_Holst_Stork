import hashlib
import json
import re

import numpy as np
import pandas as pd

import evaluate as ev

UTTS_FILE = ev.ROOT / "data" / "processed" / "utterances.parquet"
RAW_DIR = ev.ROOT / "results" / "llm_raw"
MAX_WORDS_PER_SIDE = 2000
DEV_SIZE = 30

SYSTEM_PROMPT = (
    "You are an expert on the U.S. Supreme Court. You will read everything one justice said to the lawyers "
    "of both parties during an oral argument. The petitioner is the party that appealed to the Supreme Court; "
    "the respondent is the party that won in the lower court. Predict how this justice voted in the case: "
    "for the petitioner or for the respondent. Justices routinely ask hard questions of both sides, so a "
    "critical question alone says little: compare how the justice treats the two sides. "
    "Base your prediction only on the justice's utterances shown. "
    "Names of lawyers and justices have been removed."
)
PROMPT_VERSION = 2

USER_TEMPLATE = """{first}

{second}

Which side did this justice vote for? Answer in JSON with
- "rationale": one or two short sentences explaining your prediction
- "vote": "petitioner" or "respondent"
- "p_petitioner": your probability (0 to 1) that the justice voted for the petitioner"""

SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "vote": {"type": "string", "enum": ["petitioner", "respondent"]},
        "p_petitioner": {"type": "number"},
    },
    "required": ["rationale", "vote", "p_petitioner"],
    "additionalProperties": False,
}

RATE_SYSTEM_PROMPT = (
    "You are an expert on the U.S. Supreme Court. You will read everything one justice said to the lawyers "
    "of both parties during an oral argument. The petitioner is the party that appealed to the Supreme Court; "
    "the respondent is the party that won in the lower court. Rate how sceptical the justice is of each "
    "side's position. Justices routinely ask hard questions of both sides, so judge the two sides relative "
    "to each other: which position does the justice seem to doubt, and which do they seem to accept? "
    "Base your rating only on the justice's utterances shown. Names of lawyers and justices have been removed."
)

RATE_TEMPLATE = """{first}

{second}

How sceptical is this justice of each side's position? Answer in JSON with
- "rationale": one or two short sentences comparing how the justice treats the two sides
- "scepticism_petitioner": an integer from 1 (clearly supportive) over 3 (neutral or merely probing) to 5 (clearly hostile)
- "scepticism_respondent": the same for the respondent
If the justice said nothing to one side, rate that side 3."""

RATE_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "scepticism_petitioner": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "scepticism_respondent": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    },
    "required": ["rationale", "scepticism_petitioner", "scepticism_respondent"],
    "additionalProperties": False,
}

IDENTIFY_SYSTEM_PROMPT = (
    "You are an expert on the U.S. Supreme Court. You will read everything one justice said to the lawyers "
    "of both parties during an oral argument. Names of lawyers and justices have been removed. Identify the "
    "case and the justice if you can. Only name a case or justice you actually recognise; otherwise answer "
    "\"unknown\". Do not guess from the topic alone."
)

IDENTIFY_TEMPLATE = """{first}

{second}

Do you recognise this oral argument? Answer in JSON with
- "case_name": the case name (e.g. "Smith v. Jones"), or "unknown"
- "year": the year of the argument, or 0 if unknown
- "justice": the surname of the justice speaking, or "unknown"
- "outcome_known": true if you know how this justice voted in this case, otherwise false"""

IDENTIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "case_name": {"type": "string"},
        "year": {"type": "integer"},
        "justice": {"type": "string"},
        "outcome_known": {"type": "boolean"},
    },
    "required": ["case_name", "year", "justice", "outcome_known"],
    "additionalProperties": False,
}

TASKS = {
    "vote": (SYSTEM_PROMPT, USER_TEMPLATE, SCHEMA),
    "rate": (RATE_SYSTEM_PROMPT, RATE_TEMPLATE, RATE_SCHEMA),
    "identify": (IDENTIFY_SYSTEM_PROMPT, IDENTIFY_TEMPLATE, IDENTIFY_SCHEMA),
}
TRAIN_SAMPLE_SIZE = 1000


def run_name(base, task="vote", flip=False, train=False):
    return base + ("" if task == "vote" else f"_{task}") + ("_flip" if flip else "") + ("_train" if train else "")


_NAME = r"[A-Z][A-Za-z'\-]+"
_JUSTICE = re.compile(rf"(?<!Mr\. )\b(?:Chief )?Justice {_NAME}(?:'s)?")
_COUNSEL = re.compile(rf"\b(?:(?:Mr|Ms|Mrs|Miss)\.? (?!Chief\b){_NAME}(?: {_NAME})?|General {_NAME}"
                      rf"|Mr\. Solicitor General)")


def anonymize(text):
    text = _JUSTICE.sub(lambda m: "a colleague's" if m.group().endswith("'s") else "a colleague", text)
    return _COUNSEL.sub("Counsel", text)


def _pet_first(case_id, justice):
    return int(hashlib.sha256(f"{ev.SEED}:{case_id}:{justice}".encode()).hexdigest()[:8], 16) % 2 == 0


def _side_block(label, utterances):
    tag = label.lower()
    if not utterances:
        return f"The justice said nothing to the {label}'s counsel.", False
    lines, words, truncated = [], 0, False
    for i, u in enumerate(utterances, 1):
        n = len(u.split())
        if words + n > MAX_WORDS_PER_SIDE:
            truncated = True
            break
        lines.append(f"{i}. {anonymize(u)}")
        words += n
    note = "\n[... further utterances omitted for length ...]" if truncated else ""
    body = "\n".join(lines) + note
    return f"The justice's utterances to the {label}'s counsel:\n<{tag}>\n{body}\n</{tag}>", truncated


def build_items(keys, task="vote", flip=False):
    utts = pd.read_parquet(UTTS_FILE).merge(keys[ev.KEYS], on=ev.KEYS)
    utts = utts.sort_values(["conversation_id", "position"])
    texts = utts.groupby(ev.KEYS + ["addressed_side"])["text"].agg(list)
    items = []
    for i, (case_id, justice) in enumerate(keys[ev.KEYS].itertuples(index=False)):
        blocks, truncated = {}, False
        for side, label in [(1, "Petitioner"), (0, "Respondent")]:
            blocks[side], cut = _side_block(label, texts.get((case_id, justice, side), []))
            truncated |= cut
        pet_first = _pet_first(case_id, justice) != flip
        first, second = (blocks[1], blocks[0]) if pet_first else (blocks[0], blocks[1])
        items.append({
            "custom_id": f"pair-{i:05d}", "case_id": case_id, "justice": justice,
            "pet_first": pet_first, "truncated": truncated,
            "system": TASKS[task][0], "schema": TASKS[task][2],
            "user": TASKS[task][1].format(first=first, second=second),
        })
    return items


def test_keys():
    return ev.llm_subset(ev.train_test(ev.load_pairs())[1])


def train_sample_keys():
    return ev.llm_subset(ev.train_test(ev.load_pairs())[0])


def keys_for(train=False):
    return train_sample_keys() if train else test_keys()


def dev_keys():
    train = ev.train_test(ev.load_pairs())[0].sort_values(ev.KEYS)
    return train.sample(n=DEV_SIZE, random_state=ev.SEED)[ev.KEYS].reset_index(drop=True)


def raw_path(name):
    return RAW_DIR / f"{name}.jsonl"


def read_raw(name):
    path = raw_path(name)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["custom_id"]: r for r in map(json.loads, f)}


def append_raw(name, item, response_text=None, error=None, **extra):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    record = {k: item[k] for k in ["custom_id", "case_id", "justice", "pet_first", "truncated"]}
    record.update(response=response_text, error=error, prompt_version=PROMPT_VERSION, **extra)
    with open(raw_path(name), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse(response_text):
    try:
        data = json.loads(response_text)
        pred = {"petitioner": 1, "respondent": 0}[data["vote"]]
        p = float(np.clip(float(data["p_petitioner"]), 0, 1))
        return pred, p
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def parse_rating(response_text):
    try:
        data = json.loads(response_text)
        return int(data["scepticism_petitioner"]), int(data["scepticism_respondent"])
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def ratings(name):
    raw = pd.DataFrame(read_raw(name).values())
    parsed = raw["response"].map(lambda r: parse_rating(r) if isinstance(r, str) else None)
    raw["ok"] = parsed.notna()
    raw["rate_pet"] = [p[0] if p else 3 for p in parsed]
    raw["rate_resp"] = [p[1] if p else 3 for p in parsed]
    return raw[ev.KEYS + ["pet_first", "ok", "rate_pet", "rate_resp"]]


def to_predictions(name, keys):
    raw = pd.DataFrame(read_raw(name).values())
    df = keys[ev.KEYS].merge(ev.train_test(ev.load_pairs())[1], on=ev.KEYS)
    df = df.merge(raw, on=ev.KEYS, how="left")
    parsed = df["response"].map(lambda r: parse(r) if isinstance(r, str) else None)
    failed = parsed.isna()
    majority = int(ev.train_test(ev.load_pairs())[0]["vote"].mode()[0])
    pred = [p[0] if p else majority for p in parsed]
    p_pet = [p[1] if p else 0.5 for p in parsed]
    ev.save_predictions(name, df, pred, p_pet)
    stats = {"pairs": len(df), "unusable": int(failed.sum()), "truncated": int(df["truncated"].fillna(False).sum()),
             "inconsistent (vote vs. p)": int(sum(1 for p in parsed if p and (p[0] == 1) != (p[1] >= 0.5)))}
    print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    return stats


def evaluate_dev(name, keys):
    raw = pd.DataFrame(read_raw(name).values())
    df = keys[ev.KEYS].merge(ev.load_pairs(), on=ev.KEYS).merge(raw, on=ev.KEYS)
    parsed = df["response"].map(lambda r: parse(r) if isinstance(r, str) else None)
    ok = parsed.notna()
    pred = parsed[ok].map(lambda p: p[0])
    print(f"{name}: {ok.sum()}/{len(df)} brauchbar, Trefferquote {(pred == df.loc[ok, 'vote']).mean():.2f}, "
          f"Anteil 'petitioner' {pred.mean():.2f} (wahr: {df['vote'].mean():.2f})")
    for r in df.loc[ok, "response"].head(3):
        print("  ", json.loads(r)["rationale"][:200])
