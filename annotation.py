import ast
import json
import sys

import numpy as np
import pandas as pd

import evaluate as ev
import llm
import prepare

OUT = ev.ROOT / "results" / "annotation"
ERROR_SHEET = OUT / "error_codes_coder2.csv"
ADDRESSEE_SHEET = OUT / "addressee_sheet.csv"
ADDRESSEE_KEY = OUT / "addressee_key.csv"
MISALIGNED_SHEET = OUT / "misaligned_coder2.csv"
CLAUDE_SHEETS = {"coder1": OUT / "claude_errors_coder1.csv", "coder2": OUT / "claude_errors_coder2.csv"}
SUMMARY = OUT / "summary.json"

CATEGORIES = ["One side only", "Little text", "Friendly to the losing side", "Tough on the winning side",
              "No discernible tone", "Signal misread", "Other"]
ADDRESSEE_LABELS = ["petitioner", "respondent", "unclear", "not an advocate"]
MIS_CATEGORIES = ["Tone points to the vote", "Tough on the winning side", "Hard on both sides",
                  "No discernible tone", "Other"]
BLIND_SUFFIX = "_blind"
N_RANDOM, N_BOUNDARY = 50, 50
CONTEXT_BEFORE, CONTEXT_AFTER = 4, 3
BOUNDARY_WINDOW = 3


def error_sheet():
    sample = pd.read_csv(ev.ROOT / "results" / "error_sample.csv")
    codes = pd.read_csv(ev.ROOT / "results" / "error_codes.csv")[["method", "case_id", "justice"]]
    sheet = sample.merge(codes, on=["method", "case_id", "justice"])
    sheet = sheet.sample(frac=1, random_state=ev.SEED).reset_index(drop=True)
    sheet.insert(0, "item", np.arange(1, len(sheet) + 1))
    sheet["voted_for"] = sheet["vote"].map({1: "petitioner", 0: "respondent"})
    sheet["category"] = ""
    sheet["note"] = ""
    return sheet[["item", "method", "case_id", "justice", "voted_for", "n_words_pet", "n_words_resp",
                  "rationale", "text_pet", "text_resp", "category", "note"]]


def cohen_kappa(a, b, labels):
    a, b = pd.Categorical(a, labels), pd.Categorical(b, labels)
    table = pd.crosstab(a, b, dropna=False).reindex(index=labels, columns=labels, fill_value=0).to_numpy()
    n = table.sum()
    p_obs = np.trace(table) / n
    p_exp = (table.sum(0) * table.sum(1)).sum() / n ** 2
    return (p_obs - p_exp) / (1 - p_exp), p_obs


def agreement(codes_1, codes_2, categories):
    both = pd.DataFrame({"category_1": list(codes_1), "category_2": list(codes_2)})
    labels = [c for c in categories if c in set(both["category_1"]) | set(both["category_2"])]
    kappa, agree = cohen_kappa(both["category_1"], both["category_2"], labels)
    rng = np.random.default_rng(ev.SEED)
    boot = [cohen_kappa(*both.iloc[rng.integers(0, len(both), len(both))][["category_1", "category_2"]].T.to_numpy(),
                        labels)[0] for _ in range(ev.N_BOOT)]
    table = pd.crosstab(both["category_1"], both["category_2"]).reindex(index=labels, columns=labels, fill_value=0)
    return {"n": len(both), "agreement": agree, "kappa": kappa, "kappa_ci": list(np.nanpercentile(boot, [2.5, 97.5])),
            "boot_undefined": int(np.isnan(boot).sum()),
            "table": {"rows (coder 1)": labels, "cols (coder 2)": labels, "counts": table.to_numpy().tolist()}}


def _coded(sheet_file, column, allowed):
    sheet = pd.read_csv(sheet_file)
    sheet = sheet[sheet[column].fillna("").str.strip() != ""]
    unknown = set(sheet[column]) - set(allowed)
    if unknown:
        sys.exit(f"Unbekannte Werte in {sheet_file.name}: {unknown}")
    return sheet


def _agreement_variants(coder1, coder2, keys, column, categories):
    out = {}
    blind = column + BLIND_SUFFIX
    variants = [("final", column)]
    if blind in coder2:
        variants.insert(0, ("blind", blind))
    first = coder1[keys + ["category"]].rename(columns={"category": "coder1"})
    if "claude_suggestion" in coder2:
        variants.append(("claude_vs_coder1", "claude_suggestion"))
    for name, col in variants:
        second = coder2[keys + [col]].rename(columns={col: "coder2"}).dropna(subset=["coder2"])
        d = first.merge(second, on=keys)
        out[name] = agreement(d["coder1"], d["coder2"], categories) if len(d) else None
    return out


def evaluate_errors():
    coder2 = _coded(ERROR_SHEET, "category", CATEGORIES)
    if coder2.empty:
        return None
    coder1 = pd.read_csv(ev.ROOT / "results" / "error_codes.csv")
    return _agreement_variants(coder1, coder2, ["method", "case_id", "justice"], "category", CATEGORIES)


def evaluate_misaligned():
    coder2 = _coded(MISALIGNED_SHEET, "category", MIS_CATEGORIES)
    if coder2.empty:
        return None
    coder1 = pd.read_csv(ev.ROOT / "results" / "misaligned_codes.csv")
    return _agreement_variants(coder1, coder2, ["case_id", "justice"], "category", MIS_CATEGORIES)


def _speaker_label(row, justice_names, advocate_names):
    if row["speaker_type"] == "J":
        return f"JUSTICE {justice_names.get(row['speaker'], row['speaker']).split()[-1].upper()}"
    return f"ADVOCATE {advocate_names.get(row['speaker'], row['speaker'])}"


def addressee_sheet():
    utts = pd.read_parquet(prepare.OUT_DIR / "utterances.parquet")
    raw = prepare.load_utterances()
    raw = raw[raw["conversation_id"].isin(utts["conversation_id"].unique())].sort_values(["conversation_id", "position"])

    adv = raw[raw["speaker_type"] == "A"]
    switch = adv[adv["speaker"] != adv.groupby("conversation_id")["speaker"].shift()]
    switch_pos = switch.groupby("conversation_id")["position"].agg(list)

    def after_switch(r):
        return any(0 < r["position"] - p <= BOUNDARY_WINDOW for p in switch_pos.get(r["conversation_id"], []))

    pool = utts.sample(n=20000, random_state=ev.SEED)
    pool["boundary"] = pool.apply(after_switch, axis=1)
    random_part = pool.head(N_RANDOM).assign(stratum="random")
    rest = pool.iloc[N_RANDOM:]
    boundary_part = rest[rest["boundary"]].head(N_BOUNDARY).assign(stratum="after advocate switch")
    sample = pd.concat([random_part, boundary_part]).sample(frac=1, random_state=ev.SEED).reset_index(drop=True)

    with open(prepare.CORPUS_DIR / "speakers.json", encoding="utf-8") as f:
        justice_names = {sid: m["name"] for sid, m in json.load(f).items()}
    with open(prepare.CORPUS_DIR / "conversations.json", encoding="utf-8") as f:
        convs = json.load(f)

    by_conv = {cid: d.reset_index(drop=True) for cid, d in raw.groupby("conversation_id")}
    rows, key = [], []
    for i, r in sample.iterrows():
        conv = by_conv[r["conversation_id"]]
        advocates = convs[r["conversation_id"]]["advocates"]
        advocates = ast.literal_eval(advocates) if isinstance(advocates, str) else advocates
        names = {a: a.replace("_", " ").title() for a in advocates}
        sides = {1: "petitioner", 0: "respondent"}
        roster = "; ".join(f"{names[a]} = {sides.get(int(m['side']), 'unknown side')}" for a, m in advocates.items())
        at = conv.index[conv["position"] == r["position"]][0]
        ctx = conv.iloc[max(0, at - CONTEXT_BEFORE):at + CONTEXT_AFTER + 1]
        lines = []
        for j, c in ctx.iterrows():
            marker = ">>> " if j == at else "    "
            lines.append(f"{marker}{_speaker_label(c, justice_names, names)}: {c['text']}")
        rows.append({"item": i + 1, "case_id": r["case_id"], "advocates": roster, "context": "\n".join(lines),
                     "addressed": "", "note": ""})
        key.append({"item": i + 1, "utt_id": r["utt_id"], "stratum": r["stratum"],
                    "heuristic": sides[int(r["addressed_side"])]})
    return pd.DataFrame(rows), pd.DataFrame(key)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centre - half, centre + half


def _heuristic_accuracy(d, column):
    out = {"n_annotated": len(d), "labels": d[column].value_counts().to_dict()}
    for stratum, g in [("all", d), *d.groupby("stratum")]:
        clear = g[g[column].isin(["petitioner", "respondent"])]
        k = int((clear[column] == clear["heuristic"]).sum())
        out[stratum] = {"n_clear": len(clear), "correct": k, "accuracy": k / len(clear) if len(clear) else None,
                        "ci": list(wilson(k, len(clear))), "unclear_or_other": len(g) - len(clear)}
    return out


def evaluate_addressee():
    sheet = _coded(ADDRESSEE_SHEET, "addressed", ADDRESSEE_LABELS)
    if sheet.empty:
        return None
    d = sheet.merge(pd.read_csv(ADDRESSEE_KEY), on="item")
    out = {"final": _heuristic_accuracy(d, "addressed")}
    blind = "addressed" + BLIND_SUFFIX
    if blind in d and d[blind].notna().any():
        out["blind"] = _heuristic_accuracy(d[d[blind].notna()], blind)
    if "claude_suggestion" in d:
        out["claude"] = _heuristic_accuracy(d[d["claude_suggestion"].notna()], "claude_suggestion")
    return out


def misaligned_sheet():
    sample = pd.read_csv(ev.ROOT / "results" / "misaligned_sample.csv")
    sheet = sample.sample(frac=1, random_state=ev.SEED).reset_index(drop=True)
    sheet.insert(0, "item", np.arange(1, len(sheet) + 1))
    sheet["voted_for"] = sheet["vote"].map({1: "petitioner", 0: "respondent"})
    sheet["category"] = ""
    sheet["note"] = ""
    return sheet[["item", "case_id", "justice", "voted_for", "n_minority", "n_words_pet", "n_words_resp",
                  "text_pet", "text_resp", "category", "note"]]


def claude_error_sheet():
    sample = pd.read_csv(ev.ROOT / "results" / "error_sample.csv")
    sample = sample[(sample["method"] == "claude") & sample["auto"].fillna("").eq("")]
    sheet = sample.sample(frac=1, random_state=ev.SEED).reset_index(drop=True)
    sheet.insert(0, "item", np.arange(1, len(sheet) + 1))
    sheet["voted_for"] = sheet["vote"].map({1: "petitioner", 0: "respondent"})
    sheet["category"] = ""
    sheet["note"] = ""
    return sheet[["item", "method", "case_id", "justice", "voted_for", "n_words_pet", "n_words_resp",
                  "rationale", "text_pet", "text_resp", "category", "note"]]


def _codes(sheet_file, prefer_blind):
    sheet = _coded(sheet_file, "category", CATEGORIES)
    blind = "category" + BLIND_SUFFIX
    if prefer_blind and blind in sheet:
        sheet = sheet.assign(category=sheet[blind]).dropna(subset=["category"])
    return sheet


def evaluate_claude_errors():
    if not all(f.exists() for f in CLAUDE_SHEETS.values()):
        return None
    coder1 = _codes(CLAUDE_SHEETS["coder1"], prefer_blind=True)
    coder2 = pd.read_csv(CLAUDE_SHEETS["coder2"])
    coder2 = coder2[coder2["category"].fillna("").str.strip() != ""]
    if coder1.empty or coder2.empty:
        return None
    out = _agreement_variants(coder1, coder2, ["method", "case_id", "justice"], "category", CATEGORIES)
    sample = pd.read_csv(ev.ROOT / "results" / "error_sample.csv")
    auto = sample.loc[(sample["method"] == "claude") & sample["auto"].fillna("").ne(""), "auto"].value_counts()
    out["counts"] = {name: (pd.concat([codes, auto]).groupby(level=0).sum().reindex(CATEGORIES, fill_value=0)
                            .astype(int).to_dict())
                     for name, codes in [("coder1", coder1["category"].value_counts()),
                                         ("coder2_blind", _codes(CLAUDE_SHEETS["coder2"], True)["category"].value_counts())]}
    return out


def merge_claude_codes():
    codes_file = ev.ROOT / "results" / "error_codes.csv"
    codes = pd.read_csv(codes_file)
    if (codes["method"] == "claude").any():
        sys.exit("error_codes.csv enthält schon Codes für claude.")
    coder1 = _codes(CLAUDE_SHEETS["coder1"], prefer_blind=True)
    new = coder1[["method", "case_id", "justice", "category", "note"]]
    pd.concat([codes, new], ignore_index=True).to_csv(codes_file, index=False)
    print(f"{len(new)} Codes für claude nach {codes_file.name} übernommen")


def write_table(summary):
    def pct(x):
        return f"{100 * x:.0f}" + r"\%"

    lines = [r"\begin{tabular}{llrcc}", r"\toprule",
             r"Check & Comparison & $n$ & Agreement & Cohen's $\kappa$ [95\% CI] \\", r"\midrule"]
    for sheet, label in [("errors", "Error categories"), ("claude_errors", "Claude's errors"),
                         ("misaligned", "Misaligned pairs")]:
        variants = summary.get(sheet) or {}
        for key, comp in [("blind", r"coder 2 (blind) vs.\ coder 1"), ("final", r"coder 2 (final) vs.\ coder 1"),
                          ("claude_vs_coder1", r"Claude vs.\ coder 1")]:
            if sheet == "claude_errors" and key != "blind":
                continue
            v = variants.get(key)
            if v:
                lines.append(f"{label} & {comp} & {v['n']} & {pct(v['agreement'])} & "
                             f"{v['kappa']:.2f} [{v['kappa_ci'][0]:.2f}, {v['kappa_ci'][1]:.2f}]" + r" \\")
                label = ""
        lines.append(r"\addlinespace")
    addressee = summary.get("addressee") or {}
    addressee = addressee.get("blind") or addressee.get("final")
    if addressee:
        a = addressee["all"]
        lines.append(f"Addressee heuristic & coder 2 (blind) & {a['n_clear']} & {pct(a['accuracy'])} & "
                     f"[{pct(a['ci'][0])}, {pct(a['ci'][1])}]" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ev.ROOT / "tables" / "annotation.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["sheets"]:
        if ERROR_SHEET.exists() or ADDRESSEE_SHEET.exists():
            sys.exit("Bögen existieren schon; zum Neuerzeugen erst löschen (ausgefüllte Bögen gehen sonst verloren).")
        error_sheet().to_csv(ERROR_SHEET, index=False)
        sheet, key = addressee_sheet()
        sheet.to_csv(ADDRESSEE_SHEET, index=False)
        key.to_csv(ADDRESSEE_KEY, index=False)
        print(f"geschrieben: {ERROR_SHEET.name}, {ADDRESSEE_SHEET.name}, {ADDRESSEE_KEY.name}")
    elif sys.argv[1:] == ["misaligned-sheet"]:
        if MISALIGNED_SHEET.exists():
            sys.exit(f"{MISALIGNED_SHEET.name} existiert schon; zum Neuerzeugen erst löschen.")
        misaligned_sheet().to_csv(MISALIGNED_SHEET, index=False)
        print(f"geschrieben: {MISALIGNED_SHEET.name}")
    elif sys.argv[1:] == ["claude-sheets"]:
        if any(f.exists() for f in CLAUDE_SHEETS.values()):
            sys.exit("Bögen für Claudes Fehler existieren schon; zum Neuerzeugen erst löschen.")
        sheet = claude_error_sheet()
        for f in CLAUDE_SHEETS.values():
            sheet.to_csv(f, index=False)
        print(f"geschrieben: {', '.join(f.name for f in CLAUDE_SHEETS.values())} ({len(sheet)} Fehler)")
    elif sys.argv[1:] == ["claude-merge"]:
        merge_claude_codes()
    elif sys.argv[1:] == ["evaluate"]:
        summary = {"errors": evaluate_errors(), "addressee": evaluate_addressee(),
                   "misaligned": evaluate_misaligned() if MISALIGNED_SHEET.exists() else None,
                   "claude_errors": evaluate_claude_errors()}
        SUMMARY.write_text(json.dumps(summary, indent=2, default=float))
        write_table(summary)
        print(json.dumps(summary, indent=2, default=float))
    else:
        sys.exit("Aufruf: python annotation.py sheets | misaligned-sheet | claude-sheets | evaluate | claude-merge")


if __name__ == "__main__":
    main()
