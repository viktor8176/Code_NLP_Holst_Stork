import evaluate as ev

BASELINE = "count_rel"

SUPERVISED = [
    ("count", "Question counts", "Volume"),
    ("count_rel", "Counts + relative volume", "Volume"),
    ("lexicon", "VADER lexicon", "Classical"),
    ("tfidf", "TF-IDF n-grams", "Classical"),
    ("count_rel_tfidf", "Counts + rel.\\ volume + TF-IDF", "Classical"),
    ("tfidf_function", "\\quad function words only", "Classical"),
    ("tfidf_content", "\\quad content words only", "Classical"),
    ("embeddings", "Sentence embeddings (mean)", "Embeddings"),
    ("emb_max", "Sentence embeddings (max)", "Embeddings"),
    ("finetuned", "Legal-BERT, fine-tuned", "Fine-tuned"),
    ("count_interrupt", "Counts + interruptions", "Other"),
]

LLMS = [
    ("count", "Question counts"),
    ("count_rel", "Counts + relative volume"),
    ("tfidf", "TF-IDF n-grams"),
    ("llama", "Llama 3.1 8B, vote"),
    ("claude", "Claude Opus 5.5, vote"),
    ("claude_rate", "Claude scepticism rating"),
]


def fmt(t, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]"


def rows(methods, pred, prob):
    out = []
    for m, name, *_ in methods:
        d = pred.astype({m: int, BASELINE: int})
        cells = [fmt(ev.cluster_bootstrap(d, pred=m)), fmt(ev.within_case_auc(prob, m)[:3])]
        if m == BASELINE:
            cells[1:1] = ["--"]
            cells.append("--")
        else:
            cells.insert(1, fmt(ev.cluster_bootstrap(d, pred=m, baseline=BASELINE), signed=True))
            cells.append(fmt(ev.within_case_auc(prob, m, baseline=BASELINE)[:3], signed=True))
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
        print(name, cells)
    return out


def table(lines):
    head = [r"\begin{tabular}{lcccc}", r"\toprule",
            r"& \multicolumn{2}{c}{Balanced accuracy} & \multicolumn{2}{c}{Within-case AUC} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Method & Estimate & $\Delta$ vs.\ counts + rel. & Estimate & $\Delta$ vs.\ counts + rel. \\", r"\midrule"]
    return "\n".join(head + lines + [r"\bottomrule", r"\end{tabular}"])


def main():
    pred, prob = ev.load_predictions("pred"), ev.load_predictions("p_pet")
    (ev.ROOT / "tables" / "core_results.tex").write_text(table(rows(SUPERVISED, pred, prob)), encoding="utf-8")

    subset = ev.llm_subset(pred)
    pred_sub, prob_sub = pred.merge(subset, on=ev.KEYS), prob.merge(subset, on=ev.KEYS)
    (ev.ROOT / "tables" / "core_llm.tex").write_text(table(rows(LLMS, pred_sub, prob_sub)), encoding="utf-8")


if __name__ == "__main__":
    main()
