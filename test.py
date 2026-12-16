import sys

import pandas as pd
from convokit import Corpus, download

CORPUS_NAME = sys.argv[1] if len(sys.argv) > 1 else "supreme-corpus"
N_ROWS = 5

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)


def section(title):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


corpus = Corpus(filename=download(CORPUS_NAME))

section(f"Korpus: {CORPUS_NAME}")
corpus.print_summary_stats()

if corpus.meta:
    section("Korpus-Metadaten")
    for key, value in corpus.meta.items():
        print(f"{key}: {value}")

utterances = corpus.get_utterances_dataframe().drop(columns="vectors", errors="ignore")
speakers = corpus.get_speakers_dataframe().drop(columns="vectors", errors="ignore")
conversations = corpus.get_conversations_dataframe().drop(columns="vectors", errors="ignore")

for name, df in [
    ("Utterances", utterances),
    ("Speakers", speakers),
    ("Conversations", conversations),
]:
    section(f"{name}: {len(df)} Einträge, Spalten: {list(df.columns)}")
    print(df.head(N_ROWS))

section("Textlänge der Utterances (Wörter)")
print(utterances["text"].fillna("").str.split().str.len().describe())

section("Top 10 Speaker nach Anzahl Utterances")
print(utterances["speaker"].value_counts().head(10))

section("Beispiel-Konversation (erste 5 Utterances)")
convo = next(corpus.iter_conversations())
print(f"Conversation-ID: {convo.id}")
for utt in list(convo.iter_utterances())[:N_ROWS]:
    print(f"\n[{utt.speaker.id}] {utt.text[:300]}")
