# Verraten Supreme-Court-Richter:innen ihr Votum durch den Ton ihrer Fragen?

> **Do Supreme Court justices reveal their votes through the tone of their questions?**

NLP-Projekt im Kurs *Selected Aspects in Data Science und Artificial Intelligence / Natural Language Processing* (5. Semester, Dr. Oliver R. Sampson). Team: Viktor Holst & Daniel Stork. Dieser Ordner enthält den Code zum Paper. Das Paper selbst (Englisch) wird separat abgegeben.

Diese README geht vom Groben ins Detail: erst Idee und Vorgehen, dann Aufbau des Ordners und Reproduktion, danach die einzelnen Bausteine im Detail. Die Ergebnisse stehen gesammelt im [letzten Abschnitt](#ergebnisse-in-kürze).

---

## Inhalt

1. [Worum es geht](#worum-es-geht)
2. [Vorgehen auf einen Blick](#vorgehen-auf-einen-blick)
3. [Aufbau des Ordners](#aufbau-des-ordners)
4. [Reproduktion](#reproduktion)
5. [Im Detail: Daten und Aufbereitung](#im-detail-daten-und-aufbereitung)
6. [Im Detail: Aufgabe und Evaluationsrahmen](#im-detail-aufgabe-und-evaluationsrahmen)
7. [Im Detail: Methoden](#im-detail-methoden)
8. [Im Detail: Evaluation, Fehleranalyse, Tabellen und Abbildungen](#im-detail-evaluation-fehleranalyse-tabellen-und-abbildungen)
9. [Grenzen und Stand](#grenzen-und-stand)
10. [Ergebnisse in Kürze](#ergebnisse-in-kürze)

---

## Worum es geht

In der mündlichen Verhandlung (*oral argument*) des US Supreme Court stellen die Richter:innen den Anwält:innen beider Parteien Fragen. Einige Wochen später stimmen sie für eine der beiden Seiten: für den *Petitioner* (die Partei, die vor den Supreme Court gezogen ist) oder für den *Respondent* (die Partei, die in der Vorinstanz gewonnen hat).

Aus der Literatur ist bekannt, dass die *Menge* der Fragen etwas verrät: Wer mehr gefragt wird, verliert eher (Johnson et al. 2009, Epstein et al. 2010). Dieses Projekt fragt, ob darüber hinaus auch der **Ton** der Fragen das Votum verrät, also *wie* gefragt wird und nicht nur *wie viel*.

Dazu sagen wir für jedes Paar aus Fall und Richter:in das Votum aus den Äußerungen an jede Seite vorher und vergleichen mehrere NLP-Methoden auf genau dieser Aufgabe. Die reine Fragemenge dient dabei als Referenz: Eine Textmethode beantwortet die Forschungsfrage nur, wenn sie mehr erkennt als die Zählung.

---

## Vorgehen auf einen Blick

### Zwei Quellen und ein Join

Datenquelle ist das [ConvoKit *Supreme Court Oral Arguments Corpus*](https://convokit.cornell.edu/documentation/supreme.html) (Cornell).

| Teil | Inhalt | Rolle |
|---|---|---|
| **Unstrukturiert** | Transkripte der mündlichen Verhandlungen, jede Äußerung mit Sprecher:in und (bei Anwält:innen) vertretener Seite | Text, der analysiert wird |
| **Strukturiert** | `votes_side`: das Votum jeder Richterin und jedes Richters pro Fall | Labels (Ground Truth) |

Join-Schlüssel ist **(Fall, Richter:in)**. Die Labels stammen aus den Metadaten, es ist also kein manuelles Labeln nötig (Validierungsroute B, *External Ground Truth*).

### Methodenvergleich auf derselben Aufgabe

Gleicher Split, gleiche Metrik, gleiche Konfidenzintervalle für alle Methoden:

```
Referenz        Klassisch             Embeddings / Fine-Tuning   LLM
─────────       ──────────────        ────────────────────────   ─────────────────────
Mehrheitsklasse VADER-Lexikon         Sentence-Embeddings        Llama 3.1 8B (lokal)
Fragemenge      TF-IDF-n-Gramme       (all-mpnet-base-v2)        Claude Opus 5.5 (API)
                                      Legal-BERT, fine-getunt
```

### CRISP-DM

Projekt und Paper folgen dem CRISP-DM-Modell. Jede Phase hat ihren Platz im Code:

| Phase | Inhalt | Dateien |
|---|---|---|
| 1. Business Understanding | Forschungsfrage, Motivation, Literatur | Paper, Abschnitt 1–2 |
| 2. Data Understanding | Korpus kennenlernen: Transkripte, Seitenzuordnung, `votes_side` | `01_exploration.ipynb` |
| 3. Data Preparation | Adressat bestimmen, bereinigen, joinen, Train/Test-Split | `prepare.py` (Begründungen in `01_exploration.ipynb`) |
| 4. Modeling | Methoden trainieren bzw. abfragen | `02_baselines.ipynb`, `03_embeddings.ipynb`, `finetune.py`, `llm.py`, `llm_ollama.py`, `llm_claude.py` |
| 5. Evaluation | Vergleich, Thema-vs.-Ton-Test, Fehleranalyse, Paare mit abweichender Fragemenge; Robustheit, Ablationen, Memorization, Stil und Identität, zweite Annotation | `evaluate.py`, `04_evaluation.ipynb`, `05_deeper_analysis.ipynb`, `style_check.py`, `core_tables.py`, `annotation.py`, `annotation_app.py` |
| 6. Deployment | Tabellen und Abbildungen für Paper und Präsentation | `tables/`, `figures/` |

### Datenfluss

```
ConvoKit-Korpus (~/.convokit/saved-corpora/supreme-corpus)
        │
        ▼
  prepare.py ───────────────► data/processed/utterances.parquet   (eine Zeile pro Richter-Äußerung)
        │                     data/processed/pairs.parquet        (eine Zeile pro Fall × Richter:in)
        ▼
  02_baselines.ipynb    ─┐
  03_embeddings.ipynb   ─┼──► results/predictions/<methode>.parquet
  llm_ollama.py / llm_claude.py ─┘        (+ Rohantworten in results/llm_raw/)
        │
        ▼
  04_evaluation.ipynb ──────► tables/*.tex, figures/*.pdf   (einzelne Tabellen auch aus 02_baselines.ipynb)
  05_deeper_analysis.ipynb ─► weitere Vorhersagen, Tabellen und Abbildungen (Robustheit, LLM-Varianten)
  style_check.py, core_tables.py, annotation.py ─► weitere Tabellen in tables/
```

Alle Methoden nutzen dabei den gemeinsamen Evaluationsrahmen in `evaluate.py`.

---

## Aufbau des Ordners

```
.
├── README.md                 diese Datei
├── requirements.txt          gepinnte Pakete (Python 3.13)
├── .env.example              Vorlage für den API-Key (nur für llm_claude.py)
│
├── prepare.py                Phase 3: Aufbereitung und Join
├── evaluate.py               gemeinsamer Evaluationsrahmen für alle Methoden
├── llm.py                    gemeinsamer LLM-Baustein: Prompt, Anonymisierung, Parsing
├── llm_ollama.py             LLM lokal (Llama 3.1 8B über Ollama)
├── llm_claude.py             LLM über die Claude-API (Message Batches)
├── finetune.py               Fine-Tuning von Legal-BERT-small als Cross-Encoder
├── style_check.py            Gegenprobe: Ton oder Sprechstil bzw. Identität der Richter:in?
├── core_tables.py            Kerntabellen gegen die starke Mengen-Baseline
├── annotation.py             Bögen für die zweite Annotation erzeugen und auswerten
├── annotation_app.py         Browser-Oberfläche zum Ausfüllen der Bögen (mit annotation_app.html)
├── annotation_app.html
├── test.py                   Hilfsskript: Übersicht über ein ConvoKit-Korpus im Terminal
│
├── 01_exploration.ipynb      Data Understanding und Begründung der Aufbereitung
├── 02_baselines.ipynb        Referenzen und klassische Methoden (Zählung, VADER, TF-IDF)
├── 03_embeddings.ipynb       Sentence-Embeddings
├── 04_evaluation.ipynb       Vergleich, Within-Case-Test, Fehleranalyse, Export der Tabellen und Abbildungen
├── 05_deeper_analysis.ipynb  Robustheit, Ablationen, Embedding-Diagnose, LLM-Varianten, Memorization
│
├── results/
│   ├── predictions/          Test-Vorhersagen jeder Methode (eine Parquet-Datei pro Methode)
│   ├── llm_raw/              Rohantworten der LLMs als JSONL (Test-Teilmenge und Dev-Läufe)
│   ├── error_sample.csv      Stichprobe falsch vorhergesagter Paare mit Text, für die Fehleranalyse
│   ├── error_codes.csv       manuell vergebene Fehlerkategorie pro Fehler
│   ├── misaligned_sample.csv Stichprobe von Paaren, in denen Fragemenge und Votum auseinanderlaufen
│   ├── misaligned_codes.csv  manuell vergebene Kategorie pro abweichendem Paar
│   ├── finetune_log.json     Verlauf des Fine-Tunings (Validierung pro Epoche)
│   ├── style_check.json      Kennzahlen aus style_check.py
│   └── annotation/           Bögen der zweiten Annotation, Schlüssel und Anleitung (README.md)
│
├── tables/                   LaTeX-Tabellen, erzeugt von den Notebooks und Skripten
└── figures/                  Abbildungen (PDF), erzeugt von 04_evaluation.ipynb und 05_deeper_analysis.ipynb
```

**Nicht enthalten**, aber beim Ausführen lokal erzeugt:

| Ordner / Datei | Inhalt | Erzeugt von |
|---|---|---|
| `data/processed/` | `utterances.parquet`, `pairs.parquet` | `prepare.py` |
| `cache/` | eingelesene Rohäußerungen (`utterances.parquet`) und die MPNet-Embeddings aller Äußerungen (ca. 1 GB) | `prepare.py`, `03_embeddings.ipynb` |
| `venv/` | virtuelle Python-Umgebung | `python -m venv venv` |
| `.env` | `ANTHROPIC_API_KEY` | Kopie von `.env.example` |

Die Vorhersagen in `results/predictions/` und die LLM-Rohantworten in `results/llm_raw/` liegen bei, weil die LLM-Läufe teuer bzw. langsam zu wiederholen sind.

---

## Reproduktion

Python 3.13 mit einem venv im Projektordner. Pakete werden über `python -m pip` installiert, nicht über das `pip`-Skript.

### Setup

```bash
python -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -c "from convokit import download; download('supreme-corpus')"   # Korpus nach ~/.convokit
```

### Pipeline

```bash
# Phase 2 + 3: Daten
venv/bin/python prepare.py                     # -> data/processed/ (beim 1. Mal ca. 1-2 min, danach Cache)
venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace 01_exploration.ipynb

# Phase 4: Methoden
venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace 02_baselines.ipynb
venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace 03_embeddings.ipynb   # ca. 1 h (GPU/MPS)

# LLM lokal
brew install ollama && launchctl setenv OLLAMA_NUM_PARALLEL 4 && brew services restart ollama
ollama pull llama3.1:8b
venv/bin/python llm_ollama.py                  # ca. 1 h mit 4 parallelen Anfragen, fortsetzbar

# LLM über die API (optional)
cp .env.example .env                           # API-Key eintragen
venv/bin/python llm_claude.py --dry-run        # ohne Key: Beispiel-Prompt und Kostenschätzung
venv/bin/python llm_claude.py                  # Batch-API, ca. 4 $ pro Lauf
venv/bin/python llm_claude.py --flip           # umgedrehte Reihenfolge der Seiten
venv/bin/python llm_claude.py --rate           # Skepsis-Rating pro Seite (Test-Teilmenge)
venv/bin/python llm_claude.py --rate --train   # Skepsis-Rating auf einer Train-Stichprobe (Kalibrierung)
venv/bin/python llm_claude.py --identify       # Memorization-Test
venv/bin/python llm_ollama.py --flip; venv/bin/python llm_ollama.py --rate; venv/bin/python llm_ollama.py --rate --train

# Fine-Tuning (ca. 1 h pro Epoche auf einem M4, fortsetzbar)
venv/bin/python finetune.py

# Fallnamen für den Memorization-Test (cases.jsonl des ConvoKit-Korpus)
mkdir -p ~/.convokit/supreme-cases && curl -L -o ~/.convokit/supreme-cases/cases.jsonl \
  https://zissou.infosci.cornell.edu/convokit/datasets/supreme-corpus/cases.jsonl

# Phase 5 + 6: Evaluation, Tabellen und Abbildungen
venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace 04_evaluation.ipynb
venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace 05_deeper_analysis.ipynb   # braucht cache/ (Embeddings)
venv/bin/python style_check.py                 # Stil und Identität -> tables/style_check.tex, tables/style_numbers.tex
venv/bin/python core_tables.py                 # -> tables/core_results.tex, tables/core_llm.tex
```

### Abkürzung

Wer nur Evaluation, Tabellen und Abbildungen neu erzeugen will, braucht die teuren Schritte nicht: Alle Vorhersagen liegen in `results/`. Es reichen Setup, `prepare.py` (für `data/processed/pairs.parquet`) und `04_evaluation.ipynb`.

### Weitere Aufrufe

| Aufruf | Zweck |
|---|---|
| `python prepare.py --no-cache` | Rohdaten neu einlesen statt aus `cache/` |
| `python llm_ollama.py --dev` | 30 Train-Paare zur Prompt-Entwicklung (`results/llm_raw/llama_dev.jsonl`) |
| `python test.py [korpus]` | Übersicht über ein ConvoKit-Korpus (Standard: `supreme-corpus`) |
| `python llm_ollama.py --rate --dev` | Skepsis-Rating auf den 30 Dev-Paaren (Plausibilitätsprüfung) |
| `python annotation.py sheets` | Bögen der zweiten Annotation erzeugen (`results/annotation/`) |
| `python annotation_app.py` | Browser-Oberfläche zum Ausfüllen der Bögen (Port 8765, änderbar über `PORT`) |
| `python annotation.py evaluate` | ausgefüllte Bögen auswerten: Cohens Kappa, Trefferquote der Adressaten-Heuristik |
| `python style_check.py --numbers-only` | nur `tables/style_numbers.tex` aus `results/style_check.json` neu schreiben |

---

## Im Detail: Daten und Aufbereitung

**Dateien:** `prepare.py` (Code), `01_exploration.ipynb` (Begründung jeder Entscheidung)

### Rohdaten

`prepare.py` liest die Korpusdateien direkt als JSON ein. Das ist deutlich schneller und sparsamer als `convokit.Corpus`.

- `utterances.jsonl`: eine Zeile pro Äußerung mit `case_id`, `conversation_id`, Sprecher:in, `speaker_type` (`J` = Richter:in, `A` = Anwält:in), `side` (vertretene Seite) und Text. Das Ergebnis wird in `cache/utterances.parquet` gecacht.
- `conversations.json`: Metadaten pro Verhandlung, darunter `votes_side` (Votum pro Richter:in), `win_side` und `advocates`. Ein Fall kann mehrere Verhandlungen haben; `load_votes()` prüft, dass deren `votes_side` übereinstimmen.

### Aufbereitungsschritte

`build()` protokolliert jeden Filterschritt in einer Trichter-Tabelle (`tables/funnel.tex`).

1. **Zeitraum ab 1980** (`MIN_YEAR`). Vor 1980 ist für einen großen Teil der Anwalts-Äußerungen unbekannt, welche Seite sie vertreten (`01_exploration.ipynb`, Abschnitt 2; Abbildung `figures/side_unknown.pdf`).
2. **Adressat bestimmen.** Das Korpus sagt nicht, an wen eine Frage geht. Jede Richter-Äußerung bekommt deshalb die Seite der *zuletzt sprechenden Anwält:in* in derselben Sitzung (forward fill, nur vorwärts). Äußerungen vor der ersten Anwält:in fallen weg.
3. **Nur Richter:innen**, nur Äußerungen an Petitioner oder Respondent.
4. **Prozedurale Äußerungen entfernen.** Aufrufen des Falls, Zeitansagen, Überleitungen („we'll hear from you“) und reine Anreden („Thank you, counsel.“) über zwei reguläre Ausdrücke: `PROCEDURAL_SHORT` greift nur bei kurzen Äußerungen (≤ 30 Wörter), damit echte Fragen erhalten bleiben; `ONLY_ADDRESS` erkennt Äußerungen, die nur aus Dank und Anrede bestehen. Dieser Filter ist ein Ergebnis einer CRISP-DM-Iteration: Ein erstes TF-IDF-Modell hatte solche Überleitungen des Chief Justice gelernt.
5. **Join mit dem Votum** (inner join auf `case_id` × Richter:in). Unklare Voten (`-1`) und befangene Richter:innen fallen weg. Pro Fall wird zusätzlich `n_minority` berechnet (Größe der unterlegenen Gruppe: 0 = einstimmig, 4 = 5:4).
6. **Train/Test-Split pro Fall** (80/20). Die Zuordnung kommt aus einem SHA-256-Hash der `case_id` mit festem Seed. Anders als ein Zufallszug über die gefilterte Fallliste bleibt sie gleich, wenn sich ein Filter ändert. Ein Fall liegt immer komplett in Train oder Test.
7. **Konsistenzprüfungen** in `check()`: keine fehlenden Werte, kein Fall in beiden Splits, keine doppelten Paare, Summe der Äußerungen stimmt.

### Ausgabe

| Datei | Zeile | Wichtige Spalten |
|---|---|---|
| `data/processed/utterances.parquet` | eine Richter-Äußerung | `utt_id`, `conversation_id`, `case_id`, `justice`, `position`, `addressed_side`, `text`, `n_words`, `vote`, `year`, `n_minority`, `split` |
| `data/processed/pairs.parquet` | ein Paar (Fall, Richter:in) | `case_id`, `justice`, `text_pet`, `text_resp`, `n_utts_pet`, `n_utts_resp`, `n_words_pet`, `n_words_resp`, `vote`, `year`, `n_minority`, `split` |

Kodierung: `vote = 1` heißt „für den Petitioner“, `0` „für den Respondent“; `addressed_side` analog. In `pairs.parquet` sind die Äußerungen an jede Seite in Gesprächsreihenfolge zu einem Text verbunden.

Umfang nach der Aufbereitung: 338.678 Äußerungen in 3.447 Fällen (1980–2019), also 24.372 Paare, davon 19.471 Paare (2.755 Fälle) im Training und 4.901 Paare (692 Fälle) im Test.

---

## Im Detail: Aufgabe und Evaluationsrahmen

**Datei:** `evaluate.py`

### Aufgabe

Für jedes Paar (Fall, Richter:in) wird das Votum (Petitioner oder Respondent) aus den Äußerungen an jede der beiden Seiten vorhergesagt. Die Identität der Richter:in ist bewusst **kein** Feature: Sie würde über die Ideologie die Trefferquote erhöhen, aber eine andere Frage beantworten.

### Metriken und Unsicherheit

- **Balanced Accuracy** ist die Hauptmetrik, weil die Mehrheit der Voten auf den Petitioner fällt. Accuracy und Macro-F1 werden zusätzlich berichtet (`metrics()`).
- **Konfidenzintervalle per Cluster-Bootstrap über Fälle** (`cluster_bootstrap()`, 1.000 Ziehungen). Paare desselben Falls sind korreliert, deshalb werden ganze Fälle gezogen. Differenzen zwischen zwei Methoden werden *gepaart* geschätzt, also auf denselben gezogenen Fällen.

### Thema oder Ton? Der Within-Case-Test

Ein Modell könnte das Votum auch über das *Thema* eines Falls erraten (manche Fallarten gewinnt meist der Petitioner). `within_case_auc()` schließt das aus: Es vergleicht nur Richter:innen **desselben** Falls, von denen eine für und eine gegen den Petitioner gestimmt hat, und zählt, wie oft die Methode der ersten die höhere Petitioner-Wahrscheinlichkeit gibt. Das Thema ist für beide gleich; ein Wert von 0,5 heißt also: kein personenbezogenes Signal. Auch hier gibt es einen gepaarten Vergleich gegen die Zählung.

### LLM-Teilmenge

Lokale LLM-Inferenz ist langsam. `llm_subset()` wählt deshalb eine feste Teilmenge aus **ganzen** Test-Fällen in zufälliger Reihenfolge, bis mindestens 1.000 Paare erreicht sind (139 Fälle, 1.002 Paare). Ganze Fälle, damit der Within-Case-Test auch für die LLMs genug Vergleiche hat. Alle anderen Methoden werden zusätzlich auf dieser Teilmenge berichtet.

### Bausteine

| Funktion | Zweck |
|---|---|
| `load_pairs()`, `train_test()` | Paare laden und nach `split` trennen |
| `fit_and_save(name, model, grid, …)` | Grid-Search auf Train (5-fach `GroupKFold` nach Fall, Balanced Accuracy), Refit, Vorhersage auf Test, speichern |
| `save_predictions()` | schreibt `results/predictions/<name>.parquet` mit `case_id`, `justice`, `vote`, `pred`, `p_pet` |
| `load_predictions()` | alle Methoden als breite Tabelle (eine Spalte pro Methode) |
| `summary(methods)` | Metriken mit Intervall auf Test-Set und LLM-Teilmenge plus Δ zur Zählung |
| `by_group(methods, column)` | Metrik pro Untergruppe (z. B. `n_minority`) für die Fehleranalyse |
| `volume_alignment(df)` | passt die Fragemenge zum Votum? `aligned`, `misaligned` (mehr Wörter an die Seite, für die gestimmt wird), `one side only`, `tie` |

---

## Im Detail: Methoden

### Überblick

Alle überwachten Modelle sind logistische Regressionen mit `class_weight="balanced"`. Die Regularisierungsstärke `C` wird per `fit_and_save()` nur auf dem Training getunt.

| Methode | Datei | Features | Vorhersage-Datei |
|---|---|---|---|
| Mehrheitsklasse | `02_baselines.ipynb` | keine | `majority.parquet` |
| Fragemenge (Referenz) | `02_baselines.ipynb` | log(1+x) der Anzahl Äußerungen und Wörter pro Seite (4) | `count.parquet` |
| VADER-Lexikon | `02_baselines.ipynb` | mittlere neg/pos/compound-Werte pro Seite und deren Differenzen (9); nicht befragte Seite = neutral, das Modell sieht also nur Ton, keine Menge | `lexicon.parquet` |
| TF-IDF-n-Gramme | `02_baselines.ipynb` | Uni- und Bigramme, min. Dokumenthäufigkeit 5, sublineare TF, **ein Vectorizer pro Seite** (ca. 167k) | `tfidf.parquet` |
| Sentence-Embeddings | `03_embeddings.ipynb` | `all-mpnet-base-v2` pro Äußerung, gemittelt pro Seite: [ē_pet, ē_resp, ē_resp − ē_pet] (2.304) | `embeddings.parquet` |
| Kombinationen | `02_baselines.ipynb`, `03_embeddings.ipynb` | Zählung + jeweilige Textrepräsentation, um zu prüfen, ob Text *über* die Menge hinaus etwas beiträgt | `count_lexicon`, `count_tfidf`, `count_embeddings` |
| Llama 3.1 8B, zero-shot | `llm_ollama.py` | Prompt aus `llm.py` | `llama.parquet` |
| Claude Opus 5.5, zero-shot | `llm_claude.py` | derselbe Prompt | `claude.parquet` |
| Legal-BERT-small, fine-getunt | `finetune.py` | Cross-Encoder: `[CLS] an Petitioner [SEP] an Respondent [SEP]`, max. 512 Tokens | `finetuned.parquet` |
| Robustheits-Varianten | `05_deeper_analysis.ipynb` | relative Fragemenge, TF-IDF nur Funktions- bzw. Inhaltswörter, Embedding-Varianten, Unterbrechungen, LLM-Varianten | `count_rel`, `count_rel_tfidf`, `tfidf_function`, `tfidf_content`, `emb_demeaned`, `emb_max`, `emb_utt`, `interrupt`, `count_interrupt`, `*_both`, `*_rate`, `count_*_rate` |

Warum ein Vectorizer pro Seite: So kann das Modell lernen, dass dieselbe Formulierung an den Petitioner etwas anderes bedeutet als an den Respondent.

Warum die Standard-Tokenisierung, obwohl sie `?`, `--` und `...` verwirft: Eine Variante, die diese Zeichen als Tokens behält, bringt in der Cross-Validation auf `train` nichts (0,648 gegen 0,648; `02_baselines.ipynb`, Abschnitt 3.1). Außerdem sind die Zeichen teils Transkriptionskonvention: `...` kommt ab 2010 nicht mehr vor. Die Variante wurde bewusst nicht auf dem Test-Set ausgewertet und steht im Paper unter Threats to Validity.

Warum Embeddings pro Äußerung: Eine ganze Seite eines Paares ist oft länger als das Eingabelimit des Encoders, eine einzelne Äußerung fast nie. Die Embeddings werden in `cache/` zwischengespeichert.

### LLMs

**Gemeinsamer Baustein `llm.py`.** Beide LLMs bekommen exakt dieselben Eingaben:

- **Eingabe:** die nummerierten Äußerungen der Richterin oder des Richters an jede Seite, in Gesprächsreihenfolge, höchstens 2.000 Wörter pro Seite (`MAX_WORDS_PER_SIDE`).
- **Anonymisierung** (`anonymize()`): Anreden von Anwält:innen werden zu „Counsel“, Verweise auf andere Richter:innen zu „a colleague“. Fall- und Richternamen kommen nie vor. Das soll verhindern, dass das Modell einen bekannten Fall erinnert, statt den Austausch zu lesen.
- **Reihenfolge der Seiten** pro Paar zufällig (fester Seed), um einen Positions-Bias messen zu können.
- **Zero-shot**, ohne Hinweis auf bekannte Befunde wie den Mengeneffekt.
- **Ausgabe als JSON** nach festem Schema: zuerst `rationale` (ein bis zwei Sätze), dann `vote` und `p_petitioner`. Die Begründung steht vorne, damit das Modell erst den Austausch einordnet und dann entscheidet.
- **Prompt-Entwicklung** nur auf 30 Train-Paaren (`dev_keys()`), das Test-Set bleibt unberührt. Version 1 las jede kritische Frage als Ablehnung des Petitioners; Version 2 (`PROMPT_VERSION = 2`) ergänzt einen Satz: Richter:innen fragen beide Seiten hart, das Modell soll vergleichen, wie beide Seiten behandelt werden.
- **Rohantworten** landen zeilenweise in `results/llm_raw/<name>.jsonl`. Läufe sind dadurch fortsetzbar. `to_predictions()` wandelt sie in eine Vorhersage-Datei um; unbrauchbare Antworten bekämen die Mehrheitsklasse und p = 0,5.

**`llm_ollama.py`** fragt Llama 3.1 8B lokal über Ollama ab: Temperatur 0, Seed 42, Kontext 4.096 Tokens, vier Anfragen parallel. `results/llm_raw/llama.jsonl` enthält die Test-Teilmenge, `llama_dev.jsonl` und `llama_dev_v1.jsonl` die Dev-Läufe mit Prompt-Version 2 bzw. 1.

**`llm_claude.py`** schickt dieselben Anfragen über die Message Batches API (halber Preis, asynchron) an Claude Opus 5.5. Der Key kommt aus `.env`. Die Batch-ID wird in `results/llm_raw/<name>_batch.json` gespeichert, ein erneuter Aufruf fragt denselben Batch ab, statt neu zu bezahlen. Alle fünf Läufe zusammen haben ca. 21 $ gekostet.

**Weitere Aufgaben und Varianten** (`llm.TASKS`, Schalter in beiden Skripten):
- `--flip`: dieselben Paare mit umgedrehter Reihenfolge der Seiten. Das Mittel beider Läufe hebt den Positions-Bias auf.
- `--rate`: das LLM sagt nicht das Votum vorher, sondern bewertet nur die Skepsis gegenüber jeder Seite (1–5). Eine logistische Regression, trainiert auf den Ratings einer festen Stichprobe ganzer Train-Fälle (`--train`, `llm.train_sample_keys()`, 1.004 Paare), macht daraus eine Vorhersage. So dient das LLM als Messinstrument, die Kalibrierung wird gelernt.
- `--identify` (nur Claude): Memorization-Test. Claude soll Fall, Jahr und Richter:in nennen. Ausgewertet in `05_deeper_analysis.ipynb` gegen die Fallnamen aus `cases.jsonl`.

---

## Im Detail: Evaluation, Fehleranalyse, Tabellen und Abbildungen

### `04_evaluation.ipynb`

| Abschnitt | Inhalt |
|---|---|
| 1. LLM run diagnostics | unbrauchbare Antworten, Anteil „Petitioner“-Vorhersagen, Positions-Bias, Verteilung von `p_petitioner` |
| 2. Main results | `evaluate.summary()` für alle Methoden auf Test-Set und LLM-Teilmenge |
| 3. Topic or tone? | Within-Case-AUC aller Methoden und Differenz zur Zählung |
| 4. Breakdowns | Metriken nach Knappheit des Falls, nach „beide Seiten / nur eine Seite befragt“ und nach Textlänge |
| 5. Error analysis | Stichprobe von Fehlern pro Methode, manuell in Kategorien eingeordnet |
| 6. When questioning and vote disagree | Paare, in denen die Fragemenge gegen das Votum zeigt: Häufigkeit, Methoden getrennt nach Ausrichtung, kodierte Stichprobe |
| 7.–8. Export | Tabellen und Abbildungen nach `tables/` und `figures/` |

### Fehleranalyse

`results/error_sample.csv` enthält eine Stichprobe falsch vorhergesagter Paare der LLM-Teilmenge (TF-IDF, Embeddings, Llama, Claude) mit den Texten an beide Seiten und, bei den LLMs, deren Begründung. In `results/error_codes.csv` hat jeder manuell kodierte Fehler eine Kategorie und eine kurze Notiz (`method`, `case_id`, `justice`, `category`, `note`). Kategorien sind z. B. „nur eine Seite befragt“, „hart zur Seite, für die gestimmt wird“, „kein erkennbarer Ton“ und „Signal falsch gelesen“.

### Wenn Fragemenge und Votum auseinanderlaufen

Anlass war ein Hinweis des Dozenten: Besonders interessant sind die Fälle, in denen die Fragen nicht zum Votum passen. Nur dort lässt sich der Ton von der Fragemenge trennen.

- **Definition** (`evaluate.volume_alignment()`, ohne Modell): Ein Paar ist *misaligned*, wenn die Richter:in beide Seiten befragt und an die Seite, für die sie stimmt, mehr Wörter gerichtet hat.
- **Auswertung** (`04_evaluation.ipynb`, Abschnitt 6): Häufigkeit nach Knappheit, Votum und Richter:in; Balanced Accuracy jeder Methode getrennt nach `aligned`, `misaligned` und `one side only`, mit Cluster-Bootstrap.
- **Stichprobe:** 40 zufällige abweichende Paare aus dem Test-Set in `results/misaligned_sample.csv`, gelesen und kodiert, *bevor* die Vorhersagen angeschaut wurden. Die Codes liegen in `results/misaligned_codes.csv` (`case_id`, `justice`, `category`, `note`). Kategorien: „Ton zeigt aufs Votum“, „hart zur Seite, für die gestimmt wird“, „beide Seiten gleich hart“, „kein erkennbarer Ton“, „Sonstiges“ (v. a. Label-Artefakte).

### Tabellen und Abbildungen (`tables/`, `figures/`)

Tabellen und Abbildungen werden nicht von Hand gepflegt, sondern vom Code geschrieben. Die meisten kommen aus `04_evaluation.ipynb`, die übrigen aus den unten genannten Dateien:

| Datei | Inhalt | Erzeugt von |
|---|---|---|
| `tables/funnel.tex` | Trichter der Aufbereitung | `04_evaluation.ipynb` |
| `tables/results.tex`, `tables/metrics_full.tex` | Hauptergebnisse (Balanced Accuracy bzw. alle Metriken) | `04_evaluation.ipynb` |
| `tables/within_case.tex` | Within-Case-AUC | `04_evaluation.ipynb` |
| `tables/breakdown.tex`, `tables/per_justice.tex` | Ergebnisse nach Untergruppen bzw. pro Richter:in | `04_evaluation.ipynb` |
| `tables/llm_diagnostics.tex`, `tables/llm_confusion.tex` | Verhalten des LLMs | `04_evaluation.ipynb` |
| `tables/errors.tex` | Fehlerkategorien pro Methode | `04_evaluation.ipynb` |
| `tables/misaligned.tex`, `tables/misaligned_codes.tex` | Methoden nach Ausrichtung von Fragemenge und Votum, kodierte Stichprobe abweichender Paare | `04_evaluation.ipynb` |
| `tables/tfidf_features.tex`, `tables/vader_means.tex` | stärkste TF-IDF-n-Gramme, VADER-Mittelwerte | `02_baselines.ipynb` |
| `tables/robustness.tex`, `tables/embedding_diagnostics.tex`, `tables/misaligned_new.tex`, `tables/llm_order.tex`, `tables/llm_ratings.tex`, `tables/llm_extra.tex`, `tables/memorization.tex`, `tables/memorization_shares.tex`, `tables/temporal.tex`, `tables/case_level.tex`, `tables/interruptions.tex` | Robustheit, Embedding-Diagnose, LLM-Varianten, Memorization, Zeit, Fallebene, Unterbrechungen | `05_deeper_analysis.ipynb` |
| `tables/core_results.tex`, `tables/core_llm.tex` | Kerntabellen gegen die starke Mengen-Baseline | `core_tables.py` |
| `tables/style_check.tex`, `tables/style_numbers.tex` | Gegenprobe Stil und Identität | `style_check.py` |
| `tables/annotation.tex` | zweite Annotation | `annotation.py evaluate` |
| `figures/data_overview.pdf`, `figures/side_unknown.pdf` | Datenüberblick, unbekannte Seiten über die Zeit | `04_evaluation.ipynb` |
| `figures/results.pdf`, `figures/within_case.pdf`, `figures/llm_probs.pdf` | Ergebnisse, Within-Case-Test, LLM-Wahrscheinlichkeiten | `04_evaluation.ipynb` |
| `figures/learning_curve.pdf` | Lernkurve | `05_deeper_analysis.ipynb` |

### `05_deeper_analysis.ipynb`

Zweite CRISP-DM-Iteration: Hält das Ergebnis, und warum ranken die Methoden so? Jede neue Methode wird auf `train` getunt und einmal auf Test ausgewertet; im Paper als Robustheitsprüfung gekennzeichnet (Abschnitte *Claude* und *Deeper analysis*).

| Abschnitt | Inhalt |
|---|---|
| 1. Stärkere Mengen-Baseline | Anteil der Wörter pro Seite und Abweichung von den Kolleg:innen im selben Fall |
| 2. Was TF-IDF lernt | Ablation Funktions- vs. Inhaltswörter, Lernkurve, Methoden auf abweichenden Paaren |
| 3. Warum Embeddings schwächeln | Kosinus-Diagnose, Fallmittel entfernt, Max-Pooling, Klassifikator auf Äußerungsebene |
| 4. LLMs | beide Reihenfolgen, Skepsis-Rating mit Kalibrierung, Memorization-Test |
| 5. Fine-Tuning | Legal-BERT-small (`finetune.py`) |
| 6.–8. | Unterbrechungen, Robustheit über die Zeit (Training vor 2005, Test ab 2005), Aggregation auf Fallebene |
| 9. Zweite Annotation | Cohens Kappa (blinde Zweitkodierung) und Trefferquote der Adressaten-Heuristik |

### Zweite Annotation

`annotation.py sheets` und `annotation.py misaligned-sheet` erzeugen drei verblindete Bögen in `results/annotation/` (Anleitung dort in `README.md`), ausgefüllt mit der Browser-Oberfläche `annotation_app.py`:
- `error_codes_coder2.csv`: die 102 manuell kodierten Fehler → Cohens Kappa
- `misaligned_coder2.csv`: die 40 abweichenden Paare → Cohens Kappa
- `addressee_sheet.csv`: 100 Richter-Äußerungen mit Kontext (50 zufällig, 50 kurz nach einem Wechsel der Anwält:in) → Trefferquote der Heuristik mit Wilson-Intervall

`python annotation.py evaluate` schreibt `results/annotation/summary.json` und `tables/annotation.tex`. Maßgeblich sind die blinden Codes (vor dem Aufdecken der Claude-Voreinschätzung). Ergebnis: Fehlerkategorien κ = 0,32 [0,19; 0,45] (fair), abweichende Paare κ = 0,41 [0,24; 0,59] (moderat), Adressaten-Heuristik 96 von 98 klar adressierten Äußerungen richtig (98 %).

---

## Grenzen und Stand

- **Adressat geschätzt:** An wen eine Frage geht, ist aus der zuletzt sprechenden Anwält:in abgeleitet, nicht beobachtet.
- **Stichprobe:** Fälle vor 1980 fehlen. Richter:innen, die in der Verhandlung schweigen (allen voran Clarence Thomas), sind für keine Textmethode erfassbar.
- **Prozedurfilter:** Der regelbasierte Filter übersieht seltene Varianten.
- **LLM:** Claude erkennt die meisten Fälle trotz Anonymisierung (Memorization); sein Ergebnis ist eine Obergrenze dessen, was es aus dem Austausch liest. Ein sauberer Test bräuchte Fälle nach dem Trainings-Cutoff.
- **Fehleranalyse:** Die blinde Zweitkodierung stimmt mit der ersten nur fair überein (κ = 0,32); vor allem „kein erkennbarer Ton“ wird unterschiedlich gesehen. Claudes 24 manuell kodierte Fehler haben beide blind kodiert (21 von 24 gleich, κ = 0,57): fast alle sind Fälle, in denen die Richter:in die Seite hart befragt, für die sie stimmt; keiner ist ein falsch gelesenes Signal. Die Stichprobe abweichender Paare ist klein (40). Labels spiegeln die Entscheidungsform eines Falls, die gelegentlich von der Position abweicht, für die eine Richterin oder ein Richter argumentiert hat.

---

## Ergebnisse in Kürze

Ausführlich im Paper, Abschnitt *Evaluation*. Alle Werte mit 95-%-Intervall aus dem Bootstrap über Fälle.

### Balanced Accuracy

| Methode | Test-Set (4.901 Paare) | LLM-Teilmenge (1.002 Paare) |
|---|---|---|
| Mehrheitsklasse | 0,500 | 0,500 |
| **Fragemenge** (Referenz) | **0,632** [0,617, 0,648] | 0,637 [0,602, 0,666] |
| VADER-Lexikon | 0,552 [0,537, 0,569] | 0,545 [0,512, 0,579] |
| Zählung + VADER | 0,631 [0,616, 0,647] | 0,630 [0,593, 0,659] |
| **TF-IDF-n-Gramme** | **0,650** [0,634, 0,666] | 0,640 [0,601, 0,674] |
| Zählung + TF-IDF | 0,647 [0,630, 0,663] | 0,639 [0,602, 0,673] |
| Sentence-Embeddings | 0,597 [0,581, 0,613] | 0,581 [0,548, 0,618] |
| Zählung + Embeddings | 0,636 [0,620, 0,652] | 0,628 [0,593, 0,665] |
| Legal-BERT, fine-getunt | 0,639 [0,623, 0,655] | 0,644 [0,606, 0,681] |
| Llama 3.1 8B, zero-shot | – | 0,528 [0,500, 0,554] |
| Claude Opus 5.5, zero-shot | – | 0,782 [0,747, 0,814] |

- **Die Fragemenge trägt das meiste Signal.** Wer eine Seite mehr befragt, stimmt eher gegen sie.
- **TF-IDF ist die einzige Methode, die signifikant besser ist als die Zählung** (+1,8 Punkte auf dem Test-Set).
- **VADER und Embeddings liegen unter der reinen Zählung.** Das Lexikon ist für Social Media gebaut und passt nicht zu juristischer Argumentation; die Embeddings erfassen eher, *worüber* gesprochen wird (für beide Seiten gleich), als *wie* die Richter:in mit jeder Seite umgeht.

### Thema oder Ton?

Vergleicht man nur Richter:innen **desselben** Falls, trennt TF-IDF sie weiterhin besser als die Zählung: Within-Case-AUC 0,749 gegenüber 0,722, Δ +0,027 [+0,011, +0,044] (365 Fälle mit beiden Voten). Der Vorsprung kommt also nicht nur aus dem Thema, sondern teilweise wirklich aus dem Ton.

**Wie Ton aussieht:** Die stärksten n-Gramme sind skeptische Diskursmarker wie *well*, *but*, *why* und Verneinungen (*doesn't*), gerichtet an die Seite, gegen die später gestimmt wird, symmetrisch für beide Seiten.

### Das LLM

Llama 3.1 8B liegt nahe am Zufall. Es sagt nur in 19 % der Paare „Petitioner“ (wahr: 56 %), zeigt einen Positions-Bias (15 % „Petitioner“, wenn der Petitioner zuerst steht, 23 % sonst) und liest fast jede kritische Frage als Ablehnung des Petitioners. Auch ordnet es „the government“ oder „the State“ oft nicht der Partei zu, die sie vertreten.

### Wo die Methoden scheitern

1. **Nur eine Seite befragt** (30 % der Paare): Hier raten alle Methoden weitgehend.
2. **„Advocatus Diaboli“:** harte Fragen an genau die Seite, für die am Ende gestimmt wird.
3. **Technische Austausche** ohne erkennbaren Ton.
4. **Label-Kodierung:** z. B. zählt „vacated and remanded“ als Sieg des Petitioners.

### Wenn die Fragen nicht zum Votum passen

In 36 % der Paare, in denen beide Seiten befragt wurden (1.252 von 3.449), hat die Richter:in die Seite, für die sie stimmt, **mehr** befragt. Bei einstimmigen Fällen sind es 40 %, bei 6:3 und 5:4 nur 33 %; bei Kennedy fast jedes zweite Paar.

| Methode (Test-Set) | Menge passt zum Votum | Menge weicht ab |
|---|---|---|
| Fragemenge | 0,864 | 0,205 [0,183, 0,228] |
| TF-IDF-n-Gramme | 0,858 | 0,276 [0,250, 0,302] |
| Sentence-Embeddings | 0,612 | 0,509 [0,480, 0,540] |
| VADER-Lexikon | 0,533 | 0,466 [0,438, 0,494] |

- **Keine Methode erkennt das Votum, wenn die Menge in die Irre führt.** TF-IDF folgt dort größtenteils der Menge.
- **Trotzdem holt TF-IDF genau hier seinen Vorsprung** (+7,1 Punkte gegenüber der Zählung); bei passender Menge ist es nicht besser als die Zählung.
- **40 Paare gelesen:** In 15 verrät der Ton das Votum trotzdem, in 13 werden beide Seiten gleich hart befragt, in 6 wird die eigene Seite härter befragt, 5 sind Label-Artefakte (z. B. *Emulex v. Varjabedian*, „dismissed as improvidently granted“, zählt als Sieg des Respondent), 1 ohne erkennbaren Ton. Nur die erste Gruppe ist für bessere Ton-Modelle erreichbar.

### Vertiefung (`05_deeper_analysis.ipynb`)

Alle Werte auf dem Test-Set, sofern nicht anders angegeben.

| Frage | Befund |
|---|---|
| Ist die Zählung als Vergleich zu schwach? | Teilweise. Mit Anteil pro Seite und Abweichung von den Kolleg:innen im Fall kommt sie auf 0,646. Dagegen ist TF-IDF in der Balanced Accuracy nicht mehr signifikant besser (+0,004), **im Within-Case-Test aber voll** (+0,028 [+0,011, +0,046]). TF-IDF + starke Mengen-Features: 0,661, +0,014 über der starken Baseline. |
| Ton oder Thema in TF-IDF? | **Ton.** Nur Funktionswörter: Within-Case +0,020 [+0,004, +0,036] über der starken Baseline; nur Inhaltswörter: +0,007, nicht signifikant. |
| Lernkurve | Die Mengen-Modelle sind nach 10 % der Daten gesättigt; TF-IDF steigt bis zum Schluss (0,626 → 0,647). |
| Warum schwächeln Embeddings? | Sie kodieren vor allem den Fall: Die beiden Seiten einer Richter:in sind so ähnlich wie zwei verschiedene Richter:innen desselben Falls (Kosinus 0,593 vs. 0,578; andere Fälle 0,412). Max- statt Mean-Pooling hebt sie auf Zählungs-Niveau (0,638), vermutlich teils über Menge. Einzelne Äußerungen verraten fast nichts (0,506). |
| Fine-Tuning | Legal-BERT-small, 0,639: über der Zählung, aber nicht signifikant, unter TF-IDF. Gründe: 42 % der Paare über 512 Tokens, wenig Daten, ab Epoche 3 Überanpassung. |
| Unterbrechungen | Richter:innen unterbrechen die Seite öfter, gegen die sie stimmen; mit der Zählung +0,013 Within-Case-AUC. |
| Über die Zeit | Training vor 2005, Test ab 2005: kein Verlust (TF-IDF 0,650 vs. 0,653). |
| Fallebene | Sieger des Falls: Zählung 66,8 %, TF-IDF 70,6 % (Petitioner gewinnt 64,4 %). |
| Claude | 0,782, kein Positions-Bias, Skepsis-Rating allein: Within-Case-AUC 0,778. **Aber:** erkennt den Fall in 82 % der Paare. Auf erkannten Paaren 0,818, auf nicht erkannten 0,625 (Zählung dort 0,534). |
| Llama in beiden Reihenfolgen | Positions-Bias bleibt (14 % vs. 23 % „Petitioner“), Mitteln hilft nicht (0,526). |

### Fazit

**Ja, aber leise.** Richter:innen verraten ihr Votum auch durch den Ton ihrer Fragen, über die reine Fragemenge hinaus. Der Ton fügt aber nur wenige Prozentpunkte hinzu; das meiste Signal steckt darin, *wie viel* eine Seite gefragt wird. Der Zusatz hält auch gegen eine stärkere Mengen-Baseline und steckt in Funktionswörtern, nicht im Thema. Unter den Methoden, die nur aus unseren Daten lernen, hat die einfachste Textrepräsentation gewonnen, die den Kontrast zwischen den beiden Seiten direkt abbildet, vor Embeddings und einem fine-getunten Encoder. Claude ist weit besser, kennt aber die meisten Fälle; sein Ergebnis misst deshalb nicht nur Ton.
