# Zweite Annotation: Anleitung

Drei Bögen als CSV. Erzeugt von `python annotation.py sheets` (Bögen 1 und 2) und `python annotation.py misaligned-sheet` (Bogen 3), ausgewertet von `python annotation.py evaluate` und in `05_deeper_analysis.ipynb`.

**Wichtig:** Die Bögen werden unabhängig ausgefüllt. Also nicht in `results/error_codes.csv` bzw. `results/misaligned_codes.csv` (Codes der ersten Person), nicht in `addressee_key.csv` (Antwort der Heuristik) und nicht in die Vorhersagen schauen. Auch die Fallbeispiele in Abschnitt 6.6/6.7 der langen Paper-Fassung (Branch `deeper-analysis`) verraten Codes der ersten Person.

## Ausfüllen im Browser (empfohlen)

```bash
python annotation_app.py
```

Öffnet `http://127.0.0.1:8765` (nur Python-Standardbibliothek, kein venv nötig). Pro Item zeigt die Seite die Originaltexte, eine deutsche Zusammenfassung und die Kategorien mit Erklärung; Tasten `1`–`7` wählen eine Kategorie, Pfeiltasten blättern. Jeder Klick wird sofort in die CSV gespeichert.

**Voreinschätzung von Claude und blinde Wahl.** Zu jedem Item gibt es eine Voreinschätzung (Kategorie und Begründung) in `claude_suggestions_*.json`. Sie wird erst aufgedeckt, nachdem du selbst gewählt hast:

| Spalte | Inhalt |
|---|---|
| `<feld>_blind` (`category_blind` bzw. `addressed_blind`) | deine Wahl, bevor du die Voreinschätzung gesehen hast |
| `category` bzw. `addressed` | deine endgültige Entscheidung (darf nach dem Aufdecken noch geändert werden) |
| `suggestion_seen_first` | `yes`, wenn du die Voreinschätzung vor der eigenen Wahl aufgedeckt hast |
| `claude_suggestion` | die Voreinschätzung von Claude |

`annotation.py evaluate` berechnet Kappa für die blinde Wahl (maßgeblich, weil unbeeinflusst), für die endgültige Entscheidung und für Claude allein gegen die erste Person. Im Paper wird die blinde Übereinstimmung berichtet; die anderen beiden zeigen, wie stark die Voreinschätzung die Entscheidung verschoben hat. Die deutschen Zusammenfassungen sind Übersetzungshilfe und bewusst beschreibend gehalten, transportieren aber zwangsläufig eine Lesart des Tons.

Hinweis zu den Voreinschätzungen: Claude kannte beim Schreiben weder die Codes der ersten Person noch den Schlüssel der Heuristik, wohl aber die lange Paper-Fassung, in der einige Beispielfälle mit ihrer Kategorie genannt sind (z. B. *Obergefell*, *Minneci*, *Kisor*, *Jama*, *Hemi*, *Birchfield*, *Emulex*). Für diese Items ist die Voreinschätzung nicht unabhängig.

Alternativ lassen sich die CSV-Dateien weiter in Excel oder LibreOffice ausfüllen (beim Speichern CSV/UTF-8 beibehalten).

## 1. `error_codes_coder2.csv`: Fehlerkategorien (ca. 2 h)

102 falsch vorhergesagte Paare (TF-IDF, Embeddings, Llama), zufällig gemischt. Pro Zeile die Spalte `category` mit genau einer Kategorie ausfüllen, exakt wie geschrieben. `note` ist optional.

Die Kategorien werden **in dieser Reihenfolge** geprüft, die erste passende gilt:

| Kategorie | Regel |
|---|---|
| `One side only` | höchstens 5 Wörter an eine der beiden Seiten |
| `Little text` | unter 50 Wörtern insgesamt |
| `Friendly to the losing side` | die Fragen an die Seite, gegen die gestimmt wurde (`voted_for` ist die andere), sind unterstützend oder nur klärend |
| `Tough on the winning side` | die Richter:in setzt der Seite, für die sie stimmt, hart zu (eigene Seite testen, Advocatus Diaboli) |
| `No discernible tone` | Fragen an beide Seiten technisch oder neutral; auch ein Mensch könnte das Votum nicht ablesen |
| `Signal misread` | der Ton ist für einen Menschen lesbar, aber die Methode lag falsch (bei `llama`: die `rationale` liest den Austausch falsch) |
| `Other` | alles andere, insbesondere Labels, die die Entscheidungsform statt der vertretenen Position abbilden (z. B. „vacated and remanded“ zählt als Sieg des Petitioners) |

## 2. `addressee_sheet.csv`: An wen geht die Frage? (ca. 1–1,5 h)

100 Äußerungen von Richter:innen mit Gesprächskontext. Die zu beurteilende Äußerung ist in `context` mit `>>>` markiert. In `advocates` steht, welche Anwält:in welche Seite vertritt.

In `addressed` eintragen, an welche Partei sich die markierte Äußerung richtet:

- `petitioner` oder `respondent`: aus Inhalt und Verlauf klar erkennbar (wer antwortet, Anrede, Bezug auf „your position“, Erwiderung usw.)
- `unclear`: nicht entscheidbar
- `not an advocate`: die Äußerung geht an eine Kollegin oder einen Kollegen oder ist prozedural

Die Hälfte der Äußerungen liegt kurz nach einem Wechsel der Anwält:in, wo die Heuristik („zuletzt sprechende Anwält:in“) am ehesten danebenliegt. Welche das sind, steht nur im Schlüssel.

## 3. `misaligned_coder2.csv`: Abweichende Paare (ca. 45 min)

40 Paare, in denen die Richter:in der Seite, für die sie gestimmt hat, *mehr* Wörter gewidmet hat (die Fragemenge zeigt also gegen das Votum). Dieselben Paare hat die erste Person in `results/misaligned_codes.csv` kodiert. Pro Zeile eine Kategorie in `category`:

| Kategorie | Regel |
|---|---|
| `Tone points to the vote` | die Seite, gegen die gestimmt wurde, wird deutlich skeptischer behandelt; die Gewinnerseite bekommt klärende, hilfreiche oder lenkende Fragen |
| `Tough on the winning side` | die Seite, für die gestimmt wurde, wird deutlich skeptischer behandelt |
| `Hard on both sides` | beide Seiten werden ähnlich skeptisch befragt; der Ton trennt sie nicht |
| `No discernible tone` | Fragen an beide Seiten technisch oder neutral |
| `Other` | alles andere, insbesondere Labels nach Entscheidungsform (Dismissal, gespaltenes Urteil, vacated and remanded) |

## 4. `claude_errors_coder1.csv` (Viktor) und `claude_errors_coder2.csv` (Daniel): Fehler von Claude (ca. 30 min)

Die 24 manuell zu kodierenden Fehler von Claude Opus 5.5 aus `results/error_sample.csv` (die übrigen 26 sind automatisch „One side only“ bzw. „Little text“). Beide Bögen enthalten dieselben Items in derselben Reihenfolge; jede Person füllt nur ihren eigenen aus, ohne den anderen anzusehen. Codebook wie bei Bogen 1; „Signal misread“ heißt hier, dass Claudes Begründung den Austausch falsch liest.

Im Browser-Tool heißen die Reiter „Claude-Fehler (Viktor)“ und „Claude-Fehler (Daniel)“. Die Voreinschätzung stammt hier von Claude selbst und wird deshalb nicht als unabhängige Kodierung ausgewertet; für Kappa zählen die blinden Codes beider Personen (`category_blind`, falls vorhanden).

Danach:

```bash
python annotation.py evaluate      # Kappa Viktor vs. Daniel, Kategorien inkl. der 26 automatisch kodierten
python annotation.py claude-merge  # Viktors Codes nach results/error_codes.csv übernehmen
```

Anschließend `04_evaluation.ipynb` ausführen: Die Fehlertabelle des Papers (`tables/errors.tex`) bekommt dann eine Spalte für Claude.
