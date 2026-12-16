import csv
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "annotation"
PORT = int(os.environ.get("PORT", 8765))
LOCK = threading.Lock()

ERROR_OPTIONS = [
    ("One side only", "Nur eine Seite", "Höchstens 5 Wörter an eine der beiden Seiten."),
    ("Little text", "Wenig Text", "Unter 50 Wörtern insgesamt."),
    ("Friendly to the losing side", "Freundlich zur Verliererseite",
     "Die Fragen an die Seite, gegen die gestimmt wurde, sind unterstützend oder nur klärend."),
    ("Tough on the winning side", "Hart zur Gewinnerseite",
     "Die Richter:in setzt der Seite, für die sie stimmt, hart zu (eigene Seite testen, Advocatus Diaboli)."),
    ("No discernible tone", "Kein erkennbarer Ton",
     "Fragen an beide Seiten technisch oder neutral; auch ein Mensch könnte das Votum nicht ablesen."),
    ("Signal misread", "Signal falsch gelesen",
     "Der Ton ist für einen Menschen lesbar, aber die Methode lag falsch "
     "(bei llama und claude: die Begründung liest den Austausch falsch)."),
    ("Other", "Sonstiges",
     "Alles andere, v. a. Labels nach Entscheidungsform statt vertretener Position "
     "(z. B. „vacated and remanded“ zählt als Sieg des Petitioners)."),
]

SHEETS = {
    "errors": {
        "title": "Fehlerkategorien",
        "file": OUT / "error_codes_coder2.csv",
        "suggestions": OUT / "claude_suggestions_errors.json",
        "field": "category",
        "intro": "Falsch vorhergesagte Paare. Welche Kategorie erklärt den Fehler? Die Kategorien werden von oben "
                 "nach unten geprüft, die erste passende gilt.",
        "options": ERROR_OPTIONS,
    },
    "addressee": {
        "title": "Adressat",
        "file": OUT / "addressee_sheet.csv",
        "suggestions": OUT / "claude_suggestions_addressee.json",
        "field": "addressed",
        "intro": "An welche Partei richtet sich die markierte Äußerung (>>>)? Entscheidend sind Inhalt und Verlauf: "
                 "wer antwortet, Anrede, Bezug auf „your position“, Erwiderung.",
        "options": [
            ("petitioner", "Petitioner", "Aus Inhalt und Verlauf klar: geht an die Anwält:in des Petitioners."),
            ("respondent", "Respondent", "Aus Inhalt und Verlauf klar: geht an die Anwält:in des Respondents."),
            ("unclear", "Unklar", "Nicht entscheidbar."),
            ("not an advocate", "Keine Anwält:in",
             "Geht an eine Kollegin / einen Kollegen oder ist prozedural."),
        ],
    },
    "misaligned": {
        "title": "Abweichende Paare",
        "file": OUT / "misaligned_coder2.csv",
        "suggestions": OUT / "claude_suggestions_misaligned.json",
        "field": "category",
        "intro": "Die Richter:in hat der Seite, für die sie gestimmt hat, MEHR Wörter gewidmet. Verrät der Ton "
                 "das Votum trotzdem?",
        "options": [
            ("Tone points to the vote", "Ton zeigt aufs Votum",
             "Die Seite, gegen die gestimmt wurde, wird deutlich skeptischer behandelt; die Gewinnerseite bekommt "
             "klärende, hilfreiche oder lenkende Fragen."),
            ("Tough on the winning side", "Hart zur Gewinnerseite",
             "Die Seite, für die gestimmt wurde, wird deutlich skeptischer behandelt."),
            ("Hard on both sides", "Hart zu beiden",
             "Beide Seiten werden ähnlich skeptisch befragt; der Ton trennt sie nicht."),
            ("No discernible tone", "Kein erkennbarer Ton", "Fragen an beide Seiten technisch oder neutral."),
            ("Other", "Sonstiges",
             "Alles andere, v. a. Labels nach Entscheidungsform (Dismissal, gespaltenes Urteil, "
             "vacated and remanded)."),
        ],
    },
    "claude_v": {
        "title": "Claude-Fehler (Viktor)",
        "file": OUT / "claude_errors_coder1.csv",
        "suggestions": OUT / "claude_suggestions_claude_errors.json",
        "field": "category",
        "intro": "Fehler von Claude Opus 5.5. Welche Kategorie erklärt den Fehler? Die Kategorien werden von oben nach "
                 "unten geprüft, die erste passende gilt. „Signal falsch gelesen“: die Begründung des Modells liest den "
                 "Austausch falsch. Bogen für Viktor (erste Person).",
        "options": ERROR_OPTIONS,
    },
    "claude_d": {
        "title": "Claude-Fehler (Daniel)",
        "file": OUT / "claude_errors_coder2.csv",
        "suggestions": OUT / "claude_suggestions_claude_errors.json",
        "field": "category",
        "intro": "Fehler von Claude Opus 5.5. Welche Kategorie erklärt den Fehler? Die Kategorien werden von oben nach "
                 "unten geprüft, die erste passende gilt. „Signal falsch gelesen“: die Begründung des Modells liest den "
                 "Austausch falsch. Bogen für Daniel (zweite Person).",
        "options": ERROR_OPTIONS,
    },
}
EXTRA_COLUMNS = ["{field}_blind", "suggestion_seen_first", "claude_suggestion"]


def read_sheet(name):
    with open(SHEETS[name]["file"], encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def read_suggestions(name):
    path = SHEETS[name]["suggestions"]
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_sheet(name, fieldnames, rows):
    path = SHEETS[name]["file"]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save(name, data):
    cfg = SHEETS[name]
    field = cfg["field"]
    extra = [c.format(field=field) for c in EXTRA_COLUMNS]
    suggestions = read_suggestions(name)
    with LOCK:
        fieldnames, rows = read_sheet(name)
        fieldnames += [c for c in extra if c not in fieldnames]
        for row in rows:
            row.setdefault(f"{field}_blind", "")
            row.setdefault("suggestion_seen_first", "")
            row["claude_suggestion"] = suggestions.get(row["item"], {}).get("label", "")
            if row["item"] == str(data["item"]):
                row[field] = data.get("value", "")
                row["note"] = data.get("note", "")
                if data.get("blind"):
                    row[f"{field}_blind"] = data["blind"]
                if data.get("seen_first"):
                    row["suggestion_seen_first"] = "yes"
        write_sheet(name, fieldnames, rows)


def payload(name):
    cfg = SHEETS[name]
    _, rows = read_sheet(name)
    suggestions = read_suggestions(name)
    for row in rows:
        row["_suggestion"] = suggestions.get(row["item"])
    return {"name": name, "title": cfg["title"], "intro": cfg["intro"], "field": cfg["field"],
            "options": [{"value": v, "label": l, "help": h} for v, l, h in cfg["options"]], "items": rows}


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, content_type="application/json", status=200):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(PAGE, "text/html")
        if self.path == "/api/sheets":
            available = [{"name": n, "title": c["title"], "exists": c["file"].exists()} for n, c in SHEETS.items()]
            return self._send(json.dumps(available))
        if self.path.startswith("/api/sheet/"):
            name = self.path.rsplit("/", 1)[-1]
            if name in SHEETS and SHEETS[name]["file"].exists():
                return self._send(json.dumps(payload(name), ensure_ascii=False))
        self._send(json.dumps({"error": "not found"}), status=404)

    def do_POST(self):
        if self.path.startswith("/api/save/"):
            name = self.path.rsplit("/", 1)[-1]
            if name in SHEETS:
                length = int(self.headers.get("Content-Length", 0))
                save(name, json.loads(self.rfile.read(length)))
                return self._send(json.dumps({"ok": True}))
        self._send(json.dumps({"error": "not found"}), status=404)

    def log_message(self, *args):
        pass


PAGE = (ROOT / "annotation_app.html").read_text(encoding="utf-8") if (ROOT / "annotation_app.html").exists() else ""


def main():
    if not PAGE:
        sys.exit("annotation_app.html fehlt neben annotation_app.py.")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Annotation läuft auf {url} (Beenden mit Strg+C)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
