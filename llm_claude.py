import json
import os
import sys
import time

from dotenv import load_dotenv

import evaluate as ev
import llm

MODEL = "claude-opus-5-5"
NAME = "claude"
EFFORT = "low"
MAX_TOKENS = 4000

PRICE_IN, PRICE_OUT = 2.0 / 1e6, 10.0 / 1e6
EST_OUTPUT_TOKENS = 400


def params(item):
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": item["system"],
        "messages": [{"role": "user", "content": item["user"]}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": item["schema"]}},
    }


def dry_run(items):
    words = sum(len(it["system"].split()) + len(it["user"].split()) for it in items)
    tokens_in = words * 1.4
    cost = tokens_in * PRICE_IN + len(items) * EST_OUTPUT_TOKENS * PRICE_OUT
    print(f"{len(items)} Anfragen an {MODEL}, ca. {tokens_in / 1e6:.2f} Mio. Input-Tokens, "
          f"geschätzte Kosten ca. {cost:.2f} $ (Batch-Preis)\n")
    print("Beispiel-Anfrage:\n" + json.dumps(params(items[0]), indent=2, ensure_ascii=False)[:3000])


def main():
    flip, train = "--flip" in sys.argv, "--train" in sys.argv
    task = "rate" if "--rate" in sys.argv else "identify" if "--identify" in sys.argv else "vote"
    name = llm.run_name(NAME, task, flip, train)
    state_file = llm.RAW_DIR / f"{name}_batch.json"
    keys = llm.keys_for(train)
    items = llm.build_items(keys, task, flip)
    if "--dry-run" in sys.argv:
        dry_run(items)
        return

    load_dotenv(ev.ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        sys.exit("Kein API-Key gefunden. Bitte in der Datei .env die Zeile\n"
                 "    ANTHROPIC_API_KEY=sk-ant-...\n"
                 "ausfüllen (Vorlage: .env.example) und das Skript erneut starten.")

    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()

    if state_file.exists():
        batch_id = json.loads(state_file.read_text())["batch_id"]
        print(f"Bestehender Batch {batch_id}")
    else:
        try:
            batch = client.messages.batches.create(requests=[
                Request(custom_id=it["custom_id"], params=MessageCreateParamsNonStreaming(**params(it)))
                for it in items
            ])
        except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            sys.exit(f"Batch nicht angelegt, nichts berechnet. API-Fehler: {e.message}\n"
                     "Guthaben/Key prüfen: https://console.anthropic.com/settings/billing")
        batch_id = batch.id
        llm.RAW_DIR.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps({"batch_id": batch_id, "model": MODEL, "task": task, "n": len(items)}))
        print(f"Batch {batch_id} angelegt ({len(items)} Anfragen)")

    while (batch := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        c = batch.request_counts
        print(f"  {time.strftime('%H:%M')} läuft: {c.processing} offen, {c.succeeded} fertig, {c.errored} Fehler",
              flush=True)
        time.sleep(60)

    by_id = {it["custom_id"]: it for it in items}
    llm.raw_path(name).unlink(missing_ok=True)
    usage_in = usage_out = 0
    for result in client.messages.batches.results(batch_id):
        item = by_id[result.custom_id]
        if result.result.type != "succeeded":
            llm.append_raw(name, item, error=result.result.type, model=MODEL, task=task)
            continue
        msg = result.result.message
        usage_in += msg.usage.input_tokens
        usage_out += msg.usage.output_tokens
        if msg.stop_reason == "refusal":
            llm.append_raw(name, item, error="refusal", model=MODEL, task=task)
            continue
        text = next((b.text for b in msg.content if b.type == "text"), None)
        llm.append_raw(name, item, text, model=MODEL, stop_reason=msg.stop_reason, task=task)

    print(f"Tokens: {usage_in:,} Input, {usage_out:,} Output, "
          f"Kosten ca. {usage_in * PRICE_IN + usage_out * PRICE_OUT:.2f} $")
    if task == "vote":
        llm.to_predictions(name, keys)
    elif task == "rate":
        r = llm.ratings(name)
        print(f"{name}: {r['ok'].sum()}/{len(r)} brauchbar")


if __name__ == "__main__":
    main()
