import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import ollama

import evaluate as ev
import llm

MODEL = "llama3.1:8b"
NAME = "llama"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096}
WORKERS = int(os.environ.get("OLLAMA_NUM_PARALLEL", 4))


def ask(item):
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "system", "content": item["system"]},
                      {"role": "user", "content": item["user"]}],
            format=item["schema"],
            options=OPTIONS,
        )
        return item, response.message.content, None
    except ollama.ResponseError as e:
        return item, None, str(e)


def main():
    dev, flip, train = "--dev" in sys.argv, "--flip" in sys.argv, "--train" in sys.argv
    task = "rate" if "--rate" in sys.argv else "vote"
    name = f"{NAME}_rate_dev" if dev and task == "rate" else f"{NAME}_dev" if dev else llm.run_name(NAME, task, flip, train)
    keys = llm.dev_keys() if dev else llm.keys_for(train)
    items = llm.build_items(keys, task, flip)
    done = llm.read_raw(name)
    todo = [it for it in items if it["custom_id"] not in done]
    print(f"{MODEL}: {len(items)} Paare, davon {len(todo)} offen, {WORKERS} parallel", flush=True)

    lock = threading.Lock()
    start = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        for n, future in enumerate(as_completed(pool.submit(ask, it) for it in todo), 1):
            item, text, error = future.result()
            with lock:
                llm.append_raw(name, item, text, error=error, model=MODEL, workers=WORKERS, task=task)
            if n % 50 == 0 or n == len(todo):
                per_item = (time.time() - start) / n
                print(f"  {n}/{len(todo)}  {per_item:.1f} s/Paar, noch ca. {per_item * (len(todo) - n) / 60:.0f} min",
                      flush=True)

    if task == "rate":
        r = llm.ratings(name).merge(ev.load_pairs(), on=ev.KEYS)
        print(f"{name}: {r['ok'].sum()}/{len(r)} brauchbar; mittlere Skepsis nach Votum:")
        print(r.groupby("vote")[["rate_pet", "rate_resp"]].mean().round(2))
    elif dev:
        llm.evaluate_dev(name, keys)
    else:
        llm.to_predictions(name, keys)


if __name__ == "__main__":
    main()
