import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import evaluate as ev

MODEL = "nlpaueb/legal-bert-small-uncased"
NAME = "finetuned"
MAX_LEN = 512
EPOCHS = 3
LR = 3e-5
BATCH = 16
WARMUP = 0.1
VAL_SHARE = 0.1
CKPT_DIR = ev.ROOT / "cache" / "finetune"
LOG_FILE = ev.ROOT / "results" / "finetune_log.json"
EMPTY = "(no questions to this side)"
PAD_MULTIPLE = 64
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def is_val(case_id):
    return int(hashlib.sha256(f"val:{ev.SEED}:{case_id}".encode()).hexdigest()[:8], 16) % 1000 < VAL_SHARE * 1000


def encode(tok, df):
    pet = [t if t else EMPTY for t in df["text_pet"]]
    resp = [t if t else EMPTY for t in df["text_resp"]]
    return tok(pet, resp, truncation="longest_first", max_length=MAX_LEN)


def batches(enc, labels, idx, rng=None):
    idx = np.asarray(idx)
    if rng is not None:
        idx = rng.permutation(idx)
        chunk = BATCH * 50
        idx = np.concatenate([sorted(idx[i:i + chunk], key=lambda j: len(enc["input_ids"][j]))
                              for i in range(0, len(idx), chunk)])
        order = rng.permutation(math.ceil(len(idx) / BATCH))
    else:
        order = range(math.ceil(len(idx) / BATCH))
    for b in order:
        sel = idx[b * BATCH:(b + 1) * BATCH]
        width = max(len(enc["input_ids"][j]) for j in sel)
        width = min(MAX_LEN, math.ceil(width / PAD_MULTIPLE) * PAD_MULTIPLE)
        ids = torch.zeros((len(sel), width), dtype=torch.long)
        mask = torch.zeros((len(sel), width), dtype=torch.long)
        types = torch.zeros((len(sel), width), dtype=torch.long)
        for r, j in enumerate(sel):
            n = len(enc["input_ids"][j])
            ids[r, :n] = torch.tensor(enc["input_ids"][j])
            mask[r, :n] = 1
            types[r, :n] = torch.tensor(enc["token_type_ids"][j])
        y = None if labels is None else torch.tensor(labels[sel], dtype=torch.long)
        yield sel, ids, mask, types, y


@torch.no_grad()
def predict(model, enc, idx):
    model.eval()
    p = np.empty(len(idx))
    pos = {j: i for i, j in enumerate(idx)}
    for sel, ids, mask, types, _ in batches(enc, None, idx):
        logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE), token_type_ids=types.to(DEVICE)).logits
        p[[pos[j] for j in sel]] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    model.train()
    return p


def main():
    torch.manual_seed(ev.SEED)
    rng = np.random.default_rng(ev.SEED)
    train, test = ev.train_test(ev.load_pairs())
    val_mask = train["case_id"].map(is_val).to_numpy()
    y = train["vote"].to_numpy()
    tr_idx, val_idx = np.where(~val_mask)[0], np.where(val_mask)[0]
    print(f"{MODEL} auf {DEVICE}: train {len(tr_idx):,} Paare, Validierung {len(val_idx):,} Paare "
          f"({train.loc[val_mask, 'case_id'].nunique()} Fälle)", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    enc_train, enc_test = encode(tok, train), encode(tok, test)
    truncated = np.mean([len(x) >= MAX_LEN for x in enc_train["input_ids"]])
    print(f"auf {MAX_LEN} Tokens gekürzt: {truncated:.1%} der Train-Paare", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(DEVICE)
    weights = torch.tensor(len(y[tr_idx]) / (2 * np.bincount(y[tr_idx])), dtype=torch.float, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(tr_idx) / BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else {"model": MODEL, "epochs": []}
    start_epoch = len(log["epochs"])
    if start_epoch:
        state = torch.load(CKPT_DIR / "last.pt", map_location="cpu")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        del state
        rng = np.random.default_rng(ev.SEED + start_epoch)
        print(f"fortgesetzt nach Epoche {start_epoch}", flush=True)

    model.train()
    for epoch in range(start_epoch, EPOCHS):
        t0, losses = time.time(), []
        for step, (_, ids, mask, types, yb) in enumerate(batches(enc_train, y, tr_idx, rng), 1):
            logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE), token_type_ids=types.to(DEVICE)).logits
            loss = cross_entropy(logits, yb.to(DEVICE), weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(loss.item())
            if step % 200 == 0:
                if DEVICE == "mps":
                    torch.mps.empty_cache()
                print(f"  Epoche {epoch + 1}, Schritt {step}, Loss {np.mean(losses[-200:]):.4f}, "
                      f"{(time.time() - t0) / step:.2f} s/Schritt", flush=True)
        p_val = predict(model, enc_train, val_idx)
        m = ev.metrics(y[val_idx], (p_val >= 0.5).astype(int))
        log["epochs"].append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                              "val_balanced_accuracy": m["balanced_accuracy"], "minutes": (time.time() - t0) / 60})
        print(f"Epoche {epoch + 1}: Validierung Balanced Accuracy {m['balanced_accuracy']:.3f}", flush=True)
        torch.save(model.state_dict(), CKPT_DIR / f"epoch{epoch + 1}.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()},
                   CKPT_DIR / "last.pt")
        LOG_FILE.write_text(json.dumps(log, indent=2))

    best = max(log["epochs"], key=lambda e: e["val_balanced_accuracy"])
    log["chosen_epoch"] = best["epoch"]
    LOG_FILE.write_text(json.dumps(log, indent=2))
    print(f"gewählt: Epoche {best['epoch']} (Validierung {best['val_balanced_accuracy']:.3f})", flush=True)
    model.load_state_dict(torch.load(CKPT_DIR / f"epoch{best['epoch']}.pt", map_location="cpu"))
    p_test = predict(model, enc_test, np.arange(len(test)))
    ev.save_predictions(NAME, test, (p_test >= 0.5).astype(int), p_test)
    print("Test-Vorhersagen gespeichert", flush=True)


if __name__ == "__main__":
    main()
