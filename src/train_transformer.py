"""Дообучение предобученного многоязычного Transformer.

Примеры:
  python src/train_transformer.py --seed 42                      # всё дообучается
  python src/train_transformer.py --seed 42 --freeze             # энкодер заморожен, учится только голова
  python src/train_transformer.py --seed 42 --eval_test          # финальный запуск с предсказаниями на тесте
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(__file__))
from common import (LABELS, RESULTS, TEST_PATH, TRAIN_PATH, VAL_PATH, compute_metrics, device,
                    hardware_name, load_split, log_run, save_predictions, set_seed)

DEFAULT_MODEL = "distilbert/distilbert-base-multilingual-cased"


def encode(tokenizer, texts, max_len):
    return tokenizer(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")


def run_eval(model, enc, dev, batch_size=64):
    """Возвращает логиты для всех примеров."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(enc["input_ids"]), batch_size):
            batch = {k: v[i:i + batch_size].to(dev) for k, v in enc.items()}
            out.append(model(**batch).logits.float().cpu())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--freeze", action="store_true", help="заморозить предобученный энкодер")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--notes", default="")
    args = p.parse_args()
    # замороженному энкодеру нужен больший lr и больше эпох: учится только маленькая голова
    lr = args.lr or (1e-3 if args.freeze else 3e-5)
    epochs = args.epochs or (10 if args.freeze else 5)

    run_id = f"tf_len{args.max_len}_{'frozen' if args.freeze else 'full'}_s{args.seed}"
    row = {"run_id": run_id, "model": args.model_name, "seed": args.seed, "max_len": args.max_len,
           "freeze": args.freeze, "lr": lr, "hardware": hardware_name(),
           "command": "python " + " ".join(sys.argv), "notes": args.notes}
    try:
        set_seed(args.seed)
        dev = device()
        train, val = load_split(TRAIN_PATH), load_split(VAL_PATH)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
            ignore_mismatched_sizes=True).to(dev)   # новая голова классификации на наши классы

        if args.freeze:
            for param in model.base_model.parameters():   # энкодер не меняется
                param.requires_grad = False
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Обучаемых параметров: {n_train:,}")

        enc_tr = encode(tokenizer, train["text"], args.max_len)
        enc_va = encode(tokenizer, val["text"], args.max_len)
        ytr = torch.tensor(train["y"].values)
        yva = torch.tensor(val["y"].values)

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        steps = epochs * ((len(ytr) + args.batch_size - 1) // args.batch_size)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
        loss_fn = torch.nn.CrossEntropyLoss()

        history, best_f1, best_state, best_epoch = [], -1, None, 0
        start = time.time()
        gen = torch.Generator().manual_seed(args.seed)
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(ytr), generator=gen)
            total = 0.0
            for i in range(0, len(perm), args.batch_size):
                b = perm[i:i + args.batch_size]
                batch = {k: v[b].to(dev) for k, v in enc_tr.items()}
                logits = model(**batch).logits
                loss = loss_fn(logits, ytr[b].to(dev))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total += loss.item() * len(b)
            train_loss = total / len(ytr)

            val_logits = run_eval(model, enc_va, dev)
            val_loss = loss_fn(val_logits, yva).item()
            m = compute_metrics(yva.numpy(), val_logits.argmax(1).numpy())
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in m.items()}})
            print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_macro_f1={m['macro_f1']:.4f}")
            if m["macro_f1"] > best_f1:   # выбор эпохи только по валидации
                best_f1, best_epoch = m["macro_f1"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        pd.DataFrame(history).to_csv(os.path.join(RESULTS, "history", f"{run_id}.csv"), index=False)

        val_logits = run_eval(model, enc_va, dev)
        probs = torch.softmax(val_logits, 1).numpy()
        preds = probs.argmax(1)
        vm = compute_metrics(yva.numpy(), preds)
        save_predictions(val, preds, probs, os.path.join(RESULTS, "predictions", f"{run_id}_val.csv"))
        row.update(epochs=epochs, best_epoch=best_epoch, val_accuracy=round(vm["accuracy"], 4),
                   val_macro_f1=round(vm["macro_f1"], 4), train_time_s=round(time.time() - start, 1))

        if args.eval_test:
            test = load_split(TEST_PATH)
            logits = run_eval(model, encode(tokenizer, test["text"], args.max_len), dev)
            probs = torch.softmax(logits, 1).numpy()
            preds = probs.argmax(1)
            tm = compute_metrics(test["y"], preds)
            save_predictions(test, preds, probs, os.path.join(RESULTS, "predictions", f"{run_id}_test.csv"))
            row.update(test_accuracy=round(tm["accuracy"], 4), test_macro_f1=round(tm["macro_f1"], 4))
        if args.save_model:
            out = os.path.join(RESULTS, "models", run_id)
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
        row["status"] = "ok"
        print(row)
    except Exception as e:
        row["status"] = f"failed: {type(e).__name__}: {e}"
        log_run(row)
        raise
    log_run(row)


if __name__ == "__main__":
    main()
