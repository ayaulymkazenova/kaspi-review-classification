"""Базовая модель: двунаправленная LSTM, обучается с нуля.

Пример:  python src/train_lstm.py --seed 42            (только train/val, для выбора настроек)
         python src/train_lstm.py --seed 42 --eval_test (финальный запуск: ещё и предсказания на тесте)
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from common import (LABELS, RESULTS, TEST_PATH, TRAIN_PATH, VAL_PATH, compute_metrics, device,
                    hardware_name, load_split, log_run, save_predictions, set_seed)

PAD, UNK = 0, 1


def tokenize(text):
    """Словная токенизация: нижний регистр, слова из букв/цифр (кириллица и казахские буквы тоже)."""
    return re.findall(r"\w+", str(text).lower().replace("ё", "е"))


def build_vocab(texts, min_freq=2):
    counts = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for tok, c in counts.most_common():
        if c >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode(texts, vocab, max_len):
    """Текст -> список индексов фиксированной длины (обрезаем или дополняем нулями)."""
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = [vocab.get(tok, UNK) for tok in tokenize(t)][:max_len] or [UNK]
        ids[i, :len(toks)] = toks
        lengths[i] = len(toks)
    return torch.tensor(ids), torch.tensor(lengths)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, emb_dim=128, hidden=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids, lengths):
        x = self.embedding(ids)                                   # (batch, seq, emb)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)                             # h: (2, batch, hidden) — прямое и обратное направления
        h = torch.cat([h[0], h[1]], dim=1)                        # (batch, 2*hidden)
        return self.fc(self.dropout(h))                           # логиты (batch, n_classes)


def predict(model, ids, lengths, dev, batch_size=128):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(ids), batch_size):
            logits = model(ids[i:i + batch_size].to(dev), lengths[i:i + batch_size])
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probs)
    return probs.argmax(1), probs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--patience", type=int, default=4, help="ранняя остановка по val macro-F1")
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--notes", default="")
    args = p.parse_args()

    run_id = f"lstm_len{args.max_len}_s{args.seed}"
    row = {"run_id": run_id, "model": "bilstm", "seed": args.seed, "max_len": args.max_len, "freeze": "",
           "lr": args.lr, "hardware": hardware_name(), "command": "python " + " ".join(sys.argv), "notes": args.notes}
    try:
        set_seed(args.seed)
        dev = device()
        train, val = load_split(TRAIN_PATH), load_split(VAL_PATH)
        vocab = build_vocab(train["text"])          # словарь только по train — иначе утечка
        Xtr, Ltr = encode(train["text"], vocab, args.max_len)
        Xva, Lva = encode(val["text"], vocab, args.max_len)
        ytr = torch.tensor(train["y"].values)

        model = LSTMClassifier(len(vocab), len(LABELS)).to(dev)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.CrossEntropyLoss()

        history, best_f1, best_state, best_epoch, bad = [], -1, None, 0, 0
        start = time.time()
        gen = torch.Generator().manual_seed(args.seed)
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(Xtr), generator=gen)
            total = 0.0
            for i in range(0, len(perm), args.batch_size):
                b = perm[i:i + args.batch_size]
                logits = model(Xtr[b].to(dev), Ltr[b])
                loss = loss_fn(logits, ytr[b].to(dev))
                optimizer.zero_grad()
                loss.backward()                      # обратное распространение ошибки
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(b)
            train_loss = total / len(Xtr)

            # валидация: loss и метрики
            model.eval()
            with torch.no_grad():
                val_logits = torch.cat([model(Xva[i:i + 128].to(dev), Lva[i:i + 128]) for i in range(0, len(Xva), 128)])
                val_loss = loss_fn(val_logits, torch.tensor(val["y"].values).to(dev)).item()
            m = compute_metrics(val["y"], val_logits.argmax(1).cpu().numpy())
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in m.items()}})
            print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_macro_f1={m['macro_f1']:.4f}")

            if m["macro_f1"] > best_f1:
                best_f1, best_epoch, bad = m["macro_f1"], epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print("Ранняя остановка")
                    break

        model.load_state_dict(best_state)
        pd.DataFrame(history).to_csv(os.path.join(RESULTS, "history", f"{run_id}.csv"), index=False)

        preds, probs = predict(model, Xva, Lva, dev)
        vm = compute_metrics(val["y"], preds)
        save_predictions(val, preds, probs, os.path.join(RESULTS, "predictions", f"{run_id}_val.csv"))
        row.update(epochs=len(history), best_epoch=best_epoch, val_accuracy=round(vm["accuracy"], 4),
                   val_macro_f1=round(vm["macro_f1"], 4), train_time_s=round(time.time() - start, 1))

        if args.eval_test:
            test = load_split(TEST_PATH)
            Xte, Lte = encode(test["text"], vocab, args.max_len)
            preds, probs = predict(model, Xte, Lte, dev)
            tm = compute_metrics(test["y"], preds)
            save_predictions(test, preds, probs, os.path.join(RESULTS, "predictions", f"{run_id}_test.csv"))
            row.update(test_accuracy=round(tm["accuracy"], 4), test_macro_f1=round(tm["macro_f1"], 4))
            # сохраняем веса и словарь для демо
            out = os.path.join(RESULTS, "models", run_id)
            os.makedirs(out, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(out, "model.pt"))
            with open(os.path.join(out, "vocab.json"), "w", encoding="utf-8") as f:
                json.dump({"vocab": vocab, "max_len": args.max_len, "labels": LABELS}, f, ensure_ascii=False)
        row["status"] = "ok"
        print(row)
    except Exception as e:
        row["status"] = f"failed: {type(e).__name__}: {e}"
        log_run(row)
        raise
    log_run(row)


if __name__ == "__main__":
    main()
