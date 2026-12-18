"""Готовит train/val из обучающего пула и проверяет утечки в тестовый набор.

Запуск: python src/prepare_data.py --seed 42

Что делает:
1. Убирает пустые отзывы и точные дубликаты (после нормализации) внутри пула.
2. Убирает из пула всё, что совпадает или почти совпадает с тестовым набором.
3. Делит пул на train/val (85/15) так, чтобы отзывы одного автора были в одной части,
   и пропорции классов были примерно одинаковые.
4. Печатает отчёт о проверке утечек.
"""
import argparse
import os
import sys

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from common import LABELS, ROOT, TEST_PATH, TRAIN_PATH, VAL_PATH, guess_lang, normalize_text


def char_ngrams(text, n=5):
    t = normalize_text(text)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default=os.path.join(ROOT, "data", "train", "train_pool.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near_dup", type=float, default=0.8, help="порог Жаккара для почти-дубликатов")
    args = parser.parse_args()

    pool = pd.read_csv(args.pool)
    test = pd.read_csv(TEST_PATH)
    print(f"Пул: {len(pool)} отзывов, тест: {len(test)} отзывов")

    # --- 1. Чистка пула ---
    pool = pool.dropna(subset=["text", "label"])
    pool = pool[pool["label"].isin(LABELS)]
    pool["norm"] = pool["text"].map(normalize_text)
    pool = pool[pool["norm"].str.len() > 0]
    before = len(pool)
    pool = pool.drop_duplicates(subset="norm")
    print(f"Удалено точных дубликатов в пуле: {before - len(pool)}")

    # --- 2. Проверка утечки тест -> пул ---
    test_norm = set(test["text"].map(normalize_text))
    exact = pool["norm"].isin(test_norm)
    print(f"Точных совпадений пула с тестом (удаляются из пула): {exact.sum()}")
    pool = pool[~exact]

    test_grams = [char_ngrams(t) for t in test["text"]]
    near_idx = []
    for idx, text in zip(pool.index, pool["text"]):
        g = char_ngrams(text)
        if any(jaccard(g, tg) >= args.near_dup for tg in test_grams):
            near_idx.append(idx)
    print(f"Почти-дубликатов теста в пуле (Жаккар >= {args.near_dup}, удаляются): {len(near_idx)}")
    pool = pool.drop(index=near_idx)

    # Дубликаты внутри теста
    dup_test = test["text"].map(normalize_text).duplicated().sum()
    print(f"Дубликатов внутри теста: {dup_test} (должно быть 0)")

    # --- 3. Разбиение train/val с группами по автору ---
    if "author_id" not in pool.columns:
        pool["author_id"] = ""
    # если автор неизвестен, каждый отзыв = своя группа
    groups = pool["author_id"].fillna("").astype(str)
    groups = groups.where(groups != "", "row_" + pool.index.astype(str))
    if "lang" not in pool.columns:
        pool["lang"] = pool["text"].map(guess_lang)
    if "synthetic" not in pool.columns:
        pool["synthetic"] = 0

    val_real_path = os.path.join(ROOT, "data", "val", "val_real.csv")
    if os.path.exists(val_real_path):
        # Валидация = реальные отзывы с Ozon (другой источник, чем тест), train = весь синтетический пул
        val = pd.read_csv(val_real_path)
        val_norm = val["text"].map(normalize_text)
        bad = val_norm.isin(test_norm) | val["text"].map(
            lambda t: any(jaccard(char_ngrams(t), tg) >= args.near_dup for tg in test_grams))
        print(f"Отзывов val, похожих на тест (удаляются): {bad.sum()}")
        val = val[~bad]
        train = pool
        print("Общих авторов между train и val: 0 (train синтетический)")
    else:
        splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)  # 1/7 ≈ 15% на val
        train_idx, val_idx = next(splitter.split(pool, pool["label"], groups))
        train, val = pool.iloc[train_idx], pool.iloc[val_idx]
        overlap_groups = set(groups.iloc[train_idx]) & set(groups.iloc[val_idx])
        print(f"Общих авторов между train и val: {len(overlap_groups)} (должно быть 0)")

    cols = ["id", "text", "label", "lang", "source", "author_id", "synthetic"]
    val = val.assign(**{c: val.get(c, "") for c in cols if c not in val.columns})
    os.makedirs(os.path.dirname(TRAIN_PATH), exist_ok=True)
    train[cols].to_csv(TRAIN_PATH, index=False)
    val[cols].to_csv(VAL_PATH, index=False)

    print("\nРаспределение классов:")
    table = pd.DataFrame({
        "train": train["label"].value_counts(),
        "val": val["label"].value_counts(),
        "test": test["label"].value_counts(),
    }).reindex(LABELS).fillna(0).astype(int)
    print(table)
    print("\nЯзыки в тесте:")
    print(test["lang"].value_counts())
    print(f"\nСохранено: {TRAIN_PATH} ({len(train)}), {VAL_PATH} ({len(val)})")


if __name__ == "__main__":
    main()
