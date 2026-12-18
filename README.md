# Kazakh/Russian product review classification: BiLSTM vs fine-tuned Transformer

CSCI1409 Final Project, Option C. Author: Kazenova Ayaulym.

**Question.** Does a fine-tuned pretrained multilingual Transformer classify real product reviews
(Kazakh, Russian, mixed) better than a BiLSTM trained from scratch? Main metric: macro-F1 on my own test set.

## Categories and labeling rules

Each review gets exactly one of 5 labels. Rules were written before labeling.

| Label | Meaning | Example |
|---|---|---|
| `quality` | How it is made / works: defect, broke, tore, does not work, thin or bad material, does not keep warm | "Тауар бір аптада сынып қалды" |
| `appearance` | How it looks: color, style or look differs from the photo, looks cheap | "На фото красиво, а в жизни не очень" |
| `size_fit` | The size the buyer chose was sent, but it fits badly: runs small/large, wrong length, strange fit | "Маломерит, свой размер тесный" |
| `wrong_item` | The seller sent something other than ordered: other size, other color, other model, missing parts | "Заказала M, пришёл XL" |
| `satisfied` | Satisfied or delighted, no complaint | "Всё отлично, рахмет!" |

A `delivery` class was planned but dropped: delivery complaints were too rare among real reviews to build a usable test class.

**Boundaries between close classes:**
- `size_fit` vs `wrong_item` — *who made the mistake?* The seller sent another size → `wrong_item`. The ordered size came but does not fit (even if the buyer chose badly) → `size_fit`.
- `wrong_item` vs `quality` — the same product as on the page, but worse than described (e.g. sold as "winter", is thin) → `quality`. A different product than on the page → `wrong_item`.
- `appearance` vs `quality` — looks bad → `appearance`; made badly or material is thin / bad → `quality`. "Material is not like on the photo" → `quality` if the complaint is about the fabric itself.
- `appearance` vs `wrong_item` — color looks different from the photo → `appearance`; ordered black, received blue → `wrong_item`.
- A size remark is a complaint only if the item did not fit. "Runs small, I ordered 54 instead of 48 and it fits" → `satisfied`.
- A remark that the author softens or calls fine ("цвет темнее, но соответствует", "не как на фото, но пойдёт") is not the main complaint.

**Unclear cases:**
1. Several problems in one review → label the *main* complaint (the one the author writes the most about / does not soften). If equal: `wrong_item` > `quality` > `size_fit` > `appearance`.
2. Positive review with a complaint ("всё хорошо, но маломерит") → the complaint label.
3. Praise of the price ("за такую цену супер") or sayings like "арзанның аты арзан" without a concrete complaint → `satisfied`.
4. Removed, not labeled: reviews with no category (questions, spam, only "5"), complaints without a reason ("не понравилось"), complaints only about price, seller or returns, and reviews whose main complaint is delivery.

**Language (`lang`, labeled by hand):**
- `kk` — all words are Kazakh, including international words that exist in Kazakh dictionaries (материал, фасон, супер). Reviews typed without Kazakh letters ("ракмет", "бірак") are still `kk`. When unsure about a word, I checked sozdik.kz.
- `mixed` — Kazakh text with at least one Russian word that is not a Kazakh word, with any ending ("качествосы", "зимний деп", "но", "тема").
- `ru` — Russian text.

## Data

**Test set** — `data/test/test.csv`, 110 real product reviews (clothes and shoes) collected and labeled by hand by me from Kaspi.kz. Column `note` explains my decision for hard cases.
It was committed before any training (see commit history of this file) and never changed after.
Language is labeled by hand: `kk`, `ru`, `mixed`. Names, phones, addresses and order numbers were removed.

| | quality | appearance | size_fit | wrong_item | satisfied | total |
|---|---|---|---|---|---|---|
| test (all) | 34 | 5 | 21 | 13 | 37 | 110 |
| — kk | 7 | 1 | 5 | 1 | 9 | 23 |
| — ru | 15 | 3 | 13 | 9 | 16 | 56 |
| — mixed | 12 | 1 | 3 | 3 | 12 | 31 |

**Training data are synthetic.** `data/train/train_pool.csv` has 1,100 generated reviews
(all marked `synthetic=1`, `label_source=generated`). They were built by `tools/generate_synthetic.py` from short phrases
written with an AI assistant following the labeling rules above: optional opening + one class phrase
(sometimes "praise, but complaint") + optional closing, in Russian, Kazakh and mixed form.
The test set was not used to write these phrases. Why synthetic: there is no public labeled dataset with these
categories for Kazakh, Russian and mixed reviews, and real reviews are very unbalanced — while collecting the test set
I found few Kazakh reviews and few `appearance` / `wrong_item` complaints. Generated data gives every class and every
language enough examples. Whether a model trained on such data works on real reviews is part of what the test set measures.

**Validation data are real.** `data/val/val_real.csv` has 88 real Russian reviews of clothes from Ozon
(a different site than the test set).  Labels follow the same rules as the test set
(column `note` explains hard cases). All model choices (epochs, frozen vs full fine-tuning) are made on this set.

**Splits.** `src/prepare_data.py` removes duplicates and removes any training or validation review that matches or nearly
matches (character 5-gram Jaccard ≥ 0.8) a test review. Train = synthetic pool, val = real Ozon reviews,
test = real Kaspi reviews: three different sources, so there is no leakage between splits.

## Models

- **Baseline: BiLSTM from scratch.** Word tokens (vocabulary built on train only, min freq 2), embedding 128,
  bidirectional LSTM 128, last hidden states of both directions → dropout 0.3 → linear. Adam lr 1e-3, early stopping on val macro-F1.
- **Transformer:** `distilbert/distilbert-base-multilingual-cased`, fine-tuned with AdamW lr 3e-5, linear warmup schedule, 5 epochs, best epoch by val macro-F1.
- **Loss:** cross-entropy for both.
- **Tested choice:** frozen encoder (train only the classification head) vs full fine-tuning.

## Results

| Model | val macro-F1 | test macro-F1 (mean ± std, 3 seeds) | test accuracy |
|---|---|---|---|
| BiLSTM | 0.327 ± 0.045 | 0.484 ± 0.035 | 0.570 ± 0.037 |
| DistilBERT multilingual (full fine-tuning) | 0.458 ± 0.011 | 0.549 ± 0.010 | 0.609 ± 0.009 |

Tested choice (seed 42, validation only): full fine-tuning 0.469 vs frozen encoder 0.323 val macro-F1, so full fine-tuning was used.

Plots: `results/plots/`. Every reported number can be recomputed from `results/predictions/*_test.csv`
with `python src/evaluate.py <file>`. Full run history: `results/experiment_log.csv`.

## Reproduce

Regenerate the training pool: `python tools/generate_synthetic.py --n 1100 --seed 0 --out data/train/train_pool.csv`.

Hardware: Hardware: Google Colab, Tesla T4 GPU. Python 3.13.18. Libraries: `requirements.txt`.

```bash
pip install -r requirements.txt
python src/prepare_data.py --seed 42
python src/train_transformer.py --seed 42                 # choice: full fine-tuning (val only)
python src/train_transformer.py --seed 42 --freeze        # choice: frozen encoder (val only)
for s in 42 43 44; do python src/train_lstm.py --seed $s --eval_test; done
python src/train_transformer.py --seed 42 --eval_test --save_model
python src/train_transformer.py --seed 43 --eval_test
python src/train_transformer.py --seed 44 --eval_test
python src/summarize.py
python src/evaluate.py results/predictions/tf_len128_full_s42_test.csv
```

Or run `notebooks/run_all_colab.ipynb` top to bottom.

**Weights:** (https://drive.google.com/file/d/1NLPHDfjn-sfR5EqgREKEqGCWFTQtKcwZ/view?usp=share_link)

**Demo:**
```bash
python src/predict.py --model_dir results/models/tf_len128_full_s42 "Маломерит, свой размер тесный"
```

## Sources
- Test set: Kaspi.kz product review pages (links in `data/test/test.csv`, column `source`), copied by hand, personal data removed.
- Training: synthetic, generated by `tools/generate_synthetic.py`.
- Validation: Ozon product review pages, names removed.

