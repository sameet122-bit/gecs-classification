# GECS Equity Classification

Two NLP pipelines that classify public companies into Morningstar's Global Equity
Classification Structure (GECS) from short text descriptions. Built as a graduate
capstone with Morningstar's Reference Entity Data team.

- **Task 1** assigns each company to one of 145 industries.
- **Task 2** goes a level deeper and assigns one of 375 sub-industries, which is a
  much harder problem because many sub-industries are near duplicates of their siblings.

## Results

All numbers below are the honest, held-out test results. Where a number was produced
by tuning on the test set to measure a ceiling, it is labeled as such and is not
treated as the headline figure.

### Task 1, industry (145 classes)

| Metric | Score |
| --- | --- |
| Macro F1 | 0.7090 |
| Top-3 accuracy | 92.6% |
| Top-3 with analyst in the loop | 0.8332 |
| Sector-level macro F1 | 0.9002 |
| Group-level macro F1 | 0.7896 |

### Task 2, sub-industry (375 classes)

| Metric | Score |
| --- | --- |
| Macro F1 | 0.5360 |
| Top-1 accuracy | 62.2% |
| Macro F1 within the correct industry (oracle) | 0.7404 |

The within-industry number matters because most of the difficulty is telling apart
sub-industries that share a parent. When the industry is known, the model separates
the children well.

## How it works

The pipeline blends several models rather than relying on one:

- **SECBERT** fine-tuned with a multi-head setup that predicts sector, group, and
  industry together, so the higher levels of the hierarchy regularize the lower ones.
- **TF-IDF with a linear SVC** as a strong, fast lexical baseline.
- **LightGBM** on firmographic features.
- **LDAM contrastive training** to handle the long tail of rare classes.
- **Per-class weighted ensembling** that learns how much to trust each model per class.
- **A DeBERTa or cross-encoder reranker** that rescores the top candidates.

Task 2 adds a dual-encoder contrastive stage and a cross-encoder boost on top of the
Task 1 style blend, then folds the 54 rarest sub-industries into a single tail bin to
keep them from poisoning the macro average.

## Layout

| File | What it does |
| --- | --- |
| `task1_industry_classification.py` | Full Task 1 pipeline, end to end |
| `task2_subindustry_classification.py` | Full Task 2 pipeline, built in five stages plus a test-tuned ceiling run and analyses |

## Running it

These were built to run in Colab on a GPU runtime.

1. Install the dependencies: `pip install -r requirements.txt`
2. Place the GECS dataset and the GECS lookup file where the script expects them
   (`/content/` in Colab). These files are not included here, see the note below.
3. Run a script top to bottom. Each stage saves its artifacts and reloads what it
   needs, so the stages also run one at a time.

Rough runtime for Task 1 is about 6 hours on a T4 and 4 on an L4. Task 2 is similar.

## A note on the data

The GECS dataset and the GECS lookup file are Morningstar's and are not part of this
repository. The `.gitignore` keeps data files, model weights, and run artifacts out of
version control. This repo is the modeling code only.
