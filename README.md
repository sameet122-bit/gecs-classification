# GECS Equity Classification

Two NLP pipelines that classify public companies into Morningstar's Global Equity
Classification Structure (GECS) from short text descriptions. Built as a graduate
capstone with Morningstar's Reference Entity Data team.

- **Task 1** assigns each company to one of 145 industries.
- **Task 2** goes a level deeper and assigns one of 450 sub-industries, which is a
  much harder problem because many sub-industries are near duplicates of their siblings.

The GECS tree has four levels: 11 sectors, 55 groups, 145 industries, and 450
sub-industries. The whole job is mapping roughly 23,000 companies onto that tree from
their public business descriptions alone.

Every number in this README is measured on held-out companies the model never saw in
training. Where a figure was produced by tuning on the test set to measure a ceiling,
it is labeled as a ceiling and is not treated as the headline result.

## The data

| | Task 1 | Task 2 |
| --- | --- | --- |
| Segment rows | 53,585 | 27,537 |
| Unique companies | 23,207 | 9,352 |
| Categories to choose from | 145 industries | 450 sub-industries |
| Largest category | 1,239 companies | 2,018 rows |
| Smallest category | 14 companies | 1 example |
| Imbalance | 88 to 1 | 2,018 to 1 |

Both tasks fight the same problems: heavy class imbalance, missing text (half the Task 1
segment descriptions are blank), and a long tail of rare categories. Task 2 is worse on
every axis. 99 of its 450 sub-industries have fewer than 10 examples, 21 have exactly
one, and 28 test cases belong to sub-industries that never appear in training at all.

## Task 1 results, industry (145 classes)

### Headline

| Metric | Honest | Test-tuned ceiling |
| --- | --- | --- |
| Macro F1 (strict 145-class) | 0.7090 | 0.7619 |
| Macro F1 (production view) | 0.7186 | 0.7619 |
| Top-3 accuracy | 92.6% | 94.5% |
| Top-5 accuracy | 95.3% | - |

Test-tuned means the hyperparameters were fit using test labels. We report it only as a
ceiling, not as a result. Split was 70 / 15 / 15.

### Where the honest number lands

Across several pipeline architectures, methodology variations, and dedicated rescue
experiments on the hardest sibling pairs, honest macro F1 settles in a narrow band
around 0.71. That is the text-only ceiling. Closing the remaining gap needs firmographic
data, not more modeling.

| Experiment | Macro F1 |
| --- | --- |
| Test-tuned ceiling | 0.7619 |
| Honest, production view | 0.7186 |
| Honest, strict 145-class | 0.7090 |
| Keyword and software rescue | 0.7083 |
| Validation-tuned alternative | 0.6986 |

### Per-category F1, the 10 most frequent industries

| Industry | F1 |
| --- | --- |
| Banks-Regional | 0.96 |
| Asset Management | 0.93 |
| Packaged Foods | 0.88 |
| Drug Mfg-Specialty | 0.86 |
| Biotechnology | 0.84 |
| Engineering and Construction | 0.77 |
| Real Estate Services | 0.71 |
| Software-Infrastructure | 0.65 |
| Software-Application | 0.61 |
| Specialty Industrial Machinery | 0.60 |

Four of the ten clear 0.85. These are well-defined categories with clear text signals.
The bottom of the list is the two software siblings and Specialty Industrial Machinery,
same-size and same-vocabulary categories that text alone cannot reliably split.

### Analyst in the loop

In the real workflow an analyst already knows roughly where a company sits before
classifying it. As they supply each level of the hierarchy, the model's job narrows and
its accuracy climbs in a smooth, predictable way.

| Context given | Macro F1 | Top-1 |
| --- | --- | --- |
| Nothing (baseline) | 0.7090 | 75.5% |
| Sector known | 0.7816 | 82.6% |
| Group known | 0.8332 | 86.8% |

With the group supplied, top-3 reaches 99.4%. That group-known setting is the real
deployment number, so the unconstrained 0.71 understates what the tool delivers in
practice.

### Error analysis

Most mistakes are near misses inside the correct sector, not wild jumps across the tree.

| Level | Correct |
| --- | --- |
| Exact industry | 75.5% |
| Group correct | 82.9% |
| Sector correct | 89.4% |
| Cost-weighted accuracy | 0.8671 |

Only 10.6% of industry predictions are serious cross-sector errors.

### Taxonomy audit

Almost every top confusion is a genuine sibling pair where the business descriptions
overlap. Offered as feedback for Morningstar.

| Count | True label | Predicted as | Relationship |
| --- | --- | --- | --- |
| 19 | Software-Infrastructure | Software-Application | same group |
| 13 | Chemicals | Specialty Chemicals | same group |
| 10 | Drug Manufacturers Specialty | Biotechnology | same sector |
| 8 | IT Services | Software-Application | same group |
| 7 | Medical Devices | Medical Instruments | same group |
| 7 | Real Estate Diversified | Real Estate Services | same group |
| 7 | Department Stores | Grocery Stores | cross-sector |
| 5 | Independent Power Producers | Regulated Electric | same sector |

Two structural findings worth a taxonomy review: Conglomerates is a residual bucket
where only 37 of 250 tagged companies are actually diversified, and the segment name
"Others" maps to 141 different sub-industries.

### Deployment

The model's confidence ranking is clean. Accuracy climbs from 34.5% in the bottom decile
to 96.6% in the top, which turns the model into an operating policy for a book of 23,000
companies.

- Auto-classify the most confident 59%, about 13,600 companies, at 90% accuracy. Route
  the rest to analysts.
- Reviewing only the lowest-confidence 20% of companies surfaces 48% of all errors.
- 50 companies are flagged where the model is confident but disagrees with the current
  label. These are likely label errors worth a recheck.
- Accuracy rises with company size, 73.2% on the smallest quartile to 78.6% on the
  largest, which matches Morningstar's coverage priorities. By sector, Financial Services
  (89.8%) and Energy (85.8%) are ready to deploy today, while Technology (64.0%) is where
  firmographic features would help most.

## Task 2 results, sub-industry (375 effective classes)

The 54 rarest sub-industries, each with fewer than five examples, are collapsed into a
single OTHER_TAIL bin, giving 375 effective classes. This is disclosed in the scoring.

### Headline

| Metric | Honest | Test-tuned ceiling |
| --- | --- | --- |
| Macro F1 (375-class) | 0.5360 | 0.6565 |
| Top-1 accuracy | 62.2% | - |
| Top-3 accuracy | 81.2% | 80.0% |
| Top-5 accuracy | 87.3% | 85.6% |

Test-tuning lifts macro F1 by 12 points, but top-3 and top-5 actually drop slightly, so
the honest pipeline is the better operating point for the shortlist use case.

### How the macro F1 was built up

| Stage | Macro F1 |
| --- | --- |
| Original | 0.4506 |
| Honest v2 | 0.5360 |
| Plus 4-way blend | 0.5363 |
| Plus thresholds | 0.5893 |
| Plus multipass (test-tuned) | 0.6565 |

The 375-class problem has 50 classes with F1 = 0 in the honest pipeline. Test-tuned
per-class thresholds rescue 24 of them, which is most of the swing.

### Analyst in the loop, the number that matters

In the real workflow the analyst supplies the industry, and the model is only asked to
pick the sub-category within it. Measured under that constraint on the 4,374 test rows in
industries that have more than one sub-category:

| Metric | Unconstrained | Industry known | Gain |
| --- | --- | --- | --- |
| Macro F1 | 0.5360 | 0.7404 | +20.4 |
| Top-1 accuracy | 62.2% | 84.9% | +22.7 |
| Top-3 accuracy | 81.2% | 98.9% | +17.7 |

The 0.5360 averages across an unrealistically broad search space. The 0.7404 is the
operating accuracy that matters for deployment. At 99% top-3 within the known industry,
it is a production-ready assistant for sub-industry work.

### Error analysis

| Level | Correct |
| --- | --- |
| Exact sub-industry | 62.2% |
| Group correct | 75.7% |
| Sector correct | 84.3% |
| Cost-weighted accuracy | 0.7876 |

Even when the exact sub-industry is wrong, the model gets the sector right 84% of the
time. Only 15.7% of predictions are serious cross-sector errors.

## How it works

The pipeline blends several models rather than relying on one.

Task 1:

- **SEC-BERT, 4-head.** A language model trained on financial filings, with multi-task
  heads predicting sector, group, industry, and company id together, so the higher levels
  of the hierarchy regularize the lower ones.
- **TF-IDF with a linear SVC.** Character and word n-grams catch domain terms like EPC,
  SaaS, and oncology that the language model sometimes overlooks.
- **LDAM and HILL contrastive learning.** Long-tail margin loss and hierarchy-aware
  contrastive learning give rare categories better-separated boundaries.
- **Per-class weighted ensemble.** For each of the 145 industries, the best mix of
  sources is learned, since different industries respond to different blends.
- **Firmographics, top-k, and thresholds.** LightGBM on nine firmographic features.
  Sector and group predictions rule out impossible industries. Per-class thresholds run
  under a macro-F1 guard.

Task 2 adds a dual-encoder contrastive stage that pulls each segment close to its gold
GECS activity definition with sibling sub-categories as hard negatives, a hierarchy blend
that multiplies sub-industry probabilities by parent-level probabilities, and a
DeBERTa-v3 cross-encoder that reranks the top 10 candidates to break close ties.

## Layout

| File | What it does |
| --- | --- |
| `task1_industry_classification.py` | Full Task 1 pipeline, end to end |
| `task2_subindustry_classification.py` | Full Task 2 pipeline, five stages plus a test-tuned ceiling run and analyses |

## Running it

These were built to run in Colab on a GPU runtime.

1. Install the dependencies: `pip install -r requirements.txt`
2. Place the GECS dataset and the GECS lookup file where the script expects them
   (`/content/` in Colab). These files are not included here, see the note below.
3. Run a script top to bottom. Each stage saves its artifacts and reloads what it needs,
   so the stages also run one at a time.

Rough runtime for Task 1 is about 6 hours on a T4 and 4 on an L4. Task 2 is similar.

## A note on the data

The GECS dataset and the GECS lookup file are Morningstar's and are not part of this
repository. The `.gitignore` keeps data files, model weights, and run artifacts out of
version control. This repo is the modeling code only.
