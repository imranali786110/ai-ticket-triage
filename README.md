# AI Ticket Triage — Incident Classification Agent

An NLP classifier that reads free-text IT support tickets and predicts
their category automatically — the same core problem my production
Incident Resolution Agent solves at enterprise scale, built here on a
real public dataset so the approach is fully inspectable.

Two models are trained and compared head-to-head: a classical text
baseline (TF-IDF + Logistic Regression) and a neural network
(TF-IDF + MLPClassifier), to test whether a non-linear model actually
earns its complexity on this problem.

## Results

![Model comparison](docs/model_comparison.png)

*Logistic Regression narrowly outperforms the neural network here —
which is itself a useful, honest finding: more model complexity isn't
automatically better on short, templated ticket text. Both are
reported rather than only showing the winner.*

![Confusion matrix](docs/confusion_matrix.png)

![F1 by category](docs/f1_by_category.png)

*The model is strongest on categories with distinct vocabulary
(Access, Internal Project) and weakest where tickets legitimately
overlap in language (Administrative Rights vs. Access, Purchase vs.
Miscellaneous) — exactly the kind of ambiguity a real ticket queue
has, and worth knowing before this goes anywhere near production
auto-routing.*

> Numbers above are from the offline synthetic fixture (see below) —
> re-run `src/train.py` on the real dataset to get production numbers.

## Dataset

**IT Service Ticket Classification Dataset** (Kaggle) — real IT
support tickets labelled across 8 categories: Hardware, Access,
Storage, HR Support, Internal Project, Administrative Rights,
Purchase, Miscellaneous.

Download via the Kaggle API (`pip install kagglehub`):
```bash
python src/data_loader.py
```
(Search Kaggle for "IT Service Ticket Classification Dataset" if the
slug in `data_loader.py` has changed since — Kaggle dataset slugs
occasionally get renamed by the uploader.)

## Pipeline

```
data_loader.py   → downloads & loads raw tickets
preprocess.py    → cleans text: strips emails/URLs/boilerplate, lowercases
features.py      → TF-IDF vectorisation (+ optional sentence-embedding upgrade path)
train.py         → trains & compares Logistic Regression vs. neural network
evaluate.py       → confusion matrix, per-category F1, model comparison plots
```

## Quickstart

```bash
pip install -r requirements.txt
python src/data_loader.py     # downloads the real dataset (requires Kaggle API token)
python src/train.py           # trains both models, prints comparison + classification report
```

## Enhanced path: sentence embeddings

The TF-IDF baseline is deliberately the first thing to get working —
fast, fully offline, no external model download. `src/features.py`
also includes `build_embedding_features()`, which swaps in
`sentence-transformers` (`all-MiniLM-L6-v2`) embeddings instead of
TF-IDF. This typically helps most on short, varied free text where
word-overlap features miss paraphrases ("can't log in" vs. "access
denied on login"). Requires:
```bash
pip install sentence-transformers
```
and an internet connection on first run to fetch the pretrained model.
Not exercised by the offline test suite for that reason — treat it as
the clear next step for a production version.

## Testing without the real dataset

`tests/make_fixture.py` generates a synthetic ticket set — templated
text across the same 8 categories, with ~8% label noise injected to
simulate the real messiness of human-tagged ticket data (a dataset
that scores 100% accuracy is a sign the test data is too easy, not
that the model is unusually good). This is what produced the results
above. It is a unit-test fixture only — always validate on the real
Kaggle dataset before drawing real conclusions.

```bash
python tests/make_fixture.py
python tests/test_pipeline.py
```

## Possible extensions

- Swap in the sentence-embedding path and compare against the TF-IDF
  baseline on the real dataset
- Add a confidence threshold: below it, route to a human instead of
  auto-resolving — mirroring how a production triage agent should
  actually behave
- Multi-label support for tickets that genuinely span two categories

## About

Built by [Imran Ali Baig K](https://www.linkedin.com/in/imran-ali-baig-b5121b55/?skipRedirect=true) —
Enterprise AI Transformation & Supply Chain Technology Architect.
