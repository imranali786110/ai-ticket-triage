"""
test_pipeline.py

Verifies the full ticket-triage pipeline runs end-to-end on the
synthetic fixture and produces sane output.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import load_raw  # noqa: E402
from make_fixture import make_synthetic_tickets  # noqa: E402
from preprocess import clean_dataset, clean_text  # noqa: E402
from train import train_and_compare  # noqa: E402

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tickets_SAMPLE.csv")


def ensure_fixture():
    if not os.path.exists(FIXTURE_PATH):
        df = make_synthetic_tickets()
        df.to_csv(FIXTURE_PATH, index=False)


def test_clean_text_strips_urls_and_emails():
    dirty = "Please help, contact me at foo@bar.com or see http://example.com ASAP!!"
    cleaned = clean_text(dirty)
    assert "@" not in cleaned
    assert "http" not in cleaned
    assert cleaned == cleaned.lower()


def test_clean_dataset_drops_short_tickets():
    ensure_fixture()
    raw = load_raw(FIXTURE_PATH)
    df = clean_dataset(raw, min_length=15)
    assert (df["clean_text"].str.len() >= 15).all()


def test_pipeline_runs_and_beats_random_chance():
    ensure_fixture()
    raw = load_raw(FIXTURE_PATH)
    df = clean_dataset(raw)
    n_categories = df["category"].nunique()
    outcome = train_and_compare(df)

    best = outcome["results"][outcome["best_name"]]
    random_chance = 1 / n_categories
    assert best["accuracy"] > random_chance * 2  # comfortably beats random guessing


def test_both_models_trained():
    ensure_fixture()
    raw = load_raw(FIXTURE_PATH)
    df = clean_dataset(raw)
    outcome = train_and_compare(df)
    assert "logistic_regression" in outcome["results"]
    assert "neural_network" in outcome["results"]
