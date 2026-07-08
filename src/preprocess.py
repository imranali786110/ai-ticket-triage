"""
preprocess.py

Cleans raw ticket text before vectorisation: lowercasing, stripping
boilerplate (email headers/signatures common in ticket exports),
removing punctuation noise, and dropping empty/near-empty tickets.
"""

import re

import pandas as pd

_BOILERPLATE_PATTERNS = [
    r"from:.*?subject:",       # email header blocks sometimes embedded in ticket text
    r"sent from my \w+",
    r"\S+@\S+\.\S+",           # email addresses
    r"http\S+",                # URLs
]


def clean_text(text: str) -> str:
    t = str(text).lower()
    for pattern in _BOILERPLATE_PATTERNS:
        t = re.sub(pattern, " ", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def clean_dataset(df: pd.DataFrame, min_length: int = 15) -> pd.DataFrame:
    d = df.copy()
    d["clean_text"] = d["text"].apply(clean_text)
    d = d[d["clean_text"].str.len() >= min_length]
    d = d.dropna(subset=["category"])
    d["category"] = d["category"].str.strip()
    return d.reset_index(drop=True)
