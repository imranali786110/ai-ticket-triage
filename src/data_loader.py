"""
data_loader.py

Loads the IT Service Ticket Classification dataset — real IT support
tickets labelled by category (Hardware, Access, Storage, HR Support,
Internal Project, Administrative Rights, Purchase, Miscellaneous).

Source: Kaggle — "IT Service Ticket Classification Dataset"
(search Kaggle for this exact title if the slug below has changed;
Kaggle dataset slugs occasionally get renamed by the uploader).

Download via the Kaggle API:
    pip install kagglehub
    python src/data_loader.py

This mirrors, on real public data, the same problem your Incident
Resolution Agent solves in production: given free-text ticket content,
predict the category so it can be auto-routed / auto-resolved.
"""

import os
import pandas as pd

KAGGLE_DATASET_SLUG = "adisongoh/it-service-ticket-classification-dataset"
LOCAL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tickets.csv")


def download_dataset(dest: str = LOCAL_PATH) -> str:
    """
    Downloads the real Kaggle IT ticket dataset if not already present.
    Requires a Kaggle account + API token (~/.kaggle/kaggle.json).
    See: https://github.com/Kaggle/kaggle-api#api-credentials
    """
    if os.path.exists(dest):
        print(f"Dataset already present at {dest}")
        return dest

    import kagglehub

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading '{KAGGLE_DATASET_SLUG}' from Kaggle ...")
    path = kagglehub.dataset_download(KAGGLE_DATASET_SLUG)
    print(f"Downloaded to {path} — copy/rename the CSV to {dest}")
    return path


def load_raw(path: str = LOCAL_PATH) -> pd.DataFrame:
    """
    Expected columns: `Document` (free-text ticket body) and
    `Topic_group` (category label). Renamed here to `text` / `category`
    for clarity throughout the pipeline.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Run `python src/data_loader.py` first (requires a Kaggle "
            "API token), or point `path` at your own copy of the CSV."
        )
    df = pd.read_csv(path)
    df = df.rename(columns={"Document": "text", "Topic_group": "category"})
    return df[["text", "category"]].dropna()


if __name__ == "__main__":
    download_dataset()
