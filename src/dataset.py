import json
import re
import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "goemotions.json")


def _clean(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data() -> pd.DataFrame:
    with open(DATA_PATH) as f:
        rows = json.load(f)

    df = pd.DataFrame(rows)[["text", "label"]]
    df["text"] = df["text"].apply(_clean)
    df = df[df["text"].str.len() >= 5].reset_index(drop=True)
    return df


def split(df: pd.DataFrame, val_size: float = 0.2, seed: int = 42):
    train, val = train_test_split(
        df, test_size=val_size, stratify=df["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)


def summary(df: pd.DataFrame, name: str = "dataset") -> None:
    pos = df["label"].sum()
    total = len(df)
    print(f"[{name}] {total} rows | hesitation=1: {pos} ({100*pos/total:.1f}%) "
          f"| hesitation=0: {total-pos} ({100*(total-pos)/total:.1f}%)")
