"""Cleans Dataset-SA.csv and splits it so that no review text appears in both train and test."""
import json
import os
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PROJECT_DATA", HERE / "data"))
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def clean(text):
    text = re.sub(r"\?{2,}", " ", str(text))                   # emoji were saved as ?????
    text = re.sub(r"read more\b", " ", text, flags=re.I)
    text = re.sub(r"([a-z])([.!,])([A-Za-z])", r"\1\2 \3", text)
    return re.sub(r"\s+", " ", text).strip()


def load():
    raw = pd.read_csv(DATA / "Dataset-SA.csv")
    df = raw.copy()
    df["Rate"] = pd.to_numeric(df.Rate, errors="coerce")
    df["product_price"] = pd.to_numeric(df.product_price, errors="coerce")
    df = df.dropna(subset=["Rate", "Summary"])
    df["product"] = df.product_name.map(lambda n: clean(re.sub(r"[^ -~]+", " ", n))).str.slice(0, 80)
    title = df.Review.fillna("").map(clean)
    body = df.Summary.map(clean)
    df["text"] = (title + ". " + body).str.strip(". ")
    df = df[df.text.str.len() > 2]
    before = len(df)
    df = df.drop_duplicates(["product", "text", "Sentiment"])
    report = {"rows_in_file": len(raw), "removed_broken_rating_or_no_text": len(raw) - before,
              "removed_duplicates": before - len(df), "rows_used": len(df),
              "no_review_title": int(raw.Review.isna().sum()),
              "labels": df.Sentiment.value_counts().to_dict(),
              "average_rating_by_label": df.groupby("Sentiment").Rate.mean().round(2).to_dict()}
    return df[["product", "product_price", "Rate", "text", "Sentiment"]].reset_index(drop=True), report


def split(df):
    """Short reviews such as "good product" repeat across products. Grouping by text stops leakage."""
    key = df.text.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(df, groups=key))
    return df.iloc[train], df.iloc[test]


if __name__ == "__main__":
    data, info = load()
    a, b = split(data)
    info.update(train=len(a), test=len(b))
    (OUT / "data_report.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
