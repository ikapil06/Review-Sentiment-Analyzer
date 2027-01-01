"""
Aspects, recurring issues and business summary.

Each review is cut into clauses, and each clause is matched to an aspect and scored on its own.
So "sound is great but battery is bad" counts as good sound and bad battery.
"""
import json
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from prepare import OUT, load

ASPECTS = {
    "quality / build": r"qualit\w*|build|material|plastic|finish\w*|flimsy|sturdy|cheap(?:ly)? made",
    "price / value": r"price|value|money|worth|expensive|costly|budget",
    "delivery": r"deliver\w*|courier|shipping|arrived|late\b",
    "packaging / damage": r"packag\w*|packing|damaged?|broken|scratch\w*|dent\w*",
    "sound": r"sound|bass|audio|noise|noisy|mic\b|volume",
    "battery / charging": r"batter\w*|charg\w*|backup",
    "size / fit": r"\bsize\b|\bfit\w*|small|large|tight|loose|length",
    "durability": r"stopped working|not working|dead|defect\w*|after \w+ (?:days?|weeks?|months?)|durab\w*|died",
    "service / returns": r"service|support|return\w*|refund\w*|replace\w*|customer care|warranty|installation",
    "colour / look": r"colou?r|design|looks?\b|look(?:ing)?\b|style",
    "cooling": r"cool(?:ing|er)|air flow|airflow",
}
COMPILED = {k: re.compile(rf"\b(?:{v})", re.I) for k, v in ASPECTS.items()}


def clauses(text):
    parts = re.split(r"[.!?;,]|\b(?:but|however|although|though|except|only)\b", text, flags=re.I)
    return [p.strip() for p in parts if len(p.split()) >= 2]


class Analyzer:
    def __init__(self):
        self.model = joblib.load(OUT / "sentiment_model.joblib")

    def analyse(self, text):
        labels, chances = self.model.classes_, self.model.predict_proba([text])[0]
        parts = [(c, a) for c in clauses(text) for a, p in COMPILED.items() if p.search(c)]
        found = {}
        if parts:
            for (c, a), s in zip(parts, self.model.predict([c for c, _ in parts])):
                found.setdefault(a, []).append((s, c))
        signs = {s for v in found.values() for s, _ in v}
        return {"sentiment": labels[chances.argmax()], "confidence": float(chances.max()),
                "scores": dict(zip(labels, chances.round(3).tolist())), "aspects": found,
                "mixed": {"positive", "negative"} <= signs}


def aspect_table(df, model):
    rows = [(i, c, a) for i, t in zip(df.index, df.text) for c in clauses(t) for a, p in COMPILED.items() if p.search(c)]
    table = pd.DataFrame(rows, columns=["review", "clause", "aspect"])
    table["sentiment"] = model.predict(table.clause)
    table["product"] = table.review.map(df["product"])
    return table


def main(sample=60000):
    df, _ = load()
    df = df.sample(min(sample, len(df)), random_state=1)
    analyzer = Analyzer()
    table = aspect_table(df, analyzer.model)
    by = table.pivot_table(index="aspect", columns="sentiment", values="review", aggfunc="count", fill_value=0)
    by["mentions"] = by.sum(axis=1)
    by["negative_share"] = (by.negative / by.mentions).round(3)
    by = by.sort_values("negative_share", ascending=False)
    by.to_csv(OUT / "aspects.csv")

    stats = df.groupby("product").agg(reviews=("text", "size"), negative_share=("Sentiment", lambda s: (s == "negative").mean()),
                                      rating=("Rate", "mean"))
    worst = stats[stats.reviews >= 100].nlargest(10, "negative_share").round(3)
    issues = table[table.sentiment == "negative"].groupby(["product", "aspect"]).size()
    worst["main_issues"] = [", ".join(f"{a} ({n})" for a, n in issues[p].nlargest(3).items()) if p in issues.index.get_level_values(0) else "" for p in worst.index]
    worst.to_csv(OUT / "products_to_check.csv")

    mismatch = df[((df.Sentiment == "positive") & (df.Rate <= 2)) | ((df.Sentiment == "negative") & (df.Rate >= 4))]
    top = by.index[0]
    most = by.negative.idxmax()
    lines = [f"Based on {len(df):,} reviews (random sample of the cleaned data).",
             f"{(df.Sentiment == 'positive').mean():.0%} positive, {(df.Sentiment == 'negative').mean():.0%} negative, {(df.Sentiment == 'neutral').mean():.0%} neutral.",
             f"Highest share of complaints: {top}, {by.negative_share.iloc[0]:.0%} of {by.mentions.iloc[0]:,} mentions are negative.",
             f"Most complaints in number: {most}, {by.negative[most]:,} negative mentions.",
             f"Product to check first: {worst.index[0]}, {worst.negative_share.iloc[0]:.0%} negative over {worst.reviews.iloc[0]} reviews. Main issues: {worst.main_issues.iloc[0]}.",
             f"{len(mismatch):,} reviews ({len(mismatch) / len(df):.1%}) have text and star rating that disagree. These are worth a manual look.",
             "The file has no dates, so changes over time cannot be measured."]
    (OUT / "business_summary.txt").write_text("\n".join(f"- {l}" for l in lines), encoding="utf8")
    (OUT / "insights.json").write_text(json.dumps({"summary": lines}, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4.4))
    share = by[["negative", "neutral", "positive"]].div(by.mentions, axis=0)[::-1]
    left = 0
    for name, colour in (("negative", "#c2452d"), ("neutral", "#b9bcc4"), ("positive", "#2563a6")):
        ax.barh(share.index, share[name], left=left, color=colour, label=name)
        left = left + share[name]
    ax.set(title="Sentiment by product aspect", xlabel="share of mentions", xlim=(0, 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(OUT / "aspects.png", dpi=140)
    print("\n".join(lines))
    print(by.to_string())


if __name__ == "__main__":
    main()
