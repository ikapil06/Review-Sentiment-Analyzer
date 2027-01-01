"""
Trains and compares sentiment models. The star rating is never used as an input,
because the labels follow it closely and it would not exist for free-text feedback.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from prepare import OUT, load, split

LABELS = ["negative", "neutral", "positive"]


def features():
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=150000)),
        ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=150000)),
    ])                                                         # letter groups cope with spelling mistakes


def vader_predict(texts):
    tool = SentimentIntensityAnalyzer()
    score = np.array([tool.polarity_scores(t)["compound"] for t in texts])
    return np.where(score >= 0.05, "positive", np.where(score <= -0.05, "negative", "neutral"))


def summary(name, truth, guess):
    r = classification_report(truth, guess, labels=LABELS, output_dict=True, zero_division=0)
    return {"model": name, "accuracy": round(float(np.mean(np.asarray(truth) == np.asarray(guess))), 4),
            "macro_f1": round(f1_score(truth, guess, average="macro"), 4), **{f"f1_{l}": round(r[l]["f1-score"], 4) for l in LABELS}}


def main():
    df, _ = load()
    train, test = split(df)
    rows = []
    base = DummyClassifier(strategy="most_frequent").fit(train.text, train.Sentiment)
    rows.append(summary("Always positive", test.Sentiment, base.predict(test.text)))
    rows.append(summary("VADER lexicon", test.Sentiment, vader_predict(test.text)))
    print(rows, flush=True)
    vectors = features()
    X, X_test = vectors.fit_transform(train.text), vectors.transform(test.text)
    models = {}
    for name, weight in (("Logistic regression", None), ("Logistic regression, balanced classes", "balanced")):
        models[name] = LogisticRegression(C=4, max_iter=300, class_weight=weight, solver="saga", tol=5e-3, random_state=0).fit(X, train.Sentiment)
        rows.append(summary(name, test.Sentiment, models[name].predict(X_test)))
        print(rows[-1], flush=True)
    best = max(rows[2:], key=lambda r: r["macro_f1"])["model"]
    joblib.dump(make_pipeline(vectors, models[best]), OUT / "sentiment_model.joblib", compress=3)
    guess = models[best].predict(X_test)
    matrix = confusion_matrix(test.Sentiment, guess, labels=LABELS)
    wrong = test.assign(predicted=guess)[lambda d: d.predicted != d.Sentiment].sample(12, random_state=3)
    (OUT / "metrics.json").write_text(json.dumps({"train": len(train), "test": len(test), "models": rows, "chosen": best,
        "confusion": matrix.tolist(), "errors": wrong[["text", "Rate", "Sentiment", "predicted"]].to_dict("records")}, indent=2))
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{matrix[i, j]:,}\n{share[i, j]:.0%}", ha="center", va="center", color="white" if share[i, j] > 0.55 else "#222")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS, xlabel="predicted", ylabel="actual", title="Test set confusion")
    fig.tight_layout()
    fig.savefig(OUT / "confusion.png", dpi=140)
    print("saved", best)


if __name__ == "__main__":
    main()
