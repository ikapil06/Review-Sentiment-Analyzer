# AI-Powered Product Review Sentiment Analyzer

Online shops get more reviews than anyone can read. This project classifies reviews as positive, negative or neutral, finds which product aspects cause complaints, and lists products to check.

## Run

```
pip install -r requirements.txt
python ../setup_data.py "path to the course folder"   (once, for all projects)
python prepare.py
python train.py
python insights.py
python analyze.py
streamlit run app.py
```

## Files

- `prepare.py`: cleaning and split
- `train.py`: models and scores
- `insights.py`: aspects and business summary
- `analyze.py`: score one review
- `app.py`: web page
- `outputs/`: results
- `screenshots/`: the app running
- `Project_Report.docx`: full report

## Results

**Scores on 33,029 unseen reviews**

| Model | Accuracy | Macro F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---|---|---|---|
| Always positive | 79% | 0.29 | 0.00 | 0.00 | 0.88 |
| VADER lexicon | 89% | 0.67 | 0.79 | 0.26 | 0.94 |
| Logistic regression | 93% | 0.79 | 0.88 | 0.53 | 0.97 |
| Logistic regression, balanced classes | 92% | 0.77 | 0.85 | 0.50 | 0.96 |

Business summary from the data:
- Based on 60,000 reviews (random sample of the cleaned data).
- 79% positive, 15% negative, 6% neutral.
- Highest share of complaints: durability, 65% of 1,394 mentions are negative.
- Most complaints in number: quality / build, 2,599 negative mentions.
- Product to check first: Men Black Sandal, 50% negative over 193 reviews. Main issues: quality / build (38), packaging / damage (13), price / value (9).
- 1,290 reviews (2.1%) have text and star rating that disagree. These are worth a manual look.
- The file has no dates, so changes over time cannot be measured.

## Limits

- Sarcasm is not handled well. Wow, broke on the first day. Amazing quality. is scored neutral.
- The final model was chosen by its test score between two versions, so that score is slightly optimistic.
- The brief asks for trends. The file has no dates, so change over time cannot be measured.
- A TF-IDF model was used instead of an LLM, because it scores 33,029 test reviews in seconds on a laptop.
