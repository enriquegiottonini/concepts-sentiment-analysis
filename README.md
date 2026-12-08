# concepts-sentiment-analysis

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)

Sentiment analysis with logistic regression, written from scratch in plain Python (no NumPy, no
scikit-learn), to practice the concepts behind it:

- a hand-written tokenizer (stop words, mentions, hashtags, simple suffix stripping);
- frequency features: for each tweet, how often its words appear in positive and in negative tweets;
- the sigmoid, the log loss and batch gradient descent;
- a 70 / 15 / 15 train, validation and test split.

## How to run

```bash
python main.py
```

It reads the first 100 lines of `Ukraine_10K_tweets_sentiment_analysis.csv`, keeps the 62 tweets labeled
Positive or Negative, trains, and prints the loss and accuracy every 10 steps, then the validation
accuracy (0.70) and one example prediction.

`dataset.txt` is a smaller hand-made set of tweets labeled 1 (positive) or 0 (negative). `main.py` has
commented-out lines to use it instead.

## License

The code in this repository is licensed under [GPL-3.0](LICENSE).
