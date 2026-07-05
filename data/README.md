# Dataset

Not committed to this repository (~10 MB CSV, external license). Download it from Kaggle:

<https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis>

Kaggle ships the data as two files (`twitter_training.csv` and `twitter_validation.csv`). Combine them into a single file so the project sees:

```
data/
└── twitter_training.csv   # 75,682 rows, header: TweetID,entity,sentiment,content
```

The notebook (`notebooks/twitter_sentiment_analysis_production.ipynb`) reads `data/twitter_training.csv` relative to the repository root, removes the `Irrelevant` class, and performs its own stratified 80/20 train/test split.
