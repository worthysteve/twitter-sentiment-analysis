# Comparative Sentiment Analysis of Twitter Data Using Machine Learning, Lexicon-Based Methods, and Transformer Models

Classifies tweets as **Negative**, **Neutral**, or **Positive**, and compares six different ways of getting there: three TF-IDF classifiers I trained myself, two lexicon-based tools, and a pretrained transformer. Built on Kaggle's [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) dataset, with a Streamlit app on top for trying it out interactively.

## Why sentiment analysis on tweets

Tweets are short, messy, and full of slang, sarcasm, and abbreviations, which makes them a genuinely hard target for text classification - a lot more interesting than running the same model on product reviews or news headlines. I wanted to see how far a classic TF-IDF + classifier pipeline could get versus off-the-shelf tools like TextBlob and VADER, and how both stack up against a transformer that's never seen this dataset.

## Dataset

74,682 training tweets and 1,000 validation tweets from Kaggle, which I merged into one file and re-split myself (80/20, stratified) rather than treating them as a fixed train/val pair - that gave me control over the split and let me check for leakage properly.

| Column | Description | Role |
| --- | --- | --- |
| `TweetID` | Tweet record identifier | Not used as a feature |
| `entity` | Topic/brand/game the tweet is about | Used for EDA only |
| `sentiment` | Negative, Neutral, Positive, or Irrelevant | Target |
| `content` | The tweet text | Model input |

The dataset ships with a fourth label, `Irrelevant`, for tweets that are off-topic for the entity they were tagged with (17.5% of the data). Since this project is only about sentiment polarity, I dropped those rows after confirming the count, then validated that only Negative/Neutral/Positive remained. After also dropping missing content, exact duplicates, and rows that ended up empty after cleaning, I was left with 58,222 tweets - 46,577 for training, 11,645 for testing.

## What's in the notebook

- Class distribution, entity breakdown, and tweet length by sentiment
- Part-of-speech tagging and named entity recognition with spaCy (including a few example tweets with entities highlighted)
- Bag-of-words, bigram/trigram frequency, and LDA topic modelling
- Text cleaning: lowercasing, URL/number/punctuation removal, tokenization, stopword removal (keeping negation words like "not" and "never", since dropping them flips the meaning of a sentence), and lemmatization
- TF-IDF feature extraction and three classifiers: Logistic Regression, SVM, Random Forest
- TextBlob and VADER scored on the same test set
- BERTweet (`finiteautomata/bertweet-base-sentiment-analysis`) run zero-shot for comparison
- A model comparison table and confusion matrices for every classifier

## Results

All six methods scored on the same 11,645-tweet test set:

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Random Forest** | **90.7%** | **0.906** |
| Logistic Regression | 76.5% | 0.761 |
| SVM | 74.4% | 0.737 |
| BERTweet (zero-shot) | 63.6% | 0.616 |
| VADER | 50.2% | 0.467 |
| TextBlob | 48.4% | 0.468 |

Random Forest comes out on top by a solid margin, which makes sense given a dataset this size and TF-IDF's high-dimensional sparse features. Logistic Regression and SVM land close together. TextBlob and VADER trail well behind, which isn't surprising - they're rule-based and were never trained on this data, and this dataset leans heavily on gaming and tech brand names that neither lexicon has any special handling for.

## The Streamlit app

- **Analyze a tweet** - type or pick an example, get a predicted sentiment and confidence score
- **Batch CSV** - upload a CSV, choose the text column, run predictions, download the results
- **Data & NLP Insights** - all the charts from the notebook (class distribution, entity/POS/NER breakdowns, n-grams, topic modelling, model comparison, confusion matrices), plus example tweets with named entities highlighted
- **About & performance** - project details and the full model comparison table
- A sidebar lets you switch between the three trained models; Random Forest is selected by default since it's the strongest performer

## Project structure

```
├── app.py                          # Streamlit app
├── requirements.txt
├── .streamlit/config.toml
├── notebooks/
│   ├── twitter sentiment analysis.ipynb          # exploratory notebook
│   └── twitter_sentiment_analysis_production.ipynb
├── src/
│   ├── preprocessing.py            # text cleaning (shared by notebook, app, tests)
│   ├── inference.py                # model loading & prediction
│   └── utils.py
├── artifacts/
│   ├── logistic_regression_pipeline.joblib
│   ├── svm_pipeline.joblib
│   ├── random_forest_pipeline.joblib
│   ├── metadata.json                # model metrics + comparison table
│   ├── charts/                      # exported EDA/model charts
│   └── eda/eda_summary.json         # POS/NER/topic modelling results for the app
├── data/README.md                  # dataset download instructions
└── tests/
    ├── test_preprocessing.py
    └── test_inference.py
```

## Running it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Get the data (see data/README.md), then run the notebook to train the models
# and generate everything the app needs:
jupyter nbconvert --to notebook --execute --inplace \
    notebooks/twitter_sentiment_analysis_production.ipynb

pytest
streamlit run app.py
```

## Limitations

None of these methods handle sarcasm or irony well. `Irrelevant` tweets are excluded by design, so the app will still assign a polarity label to off-topic text. BERTweet is evaluated zero-shot here - it was never fine-tuned on this dataset. POS tagging, NER, and topic modelling run on a 3,000-tweet sample rather than the full dataset, since parsing everything wouldn't have changed the conclusions but would have slowed the notebook down a lot.

## Tech stack

Python, pandas, NumPy, scikit-learn, NLTK, spaCy, TextBlob, vaderSentiment, Hugging Face Transformers, PyTorch, Matplotlib/Seaborn, Streamlit, joblib, pytest.
