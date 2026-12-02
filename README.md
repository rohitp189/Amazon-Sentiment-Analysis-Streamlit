# 🛒 Amazon Review Sentiment Analysis

Predict whether an Amazon review is **positive, neutral or negative**, find out **what customers praise and complain about**, and **flag reviews that look untrustworthy**, all in an interactive Streamlit dashboard backed by a reproducible analysis notebook.

![Dashboard overview](docs/images/app_overview.png)

## Highlights

| | |
|---|---|
| **Data** | 997 Amazon reviews with 1-5 star ratings across 79 product names |
| **Model** | TF-IDF + class-balanced logistic regression, chosen from 4 models with 5-fold cross-validation |
| **Result** | **0.53 macro F1** and **79% accuracy**, against 0.29 / 77% for "always predict Positive" |
| **Insights** | Customers love value and ease of use; complaints cluster around customer service, durability and battery |
| **Authenticity** | Transparent 0-100 risk score per review (unverified, rating/text mismatch, duplicates, short, shouting) |
| **Quality** | Modular package, 49 unit tests, linted with ruff |

## Key findings

### 1. The data is heavily skewed to 5-star reviews

![EDA](reports/figures/eda_overview.png)

77% of reviews are positive and only 9% are 3-star. A model that always answers "Positive" is already 77% accurate, so **macro F1** (the average F1 across the three classes) is the main metric. Negative reviews are also longer: unhappy customers explain themselves.

### 2. Model comparison

![Model comparison](reports/figures/model_comparison.png)

| Model | Accuracy | Balanced accuracy | Macro F1 | Negative recall |
|---|---|---|---|---|
| **TF-IDF + Logistic Regression** (chosen) | 0.785 | **0.521** | **0.529** | **0.511** |
| TF-IDF + Linear SVM | 0.811 | 0.481 | 0.502 | 0.415 |
| TF-IDF + Naive Bayes | 0.771 | 0.344 | 0.313 | 0.037 |
| Majority class (always Positive) | 0.770 | 0.333 | 0.290 | 0.000 |

All scores are out-of-fold: every review is predicted by a model that never saw it in training.

### 3. Where the model is right and wrong

![Model evaluation](reports/figures/model_evaluation.png)

Positive reviews are recognised 91% of the time and negative ones about half the time. **Neutral is the hard class**: 3-star reviews mix praise and complaints and there are only 94 of them.

![Top terms](reports/figures/top_terms.png)

### 4. What customers talk about

![Aspects](reports/figures/aspects.png)

**Price & value** and **ease of use** are discussed most and are overwhelmingly positive. **Customer service**, **durability** and **battery** are where complaints concentrate.

## The dashboard

| Tab | What it shows |
|---|---|
| 📊 Overview | KPIs, sentiment mix, star rating vs. text sentiment, aspects, product map and leaderboard |
| 🔎 Product explorer | Verdict, satisfaction and trust scores, aspects and a filterable review table for one product |
| 🕵️ Review authenticity | Warning-sign counts, how the risk score is built, flagged reviews (downloadable) |
| 🎯 Model performance | Accuracy, macro F1, confusion matrix, model comparison and the words the model relies on |
| ℹ️ About | Method and limitations |

You can analyse the bundled dataset or **upload your own CSV**. Only a `Review` column is required; `Product_Name` and `Star_Rating` (1-5) are optional.

![Product explorer](docs/images/app_product.png)

## How to run it on Windows

You need **Python 3.10 or newer** ([download](https://www.python.org/downloads/windows/), tick *"Add python.exe to PATH"* during install). The steps below use **Command Prompt** (`cmd`). PowerShell differences are noted.

**1. Open a terminal in the project folder**

```bat
cd C:\path\to\Amazon-Sentiment-Analysis
```

Check Python works:

```bat
python --version
```

**2. Create a virtual environment**

```bat
python -m venv .venv
```

**3. Activate it**

```bat
.venv\Scripts\activate
```

In **PowerShell** use `.venv\Scripts\Activate.ps1` instead. If PowerShell says running scripts is disabled, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Your prompt now starts with `(.venv)`.

**4. Install the packages**

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**5. Start the dashboard**

```bat
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. The sentiment model trains automatically on first start (a few seconds). Press `Ctrl+C` in the terminal to stop it.

The dataset is already included at `data\amazon_reviews.csv`, so there is nothing to download.

### Optional extras

**Re-run the evaluation and regenerate the report figures**

```bat
python -m amazon_sentiment.train
```

This prints the model comparison, saves the model to `models\`, writes `reports\metrics.json` and refreshes the charts in `reports\figures\`.

**Open the analysis notebook**

```bat
pip install -r requirements-dev.txt
jupyter lab notebooks\analysis.ipynb
```

**Run the tests**

```bat
pip install -r requirements-dev.txt
pytest
```

**Use the pretrained BERT model** (about 2 GB of downloads including PyTorch)

```bat
pip install -r requirements-transformer.txt
```

Then pick *BERT transformer* in the app's sidebar. The model (`nlptown/bert-base-multilingual-uncased-sentiment`) is downloaded on first use.

**Next time**, you only need steps 1, 3 and 5.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
├── app.py                         Streamlit dashboard
├── amazon_sentiment/              Reusable analysis package
│   ├── config.py                  Paths, column names, labels, colours
│   ├── preprocessing.py           Load, validate and clean reviews
│   ├── model.py                   TF-IDF baseline and optional BERT engine
│   ├── evaluation.py              Cross-validation, model comparison, metrics
│   ├── authenticity.py            Review risk signals and score
│   ├── aspects.py                 Aspect lexicon and aspect sentiment
│   ├── insights.py                Product scores and verdicts
│   ├── pipeline.py                End-to-end analysis
│   ├── charts.py                  Interactive Plotly charts (app)
│   ├── plots.py                   Static Matplotlib charts (notebook, README)
│   └── train.py                   python -m amazon_sentiment.train
├── data/amazon_reviews.csv        Dataset
├── notebooks/analysis.ipynb       Full analysis with outputs
├── reports/                       metrics.json and figures
├── tests/                         pytest suite
├── requirements.txt               Packages for the app
├── requirements-dev.txt           + pytest, ruff, JupyterLab
└── requirements-transformer.txt   + PyTorch and Transformers (optional)
```

## Method

1. **Cleaning**: decode HTML entities (`&#34;` → `"`), strip HTML tags and the *"Verified Purchase."* marker so the model cannot learn from it.
2. **Labels**: 1-2 ★ → Negative, 3 ★ → Neutral, 4-5 ★ → Positive.
3. **Model**: TF-IDF word features with sublinear term frequency, then logistic regression with `class_weight="balanced"` so the minority classes are not ignored.
4. **Evaluation**: stratified 5-fold cross-validation; macro F1 as the main metric.
5. **Authenticity score**: unverified (25 points), star rating contradicts the text (30), duplicate text (25), under 8 words (15), shouting (10). Low < 30 ≤ Medium < 60 ≤ High.
6. **Product scores**: *satisfaction* (Positive = 100, Neutral = 50, Negative = 0, averaged) and *review trust* (100 − average risk) are kept separate, so "is it good?" and "can I trust the reviews?" do not blur into one number.

## Limitations

- **Product names in this dataset appear to be randomly assigned**: reviews filed under "Apple MacBook Pro" talk about e-readers and HDMI cables. Per-product results demonstrate the method rather than describe real products.
- There is no ground-truth "fake review" label, so the risk score is a set of transparent heuristics, not a fake-review detector.
- 997 reviews is small. The neutral class in particular would benefit from more data.

## Future work

- Fine-tune a small transformer (e.g. DistilBERT) and compare it with the same cross-validation.
- Extract aspects from noun phrases instead of a fixed keyword list.
- Collect more 2-3 star reviews to improve neutral detection.

## License

[MIT](LICENSE)
