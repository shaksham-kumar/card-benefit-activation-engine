# Card Benefit Activation Engine

A machine learning-powered system that detects credit card benefits card members
may have forgotten to claim - such as purchase protection, travel delay
coverage, return protection, and extended warranties - based on their
transaction history.

Built as a scoped-down prototype for a hackathon challenge focused on
improving card benefit awareness and engagement.

## How it works

1. **Data**: A labeled dataset of sample transactions, each tagged with the
   correct benefit category (`data/sample_transactions.csv`).
2. **Machine Learning**: A text classification model (`model/benefit_classifier.py`)
   converts transaction descriptions into numeric vectors using **TF-IDF**,
   then uses a **Multinomial Naive Bayes** classifier to predict which
   benefit category a transaction likely qualifies for.
3. **Engine**: An object-oriented engine (`engine/benefit_engine.py`) wraps the
   model in `Transaction` and `Claim` classes, applies a confidence threshold,
   and produces a list of detected claims.
4. **Interface**: A Streamlit web app (`app.py`) lets you test individual
   transactions or run a batch analysis over the sample dataset.

## Project structure

```
benefit_activation_engine/
├── data/
│   └── sample_transactions.csv
├── model/
│   └── benefit_classifier.py
├── engine/
│   └── benefit_engine.py
├── app.py
├── requirements.txt
└── README.md
```

## How to run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Launch the app:
   ```
   streamlit run app.py
   ```
3. Your browser will open automatically to the app. Try entering your own
   transaction description, or click "Run batch analysis on sample data" to
   see the model process the full sample dataset at once.

The first time you run it, the model trains automatically on the sample data
and saves itself (`model/vectorizer.pkl`, `model/classifier.pkl`) so future
runs load instantly instead of retraining.

## Tech stack

- **Python 3**
- **scikit-learn** - TF-IDF vectorization and Naive Bayes classification
- **pandas** - data handling
- **Streamlit** - web interface
- **joblib** - saving/loading the trained model

## Current scope vs. full vision

This is a simplified prototype built to demonstrate the core concept. A
production version would additionally need:
- Real-time transaction monitoring instead of static/uploaded data
- Integration with actual bank transaction feeds and card benefit databases
- A much larger, real-world labeled dataset for training
- Automated claim submission to insurance/benefit providers
- User authentication and per-customer transaction history

## What I learned building this

This project was my introduction to practical machine learning concepts:
text vectorization (TF-IDF), supervised classification (Naive Bayes),
train/test splitting, and model evaluation - combined with object-oriented
Python design (classes, encapsulation) and building a simple web interface
with Streamlit.
