"""
benefit_classifier.py

This module handles the machine learning part of the project.

WHAT IT DOES:
1. Loads labeled transaction data (description + the correct benefit category)
2. Converts text descriptions into numbers using TF-IDF (Term Frequency-Inverse
   Document Frequency) - a way of representing how important each word is
3. Trains a Naive Bayes classifier on this numeric representation
4. Uses the trained model to predict benefit categories for NEW, unseen transactions

WHY THESE CHOICES (for when you study ML properly later):
- TF-IDF is used instead of just counting words because it down-weights common
  words (like "the", "a") and up-weights distinctive words (like "cancelled",
  "stolen", "rental") that actually help distinguish categories.
- Naive Bayes is a classic, fast, beginner-friendly algorithm for text
  classification - it's what many real spam filters historically used.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "classifier.pkl")


class BenefitClassifier:
    def __init__(self):
        # TfidfVectorizer turns raw text into a matrix of numbers.
        # Each unique word becomes a "feature" (a column of numbers).
        self.vectorizer = TfidfVectorizer(stop_words="english")

        # MultinomialNB is the actual ML model that learns patterns
        # from those numbers to predict a category.
        self.classifier = MultinomialNB()

        self.is_trained = False

    def train(self, csv_path):
        """Train the model using labeled data from a CSV file."""
        df = pd.read_csv(csv_path)

        X = df["description"]           # the input text
        y = df["benefit_category"]      # the correct label we want to predict

        # Split into training data (used to learn) and testing data
        # (used to check how well it learned) - a standard ML practice.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Convert text into TF-IDF numeric vectors
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        # Train the classifier on the numeric vectors
        self.classifier.fit(X_train_vec, y_train)

        # Check accuracy on the unseen test data
        predictions = self.classifier.predict(X_test_vec)
        accuracy = accuracy_score(y_test, predictions)

        self.is_trained = True
        print(f"Model trained. Test accuracy: {accuracy:.2f}")

        return accuracy

    def predict(self, description):
        """Predict the benefit category for a single new transaction description."""
        if not self.is_trained:
            raise ValueError("Model is not trained yet. Call train() first.")

        vec = self.vectorizer.transform([description])
        prediction = self.classifier.predict(vec)[0]

        # Also get confidence scores for each possible category
        probabilities = self.classifier.predict_proba(vec)[0]
        confidence = max(probabilities)

        return prediction, round(confidence * 100, 1)

    def save(self):
        """Save the trained model to disk so we don't have to retrain every time."""
        joblib.dump(self.vectorizer, VECTORIZER_PATH)
        joblib.dump(self.classifier, CLASSIFIER_PATH)

    def load(self):
        """Load a previously trained model from disk."""
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.classifier = joblib.load(CLASSIFIER_PATH)
        self.is_trained = True


if __name__ == "__main__":
    # Quick manual test when running this file directly
    csv_path = os.path.join(MODEL_DIR, "..", "data", "sample_transactions.csv")
    model = BenefitClassifier()
    model.train(csv_path)
    model.save()

    test_description = "Suitcase stolen shortly after buying it"
    category, confidence = model.predict(test_description)
    print(f"Prediction: {category} ({confidence}% confidence)")
