"""
benefit_engine.py

This module contains the Object-Oriented "business logic" of the project.

WHY OOP HERE:
Instead of writing standalone functions that pass data around, we model the
real-world entities as CLASSES:
- Transaction: represents a single purchase a card member made
- Claim: represents a benefit claim generated for a transaction
- BenefitEngine: the main system that ties everything together - it takes
  transactions, runs them through the ML model, and produces claims

This mirrors how real production systems are structured, and it's a good
example of "advanced Python" concepts: classes, encapsulation (bundling data
+ behavior together), and composition (BenefitEngine "has" a classifier and
produces Claim objects).
"""

import os
from datetime import datetime

from model.benefit_classifier import BenefitClassifier


class Transaction:
    """Represents a single card transaction."""

    def __init__(self, description, amount, merchant_category):
        self.description = description
        self.amount = amount
        self.merchant_category = merchant_category
        self.timestamp = datetime.now()

    def __repr__(self):
        return f"Transaction('{self.description}', ${self.amount}, {self.merchant_category})"


class Claim:
    """Represents a detected benefit claim for a transaction."""

    def __init__(self, transaction: Transaction, benefit_category: str, confidence: float):
        self.transaction = transaction
        self.benefit_category = benefit_category
        self.confidence = confidence
        self.status = "Pending Review"

    def summary(self):
        return (
            f"Transaction: {self.transaction.description}\n"
            f"Amount: ${self.transaction.amount}\n"
            f"Detected Benefit: {self.benefit_category}\n"
            f"Confidence: {self.confidence}%\n"
            f"Status: {self.status}"
        )

    def __repr__(self):
        return f"Claim({self.benefit_category}, {self.confidence}%)"


class BenefitEngine:
    """
    The main engine. It loads (or trains) the ML classifier and processes
    transactions into potential benefit claims.
    """

    # Minimum confidence required before we surface a claim to the user.
    # Below this threshold, we assume the model isn't confident enough.
    CONFIDENCE_THRESHOLD = 30.0

    def __init__(self, model_dir=None):
        self.classifier = BenefitClassifier()
        self.claims = []

        model_dir = model_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "model"
        )
        vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
        classifier_path = os.path.join(model_dir, "classifier.pkl")

        if os.path.exists(vectorizer_path) and os.path.exists(classifier_path):
            self.classifier.load()
        else:
            # If no saved model exists yet, train one on the sample data
            data_path = os.path.join(model_dir, "..", "data", "sample_transactions.csv")
            self.classifier.train(data_path)
            self.classifier.save()

    def process_transaction(self, transaction: Transaction):
        """Run a single transaction through the ML model and generate a Claim."""
        predicted_category, confidence = self.classifier.predict(transaction.description)

        if confidence < self.CONFIDENCE_THRESHOLD:
            return None  # Not confident enough to surface a benefit

        claim = Claim(transaction, predicted_category, confidence)
        self.claims.append(claim)
        return claim

    def process_batch(self, transactions):
        """Process a list of Transaction objects and return all detected claims."""
        results = []
        for transaction in transactions:
            claim = self.process_transaction(transaction)
            if claim:
                results.append(claim)
        return results

    def total_potential_value(self):
        """Estimate the total dollar value of transactions with detected benefits."""
        return sum(claim.transaction.amount for claim in self.claims)
