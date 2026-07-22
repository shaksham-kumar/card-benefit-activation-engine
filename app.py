"""
app.py

This is the Streamlit web interface for the Card Benefit Activation Engine.
"""

import os
import streamlit as st
import pandas as pd

from engine.benefit_engine import BenefitEngine, Transaction

st.set_page_config(
    page_title="Card Benefit Activation Engine",
    page_icon="💳",
    layout="centered",
)

st.title("💳 Card Benefit Activation Engine")

st.write(
    "This tool scans your transactions and detects card benefits you may have "
    "forgotten to claim - like purchase protection, travel delay coverage, or "
    "extended warranties - using a trained machine learning model."
)

# Load engine once
if "engine" not in st.session_state:
    with st.spinner("Loading benefit detection model..."):
        st.session_state.engine = BenefitEngine()

engine = st.session_state.engine

st.divider()
st.subheader("Try it yourself")

with st.form("transaction_form"):

    description = st.text_input(
        "Transaction description",
        placeholder="e.g. Hotel booking cancelled due to storm warning",
    )

    amount = st.number_input(
        "Amount ($)",
        min_value=0.0,
        value=100.0,
        step=10.0,
    )

    category = st.selectbox(
        "Merchant category",
        ["Travel", "Electronics", "Retail", "Other"],
    )

    submitted = st.form_submit_button("Check for benefits")

if submitted and description.strip():

    transaction = Transaction(
        description,
        amount,
        category,
    )

    claim = engine.process_transaction(transaction)

    if claim:
        st.success("Potential benefit detected!")
        st.write(f"**Detected Benefit:** {claim.benefit_category}")
        st.write(f"**Confidence:** {claim.confidence}%")
        st.write(f"**Transaction Amount:** ${transaction.amount}")
    else:
        st.info("No confident benefit match found for this transaction.")

st.divider()
st.subheader("Batch check: upload sample transactions")

st.caption("Uses the sample dataset included in this project by default.")

data_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "sample_transactions.csv",
)

if st.button("Run batch analysis on sample data"):

    df = pd.read_csv(data_path)

    transactions = [
        Transaction(
            row["description"],
            row["amount"],
            row["merchant_category"],
        )
        for _, row in df.iterrows()
    ]

    claims = engine.process_batch(transactions)

    st.write(
        f"Found **{len(claims)}** potential benefit claims out of **{len(transactions)}** transactions."
    )

    results_df = pd.DataFrame(
        [
            {
                "Description": c.transaction.description,
                "Amount": c.transaction.amount,
                "Detected Benefit": c.benefit_category,
                "Confidence (%)": c.confidence,
            }
            for c in claims
        ]
    )

    st.dataframe(results_df, use_container_width=True)

    total_value = sum(c.transaction.amount for c in claims)

    st.metric(
        "Total value of transactions with detected benefits",
        f"${total_value:,.2f}",
    )