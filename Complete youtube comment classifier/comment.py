# ============================================================
# YOUTUBE COMMENT CLASSIFIER (STREAMLIT APP)
# Model: TF-IDF + LOGISTIC REGRESSION (PIPELINE)
# ============================================================

# ------------------------------------------------------------
# 1) IMPORTS (KYA KYU USE HUA)
# ------------------------------------------------------------
import pandas as pd
import streamlit as st

# Data split ke liye
from sklearn.model_selection import train_test_split

# Pipeline = vectorizer + model ek saath
from sklearn.pipeline import Pipeline

# Text → numbers (importance based)
from sklearn.feature_extraction.text import TfidfVectorizer

# Classification algorithm
from sklearn.linear_model import LogisticRegression


# ------------------------------------------------------------
# 2) LOAD & TRAIN MODEL (FUNCTION)
# ------------------------------------------------------------
# Function use karne ka fayda:
# - Streamlit app reload hone par clean structure
# - Future me caching / optimization easy

def load_model():
    # Dataset load
    # CSV columns:
    # - comment → text
    # - label   → toxic / support
    df = pd.read_csv("youtube_comments.csv")

    X = df["comment"]
    y = df["label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --------------------------------------------------------
    # PIPELINE (MOST IMPORTANT PART)
    # --------------------------------------------------------
    # Step 1: TF-IDF Vectorizer
    # Step 2: Logistic Regression Classifier
    #
    # Fayda:
    # - Manual vectorization ki zarurat nahi
    # - model.predict(text) directly kaam karta hai
    # - Streamlit hosting ke liye best practice

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    # Model training
    model.fit(X_train, y_train)

    return model


# ------------------------------------------------------------
# 3) STREAMLIT APP UI
# ------------------------------------------------------------
st.set_page_config(page_title="YouTube Comment Classifier")

st.title("🎥 YouTube Comment Classifier")
st.write("Classify comments as **Toxic** or **Supportive** using ML")

# Model load (train once)
model = load_model()

# ------------------------------------------------------------
# 4) USER INPUT
# ------------------------------------------------------------
comment = st.text_area(
    "Enter a YouTube comment:",
    placeholder="Type a comment here..."
)

# ------------------------------------------------------------
# 5) PREDICTION
# ------------------------------------------------------------
if st.button("Predict"):
    if comment.strip() == "":
        st.warning("Please enter a comment first.")
    else:
        # Pipeline automatically:
        # text → TF-IDF → Logistic Regression → prediction
        prediction = model.predict([comment])[0]

        # Result display
        if prediction == "toxic":
            st.error("❌ Toxic Comment")
        else:
            st.success("✅ Supportive Comment")

# ------------------------------------------------------------
# END OF APP
# ============================================================

