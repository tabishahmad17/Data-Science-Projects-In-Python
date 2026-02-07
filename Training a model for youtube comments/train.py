# ============================================================
# TRAINING ML MODEL FOR YOUTUBE COMMENTS (TOXIC vs SUPPORT)
# ============================================================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ------------------------------------------------------------
# 1) LOAD DATASET
# ------------------------------------------------------------
df = pd.read_csv("youtube_comments.csv")

# Features (text) and Labels
X = df["comment"]
y = df["label"]

# ------------------------------------------------------------
# 2) SPLIT DATA (TRAIN / TEST)
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# 3) VECTORIZATION (TEXT → NUMBERS)
# ------------------------------------------------------------
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ------------------------------------------------------------
# 4) TRAIN MODEL
# ------------------------------------------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ------------------------------------------------------------
# 5) EVALUATION
# ------------------------------------------------------------
y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------
# 6) SAVE MODEL & VECTORIZER
# ------------------------------------------------------------
with open("toxic_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model and Vectorizer saved successfully")
# ============================================================
# YOUTUBE COMMENTS TOXICITY MODEL – REVISION NOTES
# ============================================================

# ------------------------------------------------------------
# 1) PROJECT PURPOSE
# ------------------------------------------------------------
# Goal:
# - YouTube comments ko classify karna:
#   → toxic
#   → supportive
#
# Ye ek NLP + Machine Learning project hai
# Type: Supervised Learning

# ------------------------------------------------------------
# 2) DATASET USED
# ------------------------------------------------------------
# File name: youtube_comments.csv
#
# Columns:
# - comment → text data (input / feature)
# - label   → toxic or support (output / target)
#
# IMPORTANT:
# - Labels manually diye gaye hain (human labeled data)
# - Machine khud se toxic/support nahi pehchanti

# ------------------------------------------------------------
# 3) SUPERVISED LEARNING CONCEPT
# ------------------------------------------------------------
# Input ke saath output pehle se diya hota hai
# Example:
# "This is trash"     → toxic
# "You're amazing!"   → support
#
# Model training ke time correct answer already known hota hai

# ------------------------------------------------------------
# 4) TRAIN–TEST SPLIT
# ------------------------------------------------------------
# Data ko do parts me todte hain:
# - Training data → model ko sikhane ke liye
# - Testing data  → model ko check karne ke liye
#
# test_size = 0.2 → 80% training, 20% testing
# random_state    → same result repeat ho sake

# ------------------------------------------------------------
# 5) PROBLEM WITH TEXT DATA
# ------------------------------------------------------------
# Machine Learning models text (words) directly nahi samajhte
# ML sirf numbers samajhta hai
#
# Isliye:
# TEXT → NUMBERS conversion zaroori hai

# ------------------------------------------------------------
# 6) VECTORIZATION (MOST IMPORTANT TOPIC)
# ------------------------------------------------------------
# Vectorization = Text ko numeric form me convert karna
#
# Humne use kiya:
# CountVectorizer (sklearn)
#
# CountVectorizer kya karta hai:
# - Vocabulary banata hai (unique words)
# - Har sentence ko numbers ke vector me convert karta hai
#
# Example:
# "this is trash"
# → [1, 1, 0, 0, ...]

# ------------------------------------------------------------
# 7) WHY COUNT VECTORIZER
# ------------------------------------------------------------
# - Simple and beginner friendly
# - Word frequency pe kaam karta hai
# - Text classification ke liye achha start

# ------------------------------------------------------------
# 8) MODEL USED
# ------------------------------------------------------------
# Multinomial Naive Bayes
#
# Reason:
# - Text data ke liye best suited
# - Fast
# - Probability based model
#
# Model ye seekhta hai:
# - Kaunsa word kis class me zyada aata hai

# ------------------------------------------------------------
# 9) TRAINING PROCESS
# ------------------------------------------------------------
# Steps:
# 1) Text vectorize hota hai
# 2) Model word patterns seekhta hai
# 3) Toxic/supportive word probability learn karta hai
#
# ML English nahi samajhta
# ML statistics aur patterns samajhta hai

# ------------------------------------------------------------
# 10) PREDICTION PROCESS
# ------------------------------------------------------------
# New comment aata hai (without label)
# → Vectorizer convert karta hai (text → numbers)
# → Model predict karta hai (toxic / support)

# ------------------------------------------------------------
# 11) MODEL EVALUATION
# ------------------------------------------------------------
# Accuracy:
# - Kitni predictions sahi hui
#
# Classification Report:
# - Precision
# - Recall
# - F1-score
#
# Ye model performance measure karne ke liye hota hai

# ------------------------------------------------------------
# 12) MODEL SAVING
# ------------------------------------------------------------
# pickle ka use karke:
# - trained model save kiya
# - vectorizer save kiya
#
# Reason:
# - Bar-bar training na karni pade
# - Direct prediction / deployment possible ho

# Files created:
# - toxic_model.pkl
# - vectorizer.pkl

# ------------------------------------------------------------
# 13) REAL-WORLD USAGE
# ------------------------------------------------------------
# - YouTube comment moderation
# - Social media toxicity detection
# - Hate speech filtering (basic level)
# - Portfolio ML project

# ------------------------------------------------------------
# 14) GOLDEN CONCEPTS (EXAM + INTERVIEW)
# ------------------------------------------------------------
# 1) Labels human dete hain, machine nahi
# 2) Vectorization bina ML possible nahi
# 3) Text → Numbers is mandatory
# 4) Naive Bayes text ke liye fast & effective
# 5) Training aur Prediction alag phases hote hain

# ------------------------------------------------------------
# END OF REVISION NOTES
# ============================================================
