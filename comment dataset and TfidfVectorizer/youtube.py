import pandas as pd
import numpy as np
import random

toxic_comments = [
    "You're so dumb", "This is trash", "Worst video ever", "Stop making content", "You sound horrible",
    "Clickbait title", "Can't believe people like this", "Waste of time", "Cringe content", "You're such a loser"
]

supportive_comments = [
    "This helped me a lot!", "You're amazing!", "Best tutorial I've seen", "Thanks for the content!",
    "Keep up the great work", "So clear and helpful", "Awesome explanation", "I learned a lot!", "Much appreciated!", "Legend!"
]

data = []

for i in range(50):
    data.append({"comment": random.choice(toxic_comments), "label": "toxic"})
    data.append({"comment": random.choice(supportive_comments), "label": "support"})

df = pd.DataFrame(data)
df.to_csv("youtube_comments.csv", index=False)
print("✅ Data saved successfully")

# ============================================================
# NLP / ML PROJECT REVISION NOTES (TOXIC vs SUPPORT COMMENTS)
# ============================================================

# ------------------------------------------------------------
# 1) PROJECT IDEA
# ------------------------------------------------------------
# Goal:
# - User comments ko classify karna:
#   → toxic
#   → supportive
# - Ye project NLP + Machine Learning pe based hai

# ------------------------------------------------------------
# 2) DATASET GENERATION (LABELING)
# ------------------------------------------------------------
# Dataset manually banaya gaya hai using two lists:
# - toxic_comments       → negative comments
# - supportive_comments  → positive comments

# IMPORTANT:
# - Machine khud se nahi jaanti kaunsa toxic/supportive hai
# - Hum har comment ke saath uska label dete hain
# - Is process ko LABELING kehte hain

# Example:
# "This is trash"     → toxic
# "You're amazing!"   → support

# Ye SUPERVISED LEARNING hai
# (kyunki input ke saath output pehle se diya hota hai)

# ------------------------------------------------------------
# 3) DATA STRUCTURE
# ------------------------------------------------------------
# Data ko dictionary ke form me banaya gaya:
# {
#   "comment": "text data",
#   "label": "toxic / support"
# }
#
# Multiple records ko list me store karke
# pandas DataFrame banaya gaya
#
# Final CSV:
# youtube_comments.csv

# ------------------------------------------------------------
# 4) PROBLEM WITH TEXT DATA
# ------------------------------------------------------------
# Machine Learning models text (words) ko directly
# samajh nahi sakte
#
# ML sirf NUMBERS samajhta hai
#
# Isliye:
# TEXT → NUMBERS conversion zaroori hai

# ------------------------------------------------------------
# 5) VECTORIZATION (MOST IMPORTANT CONCEPT)
# ------------------------------------------------------------
# Vectorization = Text ko numbers me convert karna
#
# Steps:
# 1) Tokenization  → sentence ko words me todna
# 2) Vocabulary    → har unique word ko index milta hai
# 3) Vector        → har sentence ka numeric representation

# Example:
# "this is trash"
# Vocabulary:
# this → 0, trash → 1, amazing → 2
#
# Vector:
# [1, 1, 0]

# ------------------------------------------------------------
# 6) COUNT VECTORIZER
# ------------------------------------------------------------
# sklearn ka CountVectorizer use hota hai
# Ye count karta hai:
# - kaunsa word hai
# - kitni baar aaya

# Code:
# from sklearn.feature_extraction.text import CountVectorizer
# vectorizer = CountVectorizer()
# X = vectorizer.fit_transform(df["comment"])
# y = df["label"]

# X → numeric feature matrix
# y → labels (toxic / support)

# ------------------------------------------------------------
# 7) MACHINE LEARNING MODEL (LOGIC PART)
# ------------------------------------------------------------
# ML model vectorized data se patterns seekhta hai
#
# Model ye seekhta hai:
# - "trash", "worst", "dumb" → mostly toxic
# - "amazing", "best", "thanks" → mostly support

# ML English nahi samajhta
# ML statistics aur numbers samajhta hai

# ------------------------------------------------------------
# 8) TRAINING vs PREDICTION
# ------------------------------------------------------------
# TRAINING:
# - Model ko labeled data diya jaata hai
# - Model relation seekhta hai (patterns)

# PREDICTION:
# - New comment aata hai (without label)
# - Comment vectorize hota hai
# - Model guess karta hai → toxic / support

# ------------------------------------------------------------
# 9) STREAMLIT (DISPLAY PART)
# ------------------------------------------------------------
# Streamlit ka kaam:
# - User se input lena
# - ML model ka result dikhana
# - Graph / message show karna
#
# Streamlit ML logic nahi banata
# Sirf UI / presentation karta hai

# ------------------------------------------------------------
# 10) LOGIC vs DISPLAY (INTERVIEW IMPORTANT)
# ------------------------------------------------------------
# scikit-learn → ML logic (brain)
# Streamlit    → UI / display (face)

# ------------------------------------------------------------
# 11) GOLDEN RULES
# ------------------------------------------------------------
# 1) Machine words nahi, numbers samajhti hai
# 2) Labels hum dete hain, machine nahi
# 3) Vectorization bina ML possible nahi
# 4) Training ke baad hi model smart hota hai
# 5) Streamlit sirf dikhata hai, calculate nahi

# ------------------------------------------------------------
# END OF REVISION NOTES (Logistic Regression is a supervised machine learning algorithm used for binary classification problems, where it predicts the probability of a class using a sigmoid function.)
# ============================================================