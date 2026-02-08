# ============================================================
# DATASET GENERATION FOR RECOMMENDATION ENGINE
# ============================================================
import pandas as pd
import random
import time

# -------------------------------
# BASIC PARAMETERS
# -------------------------------
NUM_USERS = 40
BOOKS = [
    "Atomic Habits", "Rich Dad Poor Dad", "The Alchemist", "Think and Grow Rich",
    "Deep Work", "Ikigai", "The Psychology of Money", "Zero to One",
    "Harry Potter", "The Hobbit", "1984", "To Kill a Mockingbird"
]

INTERACTIONS = 200

users = [f"user_{i}" for i in range(1, NUM_USERS + 1)]

data = []

for _ in range(INTERACTIONS):
    data.append({
        "user_id": random.choice(users),
        "book_title": random.choice(BOOKS),
        "rating": random.randint(1, 5),
        "timestamp": int(time.time()) - random.randint(0, 200000)
    })

df = pd.DataFrame(data)
df.to_csv("book_recommendation_dataset.csv", index=False)

print("✅ Book dataset created")
print(df.head())

# ============================================================
# RECOMMENDATION ENGINE – DATASET GENERATION (REVISION NOTES)
# ============================================================

# ------------------------------------------------------------
# 1) PROJECT PURPOSE
# ------------------------------------------------------------
# Goal:
# - Recommendation System ke liye dataset banana
# - User aur Item ke beech interactions record karna
#
# Ye dataset use hota hai:
# - Netflix / Amazon type recommendations
# - Collaborative Filtering
# - Matrix Factorization
#
# Core idea:
# User × Item → Interaction (rating / time)

# ------------------------------------------------------------
# 2) DATASET TYPE
# ------------------------------------------------------------
# Ye USER–ITEM INTERACTION DATASET hai
#
# Har row batati hai:
# - kaunsa user
# - kis item ke saath
# - kis level tak interact hua (rating)
# - kab interact hua (timestamp)

# ------------------------------------------------------------
# 3) LIBRARIES USED
# ------------------------------------------------------------
# pandas  → DataFrame banana aur CSV save karna
# random  → Random user, item aur rating generate karna
# time    → Interaction ka timestamp generate karna

# ------------------------------------------------------------
# 4) BASIC PARAMETERS
# ------------------------------------------------------------
# NUM_USERS       → total users ki count
# NUM_ITEMS       → total items (movies/products)
# INTERACTIONS    → total user-item interactions
#
# In values ko change karke dataset ka size control hota hai

# ------------------------------------------------------------
# 5) USER & ITEM CREATION
# ------------------------------------------------------------
# Users aur items ko unique IDs diye gaye hain
#
# Example:
# user_1, user_2, ..., user_50
# item_1, item_2, ..., item_30
#
# Real systems me bhi IDs isi tarah use hoti hain

# ------------------------------------------------------------
# 6) DATA STORAGE STRUCTURE
# ------------------------------------------------------------
# Pehle empty list banayi jaati hai:
# data = []
#
# Har interaction ek dictionary hota hai:
# {
#   "user_id": "user_5",
#   "item_id": "item_12",
#   "rating": 4,
#   "timestamp": 1712345678
# }
#
# Ye dictionaries list me add hoti jaati hain

# ------------------------------------------------------------
# 7) INTERACTION GENERATION (CORE LOGIC)
# ------------------------------------------------------------
# Loop INTERACTIONS times chalta hai
#
# Har loop me:
# - ek random user choose hota hai
# - ek random item choose hota hai
# - 1–5 ke beech random rating di jaati hai
# - random past timestamp generate hota hai
#
# Isse dataset realistic lagta hai

# ------------------------------------------------------------
# 8) TIMESTAMP KA ROLE
# ------------------------------------------------------------
# Timestamp batata hai interaction kab hua
#
# Recommendation systems me timestamp use hota hai:
# - recent items ko zyada priority dene me
# - user behavior ko time ke saath samajhne me

# ------------------------------------------------------------
# 9) LIST → DATAFRAME
# ------------------------------------------------------------
# data list ko pandas DataFrame me convert kiya jaata hai
#
# Result:
# | user_id | item_id | rating | timestamp |
#
# DataFrame ML models ke liye standard format hota hai

# ------------------------------------------------------------
# 10) CSV FILE SAVE KARNA
# ------------------------------------------------------------
# DataFrame ko CSV me save kiya jaata hai
#
# File:
# recommendation_dataset.csv
#
# index=False ka matlab:
# - extra numbering column nahi aayega

# ------------------------------------------------------------
# 11) MACHINE LEARNING POINT OF VIEW
# ------------------------------------------------------------
# Model is data se seekhta hai:
# - kaunse users ka taste similar hai
# - kaunse items same users ko pasand aaye
# - next kya recommend karna chahiye
#
# Ye Collaborative Filtering ka base hai

# ------------------------------------------------------------
# 12) REAL-WORLD MAPPING
# ------------------------------------------------------------
# user_id  → customer / viewer
# item_id  → product / movie / video
# rating   → like / preference level
# timestamp→ interaction time

# ------------------------------------------------------------
# 13) GOLDEN CONCEPTS (EXAM + INTERVIEW)
# ------------------------------------------------------------
# 1) Recommendation systems user behavior pe kaam karte hain
# 2) User–Item interaction data most important hota hai
# 3) Ratings explicit feedback hote hain
# 4) Timestamp recency samajhne me help karta hai
# 5) Dataset quality recommendation quality decide karti hai

# ------------------------------------------------------------
# END OF REVISION NOTES
# ============================================================

