# ============================================================
# MOVIE RECOMMENDATION DATASET GENERATOR
# ============================================================

import pandas as pd
import random
import time

# -------------------------------
# PARAMETERS
# -------------------------------
NUM_USERS = 50
INTERACTIONS = 500

MOVIES = [
    "Inception", "Interstellar", "The Dark Knight", "Avengers",
    "Titanic", "Forrest Gump", "The Matrix", "Joker",
    "Parasite", "Gladiator", "Avatar", "Shawshank Redemption"
]

# -------------------------------
# CREATE USERS
# -------------------------------
users = [f"user_{i}" for i in range(1, NUM_USERS + 1)]

# -------------------------------
# GENERATE DATA
# -------------------------------
data = []

for _ in range(INTERACTIONS):
    data.append({
        "user_id": random.choice(users),
        "movie_title": random.choice(MOVIES),
        "rating": random.randint(1, 5),
        "timestamp": int(time.time()) - random.randint(0, 300000)
    })

# -------------------------------
# SAVE DATASET
# -------------------------------
df = pd.DataFrame(data)
df.to_csv("movie_recommendation_dataset.csv", index=False)

print("✅ movie_recommendation_dataset.csv CREATED SUCCESSFULLY")
print(df.head())
