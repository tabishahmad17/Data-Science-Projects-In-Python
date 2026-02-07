import numpy as np
import pandas as pd

np.random.seed(42)

years = np.random.uniform(0.5, 10, 100).round(2)

salaries = (30000 + years * 6000 + np.random.normal(0, 4000, size=100) ).round(2)

df = pd.DataFrame({
    "YearsExperience": years,
    "Salary": salaries
})
df.to_csv("experience_salary.csv", index=False)
print("Data saved in file ✅")


# =========================================================
# 🧠 DATA SCIENCE REVISION NOTES — SYNTHETIC DATASET
# =========================================================
#
# ❓ DATASET KAHAN SE AAYA?
# ---------------------------------------------------------
# - Yeh dataset kahin se download nahi hua
# - Internet / Kaggle se nahi aaya
# - Python code ne khud generate kiya
#
# Isko kehte hain → SYNTHETIC DATA
#
# ---------------------------------------------------------
# 📦 LIBRARIES KA KAAM
# ---------------------------------------------------------
# numpy  → numbers & random data banana
# pandas → table (DataFrame) & CSV file banana
#
# ---------------------------------------------------------
# 🎲 RANDOM DATA KA CONCEPT
# ---------------------------------------------------------
# Random = har run me alag numbers
#
# np.random.seed(42)
# → Random ko SAME pattern deta hai
# → Har baar same dataset generate hota hai
# → Testing & learning ke liye important
#
# Seed random ko band nahi karta,
# seed random ko REPEATABLE banata hai
#
# ---------------------------------------------------------
# 📊 YEARS EXPERIENCE (X VALUE)
# ---------------------------------------------------------
# np.random.uniform(0.5, 10, 100)
#
# Matlab:
# - 0.5 se 10 years ke beech
# - 100 fake log
# - Real employees nahi hain
#
# ---------------------------------------------------------
# 💰 SALARY (Y VALUE)
# ---------------------------------------------------------
# Salary formula:
# Salary = Base + (Experience × Increment) + Noise
#
# Base salary      = 30000
# Increment/year   = 6000
# Noise (luck)     = normal(0, 4000)
#
# Experience ↑  → Salary ↑
# (Perfect line nahi, thoda upar-neeche)
#
# ---------------------------------------------------------
# 📈 NOISE KYUN ADD KIYA?
# ---------------------------------------------------------
# Real life me:
# - Same experience walon ki salary alag hoti hai
# - Skills, company, luck ka effect hota hai
#
# Noise data ko REALISTIC banata hai
#
# ---------------------------------------------------------
# 🧾 DATAFRAME KYA HAI?
# ---------------------------------------------------------
# DataFrame = Excel jaisa table
#
# Columns:
# - YearsExperience (input / feature / X)
# - Salary (output / target / Y)
#
# ---------------------------------------------------------
# 💾 CSV FILE SAVE
# ---------------------------------------------------------
# df.to_csv("experience_salary.csv", index=False)
#
# index=False ka matlab:
# - Extra 0,1,2 wali column mat likho
# - Clean dataset mile
#
# ---------------------------------------------------------
# 🧠 DATA SCIENCE THINKING
# ---------------------------------------------------------
# YearsExperience → Independent variable (X)
# Salary          → Dependent variable (Y)
#
# Use:
# - Linear Regression
# - Graph plotting
# - ML practice
#
# ---------------------------------------------------------
# 🔥 IMPORTANT KEYWORDS (YAAD RAKHO)
# ---------------------------------------------------------
# Synthetic Data
# Random Seed
# Feature (X)
# Target (Y)
# Noise
# DataFrame
#
# ---------------------------------------------------------
# ONE-LINE SUMMARY
# ---------------------------------------------------------
# Python ne khud fake experience–salary data banaya
# jo ML practice ke liye use hota hai
#
# LEVEL: BEGINNER FRIENDLY DATA SCIENCE
# =========================================================
