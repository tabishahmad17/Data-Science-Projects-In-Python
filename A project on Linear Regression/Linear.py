import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# load data set
data = pd.read_csv("experience_salaryy.csv")

X = data[["YearsExperience"]]
y = data[["Salary"]]

model = LinearRegression()
model.fit(X, y)

data["PredictedSalary"] = model.predict(X)

print("Model Coefficient (slope)", round(float(model.coef_[0]), 2))
print("Model IIntercept (base salary)", round(float(model.intercept_), 2))

plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, data["PredictedSalary"], color="red", label="Regression line")
plt.xlabel("Years of experience")
plt.ylabel("Salary")
plt.title("Salary vs Experience")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# =========================================================
# 📘 LINEAR REGRESSION — REVISION NOTES
# =========================================================
#
# 🔹 WHAT IS LINEAR REGRESSION?
# ---------------------------------------------------------
# Linear Regression is a Machine Learning algorithm
# that finds a STRAIGHT LINE relationship between:
#   - Input (X)  → Independent variable
#   - Output (Y) → Dependent variable
#
# It answers:
# "If X increases, how much does Y increase?"
#
# ---------------------------------------------------------
# 🔹 BASIC FORMULA
# ---------------------------------------------------------
# Y = mX + c
#
# Y → Output / Target (Salary)
# X → Input / Feature (Experience)
# m → Slope / Coefficient
# c → Intercept / Base value
#
# ---------------------------------------------------------
# 🔹 WHAT LINEAR REGRESSION TELLS US
# ---------------------------------------------------------
# 1. Relationship exists or not between X and Y
# 2. Rate of change (slope)
# 3. Base value when X = 0 (intercept)
# 4. Predict future values
#
# ---------------------------------------------------------
# 🔹 GRAPH INTERPRETATION
# ---------------------------------------------------------
# Blue dots  → Actual data points
# Red line   → Linear Regression (Best-fit line)
#
# The red line is the MAIN Linear Regression output
#
# ---------------------------------------------------------
# 🔹 SLOPE (COEFFICIENT)
# ---------------------------------------------------------
# Meaning:
# - For 1 unit increase in X,
#   Y increases by "m" units
#
# Example:
# slope = 6000
# → 1 year experience = +6000 salary
#
# ---------------------------------------------------------
# 🔹 INTERCEPT
# ---------------------------------------------------------
# Meaning:
# - Value of Y when X = 0
#
# Example:
# intercept = 30000
# → Salary at 0 experience
#
# ---------------------------------------------------------
# 🔹 PREDICTION
# ---------------------------------------------------------
# Linear Regression can predict unknown values
#
# Example:
# Experience = 7 years
# Salary ≈ (7 × slope) + intercept
#
# ---------------------------------------------------------
# 🔹 WHERE LINEAR REGRESSION IS USED
# ---------------------------------------------------------
# ✔ Salary prediction
# ✔ House price prediction
# ✔ Sales forecasting
# ✔ Business analysis
# ✔ Finance & economics
#
# ---------------------------------------------------------
# 🔹 WHEN NOT TO USE
# ---------------------------------------------------------
# ❌ When data is not linear
# ❌ When output is category (Yes/No)
# ❌ When relationship is curve-shaped
#
# ---------------------------------------------------------
# 🔹 KEY ML TERMS
# ---------------------------------------------------------
# Feature (X)
# Target (Y)
# Training (fit)
# Prediction (predict)
# Coefficient (slope)
# Intercept
#
# ---------------------------------------------------------
# 🔹 ONE-LINE SUMMARY (EXAM READY)
# ---------------------------------------------------------
# Linear Regression finds the best straight line
# that explains the relationship between X and Y
#
# LEVEL: BEGINNER DATA SCIENCE / MACHINE LEARNING
# =========================================================
