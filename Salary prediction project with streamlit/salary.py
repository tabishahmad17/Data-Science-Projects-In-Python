import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import streamlit as st

data = pd.read_csv("experience_salaryy.csv")

X = data[["YearsExperience"]]
y = data[["Salary"]]

model = LinearRegression()
model.fit(X, y)

st.title("Salary Predictor based on experience")
st.write("Enter your years of experience to predict your salary:")

years_input = st.number_input("Years of experience", min_value=0.0, max_value=50.0, step=0.1)

if years_input:
    print(years_input)

    predicted_salary = model.predict([[years_input]])[0]
    st.success(f"Estimated Salary: {predicted_salary}")

st.subheader("Regression Line")

fig, ax = plt.subplots()
ax.scatter(X, y, color="blue", label="Actual Data")
ax.plot(X, model.predict(X), color="red", label="Regression line")
ax.set_xlabel("Years of experience")
ax.set_ylabel("Salary")
ax.set_title("Salary vs Experience")
ax.legend()

st.pyplot(fig)

# ============================================================
# SALARY PREDICTOR USING LINEAR REGRESSION + STREAMLIT
# ============================================================

# This project predicts salary based on years of experience
# using a Linear Regression model (y = m*x + c)

# ------------------------------------------------------------
# LIBRARIES USED
# ------------------------------------------------------------
# pandas              -> read CSV file (dataset handling)
# matplotlib.pyplot   -> plot scatter + regression line
# LinearRegression    -> ML model to learn relation between X & y
# streamlit           -> convert Python script into web app

# ------------------------------------------------------------
# DATASET LOADING
# ------------------------------------------------------------
# experience_salary.csv contains:
# YearsExperience  -> input feature (X)
# Salary           -> output / target (y)

# ------------------------------------------------------------
# X and y EXPLANATION
# ------------------------------------------------------------
# X = data[["YearsExperience"]]
# - double brackets used to keep X in 2D table format
# - ML models in scikit-learn ALWAYS expect 2D data
# - shape of X becomes (rows, 1)

# y = data[["Salary"]]
# - target variable (what we want to predict)

# ------------------------------------------------------------
# LINEAR REGRESSION FORMULA
# ------------------------------------------------------------
# Salary = m * YearsExperience + c
# m -> slope (salary increase per year of experience)
# c -> intercept (salary when experience = 0)

# model.fit(X, y)
# - model learns best values of m and c from data

# ------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------
# st.title()  -> app heading
# st.write()  -> description text
# st.number_input() -> takes years of experience from user

# ------------------------------------------------------------
# USER INPUT
# ------------------------------------------------------------
# years_input is a float value entered by user
# Always passed as [[years_input]] during prediction
# because model expects 2D table (rows x columns)

# Example:
# model.predict([[3]])
# means -> 1 row, 1 column (YearsExperience = 3)

# ------------------------------------------------------------
# PREDICTION
# ------------------------------------------------------------
# model.predict([[years_input]])
# - returns predicted salary using y = mx + c

# ------------------------------------------------------------
# GRAPH EXPLANATION
# ------------------------------------------------------------
# Scatter Plot (Blue dots)
# - Actual data points from CSV

# Regression Line (Red line)
# - Best fit line learned by model

# ------------------------------------------------------------
# IMPORTANT ML RULE (VERY IMPORTANT)
# ------------------------------------------------------------
# Training data shape and prediction data shape MUST match
# If X shape = (n, 1) then predict input must be (1, 1)

# ------------------------------------------------------------
# COMMON MISTAKE
# ------------------------------------------------------------
# model.predict([3])   -> ERROR (1D array)
# model.predict([[3]]) -> CORRECT (2D table)

# ------------------------------------------------------------
# END OF NOTES

#scikit-learn handles the machine learning logic, while Streamlit is used to create an interactive interface to display inputs, predictions, and visualizations ------------------------------------------------------------
