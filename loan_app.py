import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Title
st.title("Loan Approval Prediction System")

# Dataset
data = pd.read_csv("loan_approval_dataset.csv")

df = pd.DataFrame(data)
df.columns = df.columns.str.strip()
df = df.dropna()

# Features and Target
x = df[["income_annum", "loan_amount", "Salary"]]
y = df["loan_status"]

# Split Data
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=1
)

# Models
lr = LogisticRegression(max_iter=1000)
dt = DecisionTreeClassifier()
rf = RandomForestClassifier()

# Train Models
lr.fit(x_train, y_train)
dt.fit(x_train, y_train)
rf.fit(x_train, y_train)

# Accuracy
lr_acc = accuracy_score(y_test, lr.predict(x_test))
dt_acc = accuracy_score(y_test, dt.predict(x_test))
rf_acc = accuracy_score(y_test, rf.predict(x_test))

st.subheader("Model Accuracy")

st.write("Logistic Regression Accuracy:", round(lr_acc * 100, 2), "%")
st.write("Decision Tree Accuracy:", round(dt_acc * 100, 2), "%")
st.write("Random Forest Accuracy:", round(rf_acc * 100, 2), "%")

# User Input
st.subheader("Enter Loan Details")

income_annum = st.number_input(
    "Income Annum",
    min_value=0,
    value=500000
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0,
    value=100000
)

salary = st.number_input(
    "Salary",
    min_value=0,
    value=50000
)

# Prediction Button
if st.button("Predict"):

    user_data = [[income_annum, loan_amount, salary]]

    lr_result = lr.predict(user_data)[0]
    dt_result = dt.predict(user_data)[0]
    rf_result = rf.predict(user_data)[0]

    st.subheader("Prediction Results")

    st.write("Logistic Regression :", lr_result)
    st.write("Decision Tree :", dt_result)
    st.write("Random Forest :", rf_result)