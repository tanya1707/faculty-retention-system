import streamlit as st
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

# Sidebar Navigation
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", [
    "Retention Prediction",
    "Faculty Feedback Form",
    "Feedback Dashboard"
])


# -------------------------------------------------------------
# 🔮 PAGE 1 — RETENTION PREDICTION
# -------------------------------------------------------------
if page == "Retention Prediction":
    st.title("Faculty Retention Prediction System")

    department = st.selectbox("Department", ["CSE", "ECE", "IT", "Civil", "Mechanical"])
    satisfaction = st.slider("Satisfaction Score (1–10)", 1, 10)
    reason = st.selectbox(
        "Reason for Leaving",
        ["None", "Salary Dissatisfaction", "Workload Stress", "Growth Issues", "Personal Reasons"]
    )

    if st.button("Predict Status"):
        input_data = {
            'Department': [department],
            'SatisfactionScore': [satisfaction],
            'ReasonForLeaving': [reason]
        }

        df_input = pd.DataFrame(input_data)
        prediction = model.predict(df_input)[0]

        if prediction == "Left":
            st.error("Prediction: Faculty is likely to **LEAVE** ❌")
        else:
            st.success("Prediction: Faculty will **STAY** ✔️")


# -------------------------------------------------------------
# 📝 PAGE 2 — FACULTY FEEDBACK FORM
# -------------------------------------------------------------
if page == "Faculty Feedback Form":
    st.title("📝 Faculty Feedback Form")

    faculty_name = st.text_input("Faculty Name")
    faculty_dept = st.selectbox("Department", ["CSE", "ECE", "IT", "Civil", "Mechanical"])
    teaching_exp = st.number_input("Teaching Experience (years)", min_value=0, max_value=40)
    work_env = st.slider("Work Environment Satisfaction (1-10)", 1, 10)
    workload = st.slider("Workload Stress Level (1-10)", 1, 10)
    improvements = st.text_area("Suggestions for Improvement")

    if st.button("Submit Feedback"):
        feedback_data = {
            "Name": faculty_name,
            "Department": faculty_dept,
            "Experience": teaching_exp,
            "Work Environment Score": work_env,
            "Workload Stress": workload,
            "Suggestions": improvements
        }

        df_feedback = pd.DataFrame([feedback_data])

        feedback_file = "data/faculty_feedback.csv"

        if not os.path.exists(feedback_file):
            df_feedback.to_csv(feedback_file, index=False)
        else:
            df_feedback.to_csv(feedback_file, mode='a', header=False, index=False)

        st.success("🎉 Feedback recorded successfully!")


# -------------------------------------------------------------
# 📊 PAGE 3 — FEEDBACK DASHBOARD (Matplotlib)
# -------------------------------------------------------------
if page == "Feedback Dashboard":
    st.title("📊 Faculty Feedback Dashboard (Matplotlib)")

    feedback_file = "data/faculty_feedback.csv"

    if os.path.exists(feedback_file):
        df = pd.read_csv(feedback_file)

        st.subheader("Raw Feedback Data")
        st.dataframe(df)

        # ------------------------------
        # 🎯 Plot 1: Department Count
        # ------------------------------
        st.subheader("Department-wise Feedback Count")
        plt.figure(figsize=(7, 4))
        df['Department'].value_counts().plot(kind='bar')
        plt.xlabel("Department")
        plt.ylabel("Number of Feedback Entries")
        plt.title("Feedback Count by Department")
        st.pyplot(plt)

        # ------------------------------
        # 🎯 Plot 2: Work Environment Score Distribution
        # ------------------------------
        st.subheader("Work Environment Satisfaction Distribution")
        plt.figure(figsize=(7, 4))
        plt.hist(df['Work Environment Score'], bins=10)
        plt.xlabel("Satisfaction Score")
        plt.ylabel("Frequency")
        plt.title("Work Environment Score Distribution")
        st.pyplot(plt)

        # ------------------------------
        # 🎯 Plot 3: Workload vs Satisfaction
        # ------------------------------
        st.subheader("Workload Stress vs Satisfaction")
        plt.figure(figsize=(7, 4))
        plt.scatter(df['Workload Stress'], df['Work Environment Score'])
        plt.xlabel("Workload Stress")
        plt.ylabel("Satisfaction")
        plt.title("Workload Stress vs Satisfaction Score")
        st.pyplot(plt)

    else:
        st.warning("⚠ No feedback data found. Please add feedback first.")
