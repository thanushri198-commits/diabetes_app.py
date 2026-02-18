# ==========================================
# 🏥 ADVANCED DIABETES PREDICTION SYSTEM
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import smtplib
from email.mime.text import MIMEText

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(page_title="Diabetes Dashboard", layout="wide")

# ==========================================
# LOGIN SYSTEM
# ==========================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def login():
    st.title("🔐 Hospital Login Portal")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state.logged_in = True
            st.success("Login Successful ✅")
            st.rerun()
        else:
            st.error("Invalid Credentials ❌")

if not st.session_state.logged_in:
    login()
    st.stop()

# ==========================================
# DARK / LIGHT THEME
# ==========================================

theme = st.sidebar.radio("Choose Theme", ["Light", "Dark"])

if theme == "Dark":
    dark_style = """
        <style>
        .stApp {
            background-color: #0E1117;
            color: white;
        }
        </style>
    """
    st.markdown(dark_style, unsafe_allow_html=True)

else:
    light_style = """
        <style>
        .stApp {
            background-color: white;
            color: black;
        }
        </style>
    """
    st.markdown(light_style, unsafe_allow_html=True)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("diabetes.csv")

data = load_data()

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==========================================
# TRAIN MODELS
# ==========================================

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("🏥 Diabetes Prediction Dashboard")

m1, m2 = st.columns(2)

m1.metric("Logistic Accuracy", f"{log_model.score(X_test, y_test):.2f}")
m2.metric("Random Forest Accuracy", f"{rf_model.score(X_test, y_test):.2f}")

# ==========================================
# EMAIL FUNCTION
# ==========================================

def send_email_alert(confidence):

    sender = "your_email@gmail.com"
    password = "your_app_password"
    receiver = "receiver_email@gmail.com"

    subject = "⚠ High Diabetes Risk Alert"
    body = f"Patient has very high diabetes risk.\nConfidence: {confidence:.2f}"

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = receiver

    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(sender, password)
    server.sendmail(sender, receiver, msg.as_string())
    server.quit()

# ==========================================
# DASHBOARD LAYOUT
# ==========================================

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("🧾 Patient Details")

    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose Level", 0, 200, 120)
    blood_pressure = st.number_input("Blood Pressure", 0, 150, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin Level", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.number_input("Age", 1, 120, 30)

    predict_btn = st.button("Predict")

with col2:

    st.subheader("📊 Prediction Result")

    if predict_btn:

        input_data = np.array([[pregnancies, glucose, blood_pressure,
                                skin_thickness, insulin, bmi, dpf, age]])

        input_scaled = scaler.transform(input_data)

        prediction = log_model.predict(input_scaled)
        confidence = log_model.predict_proba(input_scaled)[0][1]

        if confidence > 0.75:
            st.error("🔴 Very High Risk of Diabetes")
            st.progress(int(confidence * 100))
            send_email_alert(confidence)
            st.warning("🚨 Alert Email Sent")

        elif confidence > 0.5:
            st.warning("🟠 Moderate Risk of Diabetes")
            st.progress(int(confidence * 100))

        else:
            st.success("🟢 Low Risk of Diabetes")
            st.progress(int(confidence * 100))

        st.write(f"Confidence Score: {confidence:.2f}")

        # BMI Category
        st.subheader("📌 BMI Category")

        if bmi < 18.5:
            st.info("Underweight")
        elif 18.5 <= bmi < 25:
            st.success("Normal Weight")
        elif 25 <= bmi < 30:
            st.warning("Overweight")
        else:
            st.error("Obese")

# ==========================================
# LOGOUT BUTTON
# ==========================================

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()
