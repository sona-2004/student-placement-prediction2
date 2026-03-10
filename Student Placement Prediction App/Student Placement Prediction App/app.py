# ============================================================
# Student Placement Prediction - Streamlit Web Application
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64


# Background Image Functions
def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_background(png_file):
    bin_str = get_base64(png_file)
    page_bg_img = f'''
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{bin_str}");
        background-size: cover;
    }}
    </style>
    '''
    st.markdown(page_bg_img, unsafe_allow_html=True)

set_background('1.avif')

# ------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="centered"
)

# ------------------------------------------------------------
# Custom CSS (Attractive Design)
# ------------------------------------------------------------
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 36px;
    color: #1F618D;
    font-weight: bold;
}
.sub-title {
    text-align: center;
    font-size: 18px;
    color: #566573;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 20px;
}
.placed {
    background-color: #D5F5E3;
    color: #145A32;
}
.not-placed {
    background-color: #FADBD8;
    color: #922B21;
}
.footer {
    text-align: center;
    font-size: 14px;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Load Saved Model, Encoders, Scaler
# ------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("hybrid_rf_svm_model.pkl")
    encoders = joblib.load("label_encoders.pkl")
    scaler = joblib.load("robust_scaler.pkl")
    return model, encoders, scaler

model, encoders, scaler = load_artifacts()

# ------------------------------------------------------------
# Title
# ------------------------------------------------------------
st.markdown("<div class='main-title'>🎓 Student Placement Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Hybrid Random Forest – SVM Model</div><br>", unsafe_allow_html=True)

# ------------------------------------------------------------
# Input Form
# ------------------------------------------------------------
with st.form("placement_form"):
    st.subheader("📋 Enter Student Details")

    CGPA = st.slider("CGPA", 5.0, 10.0, 8.0, 0.01)
    TechnicalSkill = st.slider("Technical Skill Score", 0, 100, 75)
    AptitudeScore = st.slider("Aptitude Score", 0, 100, 70)
    CommunicationSkill = st.slider("Communication Skill Score", 0, 100, 70)
    Attendance = st.slider("Attendance (%)", 60, 100, 85)
    Backlogs = st.selectbox("Number of Backlogs", [0, 1, 2, 3, 4, 5])

    Internship = st.radio("Internship Experience", ["Yes", "No"], horizontal=True)
    PlacementTraining = st.radio("Placement Training", ["Yes", "No"], horizontal=True)
    ExtracurricularActivities = st.radio("Extracurricular Activities", ["Yes", "No"], horizontal=True)

    submit = st.form_submit_button("🔍 Predict Placement")


# ------------------------------------------------------------
# Prediction Logic
# ------------------------------------------------------------
if submit:
    # Create input dataframe
    input_df = pd.DataFrame([{
        "CGPA": CGPA,
        "TechnicalSkill": TechnicalSkill,
        "AptitudeScore": AptitudeScore,
        "CommunicationSkill": CommunicationSkill,
        "Attendance": Attendance,
        "Backlogs": Backlogs,
        "Internship": Internship,
        "PlacementTraining": PlacementTraining,
        "ExtracurricularActivities": ExtracurricularActivities
    }])

    # Encode categorical features
    for col in ["Internship", "PlacementTraining", "ExtracurricularActivities"]:
        input_df[col] = encoders[col].transform(input_df[col])

    # Scale input features
    X_scaled = scaler.transform(input_df)

    # Predict class
    pred = int(model.predict(X_scaled)[0])

    # Predict probabilities
    proba = model.predict_proba(X_scaled)[0]
    not_placed_prob = proba[0] * 100
    placed_prob = proba[1] * 100

    # Decode prediction
    result = encoders["PlacementStatus"].inverse_transform([pred])[0]

    # --------------------------------------------------------
    # Display Prediction Result
    # --------------------------------------------------------
    if result == "Placed":
        st.markdown(
            "<div class='result-box placed'>🎉 PLACED</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<div class='result-box not-placed'>❌ NOT PLACED</div>",
            unsafe_allow_html=True
        )

    # --------------------------------------------------------
    # Display Probabilities
    # --------------------------------------------------------
    st.info(f"📊 Placement Probability: {placed_prob:.2f}%")
    st.info(f"📉 Not Placed Probability: {not_placed_prob:.2f}%")

    # --------------------------------------------------------
    # Confidence Visualization
    # --------------------------------------------------------
    st.subheader("📊 Placement Confidence")

    st.progress(int(placed_prob))
    st.caption(f"Confidence Score: {placed_prob:.2f}%")

    confidence_df = pd.DataFrame({
        "Outcome": ["Placed", "Not Placed"],
        "Probability (%)": [placed_prob, not_placed_prob]
    })

    st.bar_chart(confidence_df.set_index("Outcome"))

# --------------------------------------------------------
# Suggestions for NOT PLACED Students (Styled Box)
# --------------------------------------------------------
if result == "Not Placed":
    st.markdown("""
    <div style="
        background-color:#FFF3CD;
        border-left:8px solid #FFC107;
        padding:20px;
        border-radius:10px;
        margin-top:20px;
    ">
    <h3 style="color:#856404;">📌 Improvement Suggestions to Increase Placement Chances</h3>
    """, unsafe_allow_html=True)

    suggestions = []

    if CGPA < 7.5:
        suggestions.append("📘 Improve academic performance (CGPA ≥ 7.5 preferred).")

    if TechnicalSkill < 70:
        suggestions.append("💻 Strengthen technical skills through coding practice and projects.")

    if AptitudeScore < 65:
        suggestions.append("🧠 Practice aptitude and logical reasoning tests regularly.")

    if CommunicationSkill < 65:
        suggestions.append("🗣️ Enhance communication skills via presentations and mock interviews.")

    if Internship == "No":
        suggestions.append("🏢 Gain internship or industry exposure to improve employability.")

    if PlacementTraining == "No":
        suggestions.append("🎓 Enroll in placement training or career readiness programs.")

    if Backlogs > 0:
        suggestions.append("⚠️ Clear academic backlogs as early as possible.")

    for tip in suggestions:
        st.markdown(
            f"<p style='font-size:18px; font-weight:bold; margin:6px 0;'>• {tip}</p>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # --------------------------------------------------------
# Risk Analysis & Study Planner for NOT PLACED Students
# --------------------------------------------------------
if result == "Not Placed":

    # -------------------------------
    # Backlog-based Risk Assessment
    # -------------------------------
    if Backlogs == 0:
        risk_level = "LOW RISK"
        risk_color = "#D4EDDA"
        risk_text = "You have no backlogs. Focus on skills and interview preparation."
    elif Backlogs <= 2:
        risk_level = "MODERATE RISK"
        risk_color = "#FFF3CD"
        risk_text = "You have a few backlogs. Clearing them soon will improve placement chances."
    else:
        risk_level = "HIGH RISK"
        risk_color = "#F8D7DA"
        risk_text = "Multiple backlogs detected. Immediate academic focus is required."

    st.markdown(f"""
    <div style="
        background-color:{risk_color};
        padding:20px;
        border-radius:12px;
        margin-top:25px;
        border-left:8px solid #721c24;
    ">
    <h3>⚠️ Placement Risk Analysis</h3>
    <p style="font-size:18px; font-weight:bold;">
        Risk Level: {risk_level}
    </p>
    <p style="font-size:16px;">
        {risk_text}
    </p>
    </div>
    """, unsafe_allow_html=True)

    # -------------------------------
    # Weekly Study Planner (1 Hour/Day)
    # -------------------------------
    st.markdown("""
    <div style="
        background-color:#E8F4FD;
        padding:25px;
        border-radius:15px;
        margin-top:30px;
        border-left:8px solid #0D6EFD;
    ">
    <h3>📅 Personalized Weekly Study Planner (1 Hour / Day)</h3>
    """, unsafe_allow_html=True)

    study_plan = []

    if TechnicalSkill < 70:
        study_plan.append("💻 Technical Skills: Practice coding (DSA / core subjects)")
    if AptitudeScore < 65:
        study_plan.append("🧠 Aptitude: Quantitative & logical reasoning practice")
    if CommunicationSkill < 65:
        study_plan.append("🗣️ Communication: English speaking & mock interviews")
    if Internship == "No":
        study_plan.append("🏢 Career Prep: Apply for internships & mini projects")
    if PlacementTraining == "No":
        study_plan.append("🎓 Placement Prep: Resume building & interview questions")

    # Default if all scores are decent
    if len(study_plan) == 0:
        study_plan.append("📘 Revision: Revise core subjects & attend mock interviews")

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    for i, day in enumerate(days):
        task = study_plan[i % len(study_plan)]
        st.markdown(
            f"<p style='font-size:18px; font-weight:bold;'>📌 {day}: 1 Hour – {task}</p>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)



