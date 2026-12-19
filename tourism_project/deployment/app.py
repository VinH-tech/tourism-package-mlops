"""
Streamlit app: Wellness Tourism Package purchase prediction.

Loads the model that the GitHub Actions pipeline committed to
tourism_project/deployment/, collects customer details from the user,
puts them into a one-row DataFrame and shows the predicted likelihood
that the customer will buy the Wellness Tourism Package.
"""
import os

import joblib
import pandas as pd
import streamlit as st

# Model file sits next to this script in the repo
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
CLASSIFICATION_THRESHOLD = 0.45  # same threshold used when evaluating in train.py

st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧳")


@st.cache_resource  # load the model once, not on every widget interaction
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("🧳 Wellness Tourism Package Predictor")
st.write(
    "Visit with Us: enter a customer's details to estimate whether they are "
    "likely to purchase the **Wellness Tourism Package** before the sales team "
    "contacts them."
)

# ---------------- Collect inputs ----------------
st.subheader("Customer details")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox(
        "Marital status", ["Married", "Single", "Divorced"])
    occupation = st.selectbox(
        "Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    monthly_income = st.number_input(
        "Monthly income", min_value=0, max_value=1_000_000, value=23000, step=500)
    city_tier = st.selectbox("City tier", [1, 2, 3])
with col2:
    passport = st.selectbox("Holds a valid passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])
    number_of_trips = st.number_input(
        "Average trips per year", min_value=0, max_value=50, value=3)
    number_of_person_visiting = st.number_input(
        "People travelling with customer", min_value=1, max_value=10, value=3)
    number_of_children_visiting = st.number_input(
        "Children under 5 travelling", min_value=0, max_value=10, value=1)
    preferred_property_star = st.selectbox("Preferred hotel rating", [3, 4, 5])

st.subheader("Sales interaction")
col3, col4 = st.columns(2)
with col3:
    type_of_contact = st.selectbox(
        "Type of contact", ["Self Enquiry", "Company Invited"])
    product_pitched = st.selectbox(
        "Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration_of_pitch = st.number_input(
        "Pitch duration (minutes)", min_value=0, max_value=200, value=15)
with col4:
    number_of_followups = st.number_input(
        "Number of follow-ups", min_value=0, max_value=10, value=4)
    pitch_satisfaction_score = st.slider("Pitch satisfaction score", 1, 5, 3)

# ---------------- Inputs -> DataFrame ----------------
# Column names and order match the training data (Xtrain.csv)
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": number_of_person_visiting,
    "NumberOfFollowups": number_of_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_satisfaction_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": number_of_children_visiting,
    "MonthlyIncome": monthly_income,
}])

with st.expander("Show the input sent to the model"):
    st.dataframe(input_df)

# ---------------- Predict ----------------
if st.button("Predict", type="primary"):
    probability = float(model.predict_proba(input_df)[0, 1])
    will_buy = probability >= CLASSIFICATION_THRESHOLD

    st.subheader("Prediction")
    st.metric("Purchase probability", f"{probability:.1%}")
    if will_buy:
        st.success("✅ Likely to purchase: prioritize this customer for outreach.")
    else:
        st.warning("❌ Unlikely to purchase: lower priority for this campaign.")
    st.caption(f"Decision threshold: {CLASSIFICATION_THRESHOLD:.0%}")
