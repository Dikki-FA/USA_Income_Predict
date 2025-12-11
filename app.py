import streamlit as st
import pandas as pd
import joblib

def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

local_css("style.css")

# Load model dan preprocessor
model = joblib.load("income_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

st.title("USA Income Prediction")

st.write("Masukkan data individu untuk memprediksi apakah income <=50K atau >50K.")

# Form input pengguna
age = st.number_input("Age", min_value=17, max_value=90, value=30)
workclass = st.selectbox("Workclass", [
    "Private","Self-emp-not-inc","Self-emp-inc","Federal-gov","Local-gov",
    "State-gov","Without-pay","Never-worked","Other"
])

#versi numerik:
#education_num = st.number_input("EducationNum (1-16)",min_value=1, max_value=16, value=10)

education = st.selectbox(
    "Education",
    [
        "Preschool",
        "1st-4th",
        "5th-6th",
        "7th-8th",
        "9th",
        "10th",
        "11th",
        "12th",
        "HS-grad",
        "Some-college",
        "Assoc-voc",
        "Assoc-acdm",
        "Bachelors",
        "Masters",
        "Doctorate",
        "Prof-school"
    ]
)

if education == "Preschool":
    education_num = 1
elif education == "1st-4th":
    education_num = 2
elif education == "5th-6th":
    education_num = 3
elif education == "7th-8th":
    education_num = 4
elif education == "9th":
    education_num = 5
elif education == "10th":
    education_num = 6
elif education == "11th":
    education_num = 7
elif education == "12th":
    education_num = 8
elif education == "HS-grad":
    education_num = 9
elif education == "Some-college":
    education_num = 10
elif education == "Assoc-voc":
    education_num = 11
elif education == "Assoc-acdm":
    education_num = 12
elif education == "Bachelors":
    education_num = 13
elif education == "Masters":
    education_num = 14
elif education == "Doctorate":
    education_num = 15
elif education == "Prof-school":
    education_num = 16

marital_status = st.selectbox("Marital Status", [
    "Never-married","Married-civ-spouse","Divorced","Married-spouse-absent",
    "Separated","Married-AF-spouse","Widowed"
])
occupation = st.selectbox("Occupation", [
    "Adm-clerical","Exec-managerial","Handlers-cleaners","Prof-specialty","Other-service",
    "Sales","Craft-repair","Transport-moving","Farming-fishing","Machine-op-inspct",
    "Tech-support","Protective-serv","Armed-Forces","Priv-house-serv","Other"
])
relationship = st.selectbox("Relationship", [
    "Not-in-family","Husband","Wife","Own-child","Unmarried","Other-relative"
])
race = st.selectbox("Race", [
    "White","Black","Asian-Pac-Islander","Amer-Indian-Eskimo","Other"
])
gender = st.selectbox("Gender", ["Male","Female"])
capital_gain = st.number_input("Capital Gain", min_value=0, max_value=100000, value=0)
capital_loss = st.number_input("capital loss", min_value=0, max_value=5000, value=0)
hours_per_week = st.number_input("Hours per Week", min_value=0, max_value=80, value=40)
native_country = st.selectbox("Native Country", [
    "United-States","Mexico","India","Philippines","Germany","Canada","England","Other"
])

if st.button("Prediksi Income"):  
    input_df = pd.DataFrame([{
        "Age": age,
        "Workclass": workclass,
        "EducationNum": education_num,
        "Marital Status": marital_status,
        "Occupation": occupation,
        "Relationship": relationship,
        "Race": race,
        "Gender": gender,
        "Capital Gain": capital_gain,
        "capital loss": capital_loss,
        "Hours per Week": hours_per_week,
        "Native Country": native_country
    }])

    # Transform + prediksi
    X_new = preprocessor.transform(input_df)

    # Prediksi
    pred = model.predict(X_new)[0]   
    hasil = pred

    # Probabilitas
    proba = model.predict_proba(X_new)[0]
    st.write(f"Probabilitas {model.classes_[0]}: {proba[0]:.3f}")
    st.write(f"Probabilitas {model.classes_[1]}: {proba[1]:.3f}")

    st.success(f"Hasil Prediksi Income: {hasil}")
