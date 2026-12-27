from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"


@st.cache_resource
def train_model():
    dataset_path = Path(__file__).with_name("diabetes.csv")
    data = pd.read_csv(dataset_path).drop_duplicates()
    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "diabetes.csv is missing required columns: "
            + ", ".join(missing_columns)
        )

    imputation_values = {
        column: int(data[column].mean()) for column in ("SkinThickness", "Insulin")
    }
    for column, value in imputation_values.items():
        data[column] = data[column].replace(0, value)

    for column in required_columns:
        lower_quartile = data[column].quantile(0.25)
        upper_quartile = data[column].quantile(0.75)
        interquartile_range = upper_quartile - lower_quartile
        lower_bound = lower_quartile - 1.5 * interquartile_range
        upper_bound = upper_quartile + 1.5 * interquartile_range
        data = data.loc[data[column].gt(lower_bound) & data[column].lt(upper_bound)]

    x_train, _, y_train, _ = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.2,
        random_state=42,
    )
    model = LogisticRegression(solver="lbfgs", max_iter=1000)
    model.fit(x_train, y_train)
    return model, imputation_values


st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")
st.title("Diabetes Prediction")
st.write(
    "Enter the health measurements below to see an estimate from the "
    "logistic regression model."
)

model, imputation_values = train_model()

with st.form("prediction_form"):
    left_column, right_column = st.columns(2)
    with left_column:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=17, value=1)
        glucose = st.number_input("Glucose", min_value=0, max_value=199, value=120)
        blood_pressure = st.number_input(
            "Blood pressure", min_value=0, max_value=122, value=70
        )
        skin_thickness = st.number_input(
            "Skin thickness", min_value=0, max_value=99, value=20
        )
    with right_column:
        insulin = st.number_input("Insulin", min_value=0, max_value=846, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=67.1, value=30.0)
        pedigree = st.number_input(
            "Diabetes pedigree function",
            min_value=0.078,
            max_value=2.42,
            value=0.5,
            step=0.01,
            format="%.3f",
        )
        age = st.number_input("Age", min_value=21, max_value=81, value=30)

    submitted = st.form_submit_button("Estimate")

if submitted:
    input_values = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness or imputation_values["SkinThickness"],
        "Insulin": insulin or imputation_values["Insulin"],
        "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": age,
    }
    input_data = pd.DataFrame([input_values], columns=FEATURES)
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][
        list(model.classes_).index(1)
    ]

    if prediction == 1:
        st.warning(f"The model estimates a {probability:.1%} probability of diabetes.")
    else:
        st.success(f"The model estimates a {probability:.1%} probability of diabetes.")

st.caption(
    "This estimate is for educational purposes only and is not a medical "
    "diagnosis. Consult a qualified healthcare professional for medical advice."
)
