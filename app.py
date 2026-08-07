import streamlit as st
import joblib
import numpy as np

# ---------------------------
# Load Model
# ---------------------------
model = joblib.load("iris_model.joblib")

species = ["Setosa", "Versicolor", "Virginica"]

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="Iris Flower Prediction",
    page_icon="🌸",
    layout="centered"
)

# ---------------------------
# Title
# ---------------------------
st.title("🌸 Iris Flower Species Predictor")

st.write(
    "Enter the flower measurements below and click **Predict** "
    "to identify the Iris species."
)

st.divider()

# ---------------------------
# User Inputs
# ---------------------------
sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=5.1,
    step=0.1,
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=3.5,
    step=0.1,
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=1.4,
    step=0.1,
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=0.2,
    step=0.1,
)

st.divider()

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict Species", use_container_width=True):

    sample = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    prediction = model.predict(sample)[0]

    st.success(f"Predicted Species: **{species[prediction]}**")

    # Get prediction probabilities
    # Prediction probabilities
    probabilities = model.predict_proba(sample)[0]

    st.subheader("Prediction Confidence")

    species = [
        ("🌸 Setosa", probabilities[0]),
        ("🌺 Versicolor", probabilities[1]),
        ("🌼 Virginica", probabilities[2]),
    ]

    for flower, prob in species:
        col1, col2 = st.columns([3, 1])

        with col1:
            st.write(f"**{flower}**")
            st.progress(float(prob))

        with col2:
            st.metric("", f"{prob * 100:.2f}%")