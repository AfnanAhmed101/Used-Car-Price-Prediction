
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.features.build_features import build_features

MODEL_PATH = ROOT_DIR / "models" / "tuned" / "xgb_tuned_model.pkl"


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    .hero {
        padding: 2.5rem;
        border-radius: 15px;
        background: linear-gradient(120deg, #14213d, #243b65);
        color: white;
        margin-bottom: 2rem;
    }

    .hero h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
    }

    .hero p {
        color: #dce6f5;
        font-size: 1.1rem;
    }

    .result {
        padding: 2rem;
        border-radius: 15px;
        background-color: #e8f5e9;
        border: 1px solid #b7dfbb;
        text-align: center;
    }

    .result-label {
        color: #356b46;
        font-size: 1.1rem;
    }

    .result-price {
        color: #176b36;
        font-size: 2.5rem;
        font-weight: 700;
    }

    .footer {
        text-align: center;
        color: gray;
        padding-top: 1rem;
    }

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <h1>🚗 Used Car Price Predictor</h1>
    <p>
        Estimate the market value of a used car using
        a machine learning model powered by XGBoost.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# INPUT FORM
# ==================================================

st.subheader("Vehicle Information")

st.write(
    "Enter your vehicle details below to generate a price estimate."
)

with st.form("car_prediction_form"):

    # VEHICLE DETAILS
    st.markdown("### 🚘 Vehicle Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        brand = st.text_input(
            "Brand",
            placeholder="e.g. BMW"
        )

    with col2:
        car_model = st.text_input(
            "Model",
            placeholder="e.g. 3 Series"
        )

    with col3:
        model_year = st.number_input(
            "Model Year",
            min_value=1900,
            max_value=2026,
            value=2020,
            step=1
        )

    st.divider()

    # ENGINE DETAILS
    st.markdown("### ⚙️ Engine & Performance")

    col1, col2 = st.columns(2)

    with col1:
        fuel_type = st.text_input(
            "Fuel Type",
            placeholder="e.g. Gasoline"
        )

        engine = st.text_input(
            "Engine",
            placeholder="e.g. 2.0L I4 16V GDI DOHC Turbo"
        )

    with col2:
        transmission = st.text_input(
            "Transmission",
            placeholder="e.g. 8-Speed Automatic"
        )

        milage = st.number_input(
            "Mileage (miles)",
            min_value=0,
            max_value=1_000_000,
            value=50000,
            step=1000
        )

    st.divider()

    # APPEARANCE
    st.markdown("### 🎨 Appearance")

    col1, col2 = st.columns(2)

    with col1:
        ext_col = st.text_input(
            "Exterior Color",
            placeholder="e.g. Black"
        )

    with col2:
        int_col = st.text_input(
            "Interior Color",
            placeholder="e.g. Beige"
        )

    st.divider()

    # CONDITION
    st.markdown("### 📋 Vehicle Condition")

    col1, col2 = st.columns(2)

    with col1:
        accident = st.selectbox(
            "Accident History",
            [
                "None reported",
                "At least 1 accident or damage reported"
            ]
        )

    with col2:
        clean_title = st.selectbox(
            "Clean Title",
            ["Yes", "No"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Car Price",
        use_container_width=True
    )


# ==================================================
# GENERATE PREDICTION
# ==================================================

if submitted:

    required_fields = {
        "Brand": brand,
        "Model": car_model,
        "Fuel Type": fuel_type,
        "Engine": engine,
        "Transmission": transmission,
        "Exterior Color": ext_col,
        "Interior Color": int_col
    }

    missing_fields = [
        name
        for name, value in required_fields.items()
        if not value.strip()
    ]

    if missing_fields:

        st.error(
            "Please complete the following fields: "
            + ", ".join(missing_fields)
        )

    else:

        try:

            # Create input dataframe
            input_data = pd.DataFrame([{
                "brand": brand.strip(),
                "model": car_model.strip(),
                "model_year": model_year,
                "milage": f"{milage:,} mi.",
                "fuel_type": fuel_type.strip(),
                "engine": engine.strip(),
                "transmission": transmission.strip(),
                "ext_col": ext_col.strip(),
                "int_col": int_col.strip(),
                "accident": accident,
                "clean_title": clean_title,
                "price": "$0"
            }])

            # Apply feature engineering
            input_data = build_features(input_data)

            # Remove placeholder target
            input_data = input_data.drop(
                columns=["price"]
            )

            # Generate prediction
            prediction = model.predict(input_data)[0]

            if prediction < 0:
                st.warning(
                    "The model returned a negative price estimate. "
                    "Please verify the vehicle details."
                )
            else:

                st.divider()

                st.subheader("Prediction Result")

                st.markdown(
                            f"""
                            <div class="result">
                                <div class="result-label">
                                    Estimated Used Car Price
                                </div>
                                <div class="result-price">
                                    ${prediction:,.2f}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                st.caption(
                    "This estimate is generated by a machine learning "
                    "model and should not be considered a guaranteed "
                    "market price."
                )

        except Exception as error:

            st.error(
                f"An error occurred while generating the prediction: {error}"
            )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    Used Car Price Prediction |
    Built with Python, Scikit-learn, XGBoost and Streamlit
</div>
""", unsafe_allow_html=True)
