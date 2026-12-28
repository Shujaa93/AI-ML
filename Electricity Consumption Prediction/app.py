
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "gradient_boosting_model.pkl"

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "daily_electricity_data.csv"
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Electricity Consumption Predictor",
    page_icon="⚡",
    layout="wide"
)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]

    return model, features


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    df = df.dropna(subset=["datetime"])

    df = df.sort_values("datetime").reset_index(drop=True)

    return df


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    st.title("⚡ Household Electricity Consumption Predictor")

    st.write(
        "A Machine Learning application that predicts "
        "next-day household electricity consumption."
    )

    st.divider()

    # Check required files
    if not MODEL_PATH.exists():

        st.error("Trained model file not found.")

        st.stop()

    if not DATA_PATH.exists():

        st.error("Processed dataset not found.")

        st.stop()

    # Load model and dataset
    try:

        model, features = load_model()

        df = load_data()

    except Exception as error:

        st.error(f"Unable to load project files: {error}")

        st.stop()

    # Check feature compatibility
    missing_columns = [
        column
        for column in features
        if column not in df.columns
    ]

    if missing_columns:

        st.error(
            f"Required model features are missing: {missing_columns}"
        )

        st.stop()

    # Find latest complete feature record
    valid_rows = df.dropna(subset=features)

    if valid_rows.empty:

        st.error("No complete prediction record is available.")

        st.stop()

    latest_record = valid_rows.iloc[-1]

    # Prepare prediction input
    input_data = pd.DataFrame(
        [latest_record[features].to_dict()],
        columns=features
    )

    # Generate prediction
    try:

        prediction = float(model.predict(input_data)[0])

    except Exception as error:

        st.error(f"Prediction failed: {error}")

        st.stop()

    # Forecast date
    latest_date = latest_record["datetime"]

    forecast_date = latest_date + pd.Timedelta(days=1)

    latest_consumption = float(
        latest_record["Daily_Consumption_kWh"]
    )

    # ======================================
    # PREDICTION SUMMARY
    # ======================================

    st.subheader("Prediction Summary")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Latest Recorded Consumption",
            f"{latest_consumption:.2f} kWh"
        )

    with col2:

        st.metric(
            "Predicted Next-Day Consumption",
            f"{prediction:.2f} kWh"
        )

    with col3:

        st.metric(
            "Forecast Date",
            forecast_date.strftime("%d %b %Y")
        )

    st.info(
        f"The model uses data up to {latest_date.strftime('%d %B %Y')} "
        f"to forecast electricity consumption for "
        f"{forecast_date.strftime('%d %B %Y')}."
    )

    st.warning(
        "This is a historical demonstration using the UCI household "
        "electricity dataset. It is not a live prediction for today's "
        "household electricity consumption."
    )

    st.divider()

    # ======================================
    # CONSUMPTION HISTORY
    # ======================================

    st.subheader("Electricity Consumption History")

    chart_period = st.selectbox(
        "Select history period",
        ["Last 30 days", "Last 90 days", "Last 365 days", "All data"]
    )

    if chart_period == "Last 30 days":

        chart_df = df.tail(30)

    elif chart_period == "Last 90 days":

        chart_df = df.tail(90)

    elif chart_period == "Last 365 days":

        chart_df = df.tail(365)

    else:

        chart_df = df.copy()

    chart_data = chart_df[
        ["datetime", "Daily_Consumption_kWh"]
    ].dropna()

    chart_data = chart_data.set_index("datetime")

    st.line_chart(
        chart_data,
        y="Daily_Consumption_kWh"
    )

    st.caption(
        "The graph displays actual recorded daily electricity "
        "consumption in kilowatt-hours (kWh)."
    )

    st.divider()

    # ======================================
    # RECENT RECORDS
    # ======================================

    st.subheader("Recent Electricity Records")

    recent_data = df[
        ["datetime", "Daily_Consumption_kWh"]
    ].dropna().tail(10).copy()

    recent_data["datetime"] = (
        recent_data["datetime"].dt.strftime("%d %b %Y")
    )

    recent_data = recent_data.rename(
        columns={
            "datetime": "Date",
            "Daily_Consumption_kWh": "Consumption (kWh)"
        }
    )

    st.dataframe(
        recent_data.iloc[::-1],
        hide_index=True
    )

    st.divider()

    # ======================================
    # MODEL INFORMATION
    # ======================================

    st.subheader("Machine Learning Model Information")

    info_col1, info_col2 = st.columns(2)

    with info_col1:

        st.write("**Algorithm**")

        st.write("Gradient Boosting Regressor")

        st.write("**Number of Input Features**")

        st.write(len(features))

        st.write("**Prediction Type**")

        st.write("Next-day regression prediction")

    with info_col2:

        st.write("**Target Variable**")

        st.write("Daily electricity consumption (kWh)")

        st.write("**Dataset**")

        st.write("UCI Individual Household Electric Power Consumption")

        st.write("**Data Period**")

        st.write("January 2007 – December 2009")

    # ======================================
    # FEATURE IMPORTANCE
    # ======================================

    if hasattr(model, "feature_importances_"):

        st.divider()

        st.subheader("Feature Importance")

        importance_df = pd.DataFrame(
            {
                "Feature": features,
                "Importance": model.feature_importances_
            }
        )

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("Feature"),
            y="Importance"
        )

        st.caption(
            "Feature importance shows how much each input feature "
            "contributes to the trained model's predictions."
        )

    # ======================================
    # FOOTER
    # ======================================

    st.divider()

    st.caption(
        "Household Electricity Consumption Prediction | "
        "Machine Learning University Project"
    )


if __name__ == "__main__":

    main()
