
import joblib
import pandas as pd
from pathlib import Path
import sys

# -----------------------------------
# PROJECT PATHS
# -----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "gradient_boosting_model.pkl"

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "daily_electricity_data.csv"
)

# -----------------------------------
# EXPECTED MODEL FEATURES
# -----------------------------------

EXPECTED_FEATURES = [
    "Daily_Consumption_kWh",
    "usage_yesterday",
    "usage_2_days_ago",
    "usage_3_days_ago",
    "usage_7_days_ago",
    "average_last_7_days",
    "average_last_14_days",
    "day_of_week",
    "month",
    "sub_meter_1_today",
    "sub_meter_2_today",
    "sub_meter_3_today"
]


def main():

    print("\n======================================")
    print("   HOUSEHOLD ELECTRICITY PREDICTION")
    print("======================================")

    # Check required files
    if not MODEL_PATH.exists():
        print("\nERROR: Trained model file not found.")
        return

    if not DATA_PATH.exists():
        print("\nERROR: Processed dataset not found.")
        return

    # Load trained model
    print("\nLoading trained model...")
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]

    # Verify feature compatibility
    if features != EXPECTED_FEATURES:
        print("\nERROR: Model feature configuration mismatch.")
        print("Please verify the training model.")
        return

    # Load processed data
    print("Loading processed electricity data...")
    df = pd.read_csv(DATA_PATH)

    if "datetime" not in df.columns:
        print("\nERROR: datetime column is missing.")
        return

    # Check required features
    missing_columns = [
        col for col in features if col not in df.columns
    ]

    if missing_columns:
        print("\nERROR: Required features are missing:")
        print(missing_columns)
        return

    # Convert dates
    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    # Sort records chronologically
    df = df.dropna(subset=["datetime"])
    df = df.sort_values("datetime")

    # Select latest row with all required features
    valid_rows = df.dropna(subset=features)

    if valid_rows.empty:
        print("\nERROR: No complete feature record available.")
        return

    latest_record = valid_rows.iloc[-1]

    # Prepare model input
    input_df = pd.DataFrame(
        [latest_record[features].to_dict()],
        columns=features
    )

    # Generate next-day prediction
    prediction = model.predict(input_df)[0]

    # Determine forecast date
    feature_date = latest_record["datetime"]
    forecast_date = feature_date + pd.Timedelta(days=1)

    # Display results
    print("\n======================================")
    print("             PREDICTION")
    print("======================================")

    print(f"\nLatest available data: {feature_date:%d %B %Y}")
    print(f"Forecast date:         {forecast_date:%d %B %Y}")

    print(
        f"\nToday's consumption: "
        f"{latest_record['Daily_Consumption_kWh']:.2f} kWh"
    )

    print(
        f"Predicted next-day consumption: "
        f"{prediction:.2f} kWh"
    )

    print("\n======================================")
    print("Prediction completed successfully!")
    print("======================================")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nAn unexpected error occurred:")
        print(error)
        sys.exit(1)
