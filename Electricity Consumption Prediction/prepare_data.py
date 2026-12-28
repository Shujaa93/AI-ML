
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "household_power_consumption.txt"
OUTPUT_PATH = PROJECT_DIR / "data" / "processed"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

print("Loading electricity dataset...")

# Load original dataset
df = pd.read_csv(
    DATA_PATH,
    sep=";",
    na_values="?",
    low_memory=False
)

# Convert measurement columns to numeric
numeric_columns = [
    "Global_active_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert dates
df["Date"] = pd.to_datetime(
    df["Date"],
    dayfirst=True,
    errors="coerce"
).dt.normalize()

# Remove invalid dates
df = df.dropna(subset=["Date"])

# Select the same three-year period
df = df[
    (df["Date"] >= "2007-01-01") &
    (df["Date"] <= "2009-12-31")
].copy()

# Count valid minute-level readings per day
daily_counts = df.groupby("Date")["Global_active_power"].count()

# Keep only days with exactly 1440 readings
complete_days = daily_counts[daily_counts == 1440]

df_clean = df[df["Date"].isin(complete_days.index)].copy()

print("Complete days:", len(complete_days))
print("Incomplete days:", len(daily_counts) - len(complete_days))

# Aggregate daily measurements
daily = df_clean.groupby("Date").agg({
    "Global_active_power": "sum",
    "Sub_metering_1": "sum",
    "Sub_metering_2": "sum",
    "Sub_metering_3": "sum"
})

# Convert measurements into kWh
daily["Daily_Consumption_kWh"] = (
    daily["Global_active_power"] / 60
)

daily["sub_meter_1_today"] = daily["Sub_metering_1"] / 1000
daily["sub_meter_2_today"] = daily["Sub_metering_2"] / 1000
daily["sub_meter_3_today"] = daily["Sub_metering_3"] / 1000

# Keep only required columns
daily = daily[
    [
        "Daily_Consumption_kWh",
        "sub_meter_1_today",
        "sub_meter_2_today",
        "sub_meter_3_today"
    ]
]

# Restore all calendar dates
full_dates = pd.date_range(
    start="2007-01-01",
    end="2009-12-31",
    freq="D"
)

daily = daily.reindex(full_dates)
daily.index.name = "datetime"

# Actual daily consumption
actual_usage = daily["Daily_Consumption_kWh"]

# Fill historical missing values only
history_usage = actual_usage.ffill(limit=3)

# Target: actual next-day consumption
daily["Target"] = actual_usage.shift(-1)

# Historical features
daily["usage_yesterday"] = history_usage.shift(1)
daily["usage_2_days_ago"] = history_usage.shift(2)
daily["usage_3_days_ago"] = history_usage.shift(3)
daily["usage_7_days_ago"] = history_usage.shift(7)

# Rolling averages
daily["average_last_7_days"] = (
    history_usage.shift(1).rolling(7).mean()
)

daily["average_last_14_days"] = (
    history_usage.shift(1).rolling(14).mean()
)

# Calendar features: feature date, not target date
daily["day_of_week"] = daily.index.day_of_week
daily["month"] = daily.index.month

# Exact training feature order
features = [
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

# Model-ready rows: all features and target must exist
model_df = daily[features + ["Target"]].dropna()

# Save processed daily dataset
daily.to_csv(OUTPUT_PATH / "daily_electricity_data.csv")

print("\nData preparation completed!")
print("Daily dataset shape:", daily.shape)
print("Model-ready dataset shape:", model_df.shape)
print("Missing values in model-ready dataset:",
      model_df.isnull().sum().sum())

print("\nLatest daily records:")
print(daily.tail())

print("\nProcessed CSV saved successfully!")
