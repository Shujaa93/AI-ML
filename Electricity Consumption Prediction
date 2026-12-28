# Daily Household Electricity Consumption Prediction

A Machine Learning project that predicts next-day household electricity consumption using historical electricity usage patterns. The project compares **Random Forest** and **Gradient Boosting** regression models and provides an interactive Streamlit dashboard for predictions and data visualization.

## Project Overview

Electricity consumption varies from day to day depending on household usage patterns. Predicting future consumption can help users understand their expected electricity usage and plan their energy consumption.

This project uses historical household electricity data to predict the next day's electricity consumption in **kilowatt-hours (kWh)**.

### Main Objectives

- Analyze historical household electricity consumption.
- Clean and preprocess raw electricity data.
- Convert minute-level readings into daily consumption.
- Engineer meaningful time-based and consumption-based features.
- Train and compare multiple Machine Learning models.
- Evaluate model performance using standard regression metrics.
- Predict next-day electricity consumption.
- Display results through an interactive Streamlit dashboard.

## Dataset

**Dataset:** Individual Household Electric Power Consumption

**Source:** UCI Machine Learning Repository

**Link:** https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

### Dataset Information

- Original data contains approximately 2 million minute-level records.
- Data was collected from a single household in France.
- Original collection period: December 2006 to November 2010.
- Selected project period: January 2007 to December 2009.
- Selected period contains 1,096 calendar days.

### Target Variable

`Daily_Consumption_kWh`

The target is the actual electricity consumption of the following day.

## Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the original household electricity dataset.
2. Converted date and time columns into a datetime format.
3. Converted numerical columns into appropriate data types.
4. Handled missing and invalid readings.
5. Aggregated minute-level readings into daily electricity consumption.
6. Converted Global Active Power readings from kW to kWh.
7. Converted sub-meter readings from Wh to kWh.
8. Identified complete and incomplete days.
9. Filled short gaps in historical usage features using forward filling, with a maximum limit of three consecutive days.
10. Created lag and rolling-average features.
11. Removed rows with missing values required for model training.

### Final Dataset

| Description | Value |
|---|---:|
| Calendar days | 1,096 |
| Complete days | 1,041 |
| Incomplete days | 55 |
| Final model-ready rows | 977 |
| Input features | 12 |
| Missing values in final data | 0 |

## Feature Engineering

The project uses 12 input features:

| Feature | Description |
|---|---|
| Daily_Consumption_kWh | Current day's electricity consumption |
| usage_yesterday | Consumption one day ago |
| usage_2_days_ago | Consumption two days ago |
| usage_3_days_ago | Consumption three days ago |
| usage_7_days_ago | Consumption seven days ago |
| average_last_7_days | Average consumption over the last seven days |
| average_last_14_days | Average consumption over the last fourteen days |
| day_of_week | Day of the week |
| month | Month of the year |
| sub_meter_1_today | Sub-meter 1 daily consumption |
| sub_meter_2_today | Sub-meter 2 daily consumption |
| sub_meter_3_today | Sub-meter 3 daily consumption |

**Prediction target:** Next day's actual `Daily_Consumption_kWh`.

The model uses information available after the current day has finished to predict the following day.

## Machine Learning Models

Two regression algorithms were implemented and compared:

### 1. Random Forest Regressor

Random Forest combines multiple decision trees and averages their predictions to improve predictive performance.

### 2. Gradient Boosting Regressor

Gradient Boosting builds decision trees sequentially, where each new tree attempts to correct errors made by previous trees.

Both models were evaluated using the same chronological data split.

## Model Training and Evaluation

The dataset was divided chronologically to preserve the time order of observations.

| Dataset | Samples |
|---|---:|
| Training | 683 |
| Validation | 146 |
| Testing | 148 |
| **Total** | **977** |

### Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 4.576 | 5.766 | 0.366 |
| Gradient Boosting | 4.529 | 5.586 | 0.405 |

Gradient Boosting performed better on the validation dataset and was selected as the final model.

### Final Test Results

| Metric | Result |
|---|---:|
| MAE | 3.968 kWh |
| RMSE | 5.337 kWh |
| R² Score | 0.636 |

### Evaluation Metrics

- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted consumption.
- **RMSE (Root Mean Squared Error):** Measures prediction errors while penalizing larger errors more heavily.
- **R² Score:** Measures how much of the variation in the test target is explained by the model.

The final model achieved an R² score of 0.636 on the test dataset.

## Feature Importance

Feature importance helps identify which input variables contributed most to the Gradient Boosting model's predictions.

The most influential features were:

1. Daily_Consumption_kWh
2. average_last_7_days
3. day_of_week
4. average_last_14_days
5. usage_2_days_ago

The results indicate that recent electricity consumption patterns are important for next-day predictions.

## Streamlit Dashboard

The project includes an interactive Streamlit dashboard.

### Dashboard Features

- Next-day electricity consumption prediction.
- Prediction summary.
- Historical electricity consumption graph.
- Recent consumption records.
- Model information.
- Feature importance visualization.

To launch the dashboard, run the application locally.

**Note:** The saved model and processed dataset are required for the normal dashboard and prediction workflow. If you clone 
the repository, make sure these files are included or follow the dataset preparation process.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Jupyter Notebook

## Limitations

- The dataset represents only one household in France.
- The model may not generalize to other households or countries.
- Predictions are in kWh, not electricity bills in Pakistani Rupees.
- Electricity prices, taxes, and regional billing policies are not included.
- Model performance depends on the quality and availability of historical readings.
- The dashboard demonstrates predictions using the available historical dataset, not live household electricity readings.


**Shujaat Hussain**
BS Artificial Intelligence Student

## Acknowledgements

Thanks to the UCI Machine Learning Repository for providing the Individual Household Electric Power Consumption dataset.

---

**Project Type:** Machine Learning / Regression / Time-Series Feature Engineering
**Status:** Completed Academic Project
