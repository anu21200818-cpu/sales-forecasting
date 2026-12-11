
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np


def train_model(data, test_size=0.2):
    """
    Train a Random Forest model using historical sales data.
    """

    series = pd.Series(data).dropna().sort_index()

    if len(series) < 10:
        raise ValueError("At least 10 sales records are required.")

    df = pd.DataFrame({"Sales": series})

    # Create time-based features
    df["Day"] = df.index.day
    df["Month"] = df.index.month
    df["Year"] = df.index.year
    df["DayOfWeek"] = df.index.dayofweek
    df["Lag_1"] = df["Sales"].shift(1)
    df["Lag_7"] = df["Sales"].shift(7)

    df = df.dropna()

    if len(df) < 5:
        raise ValueError("Not enough records to train the model.")

    features = ["Day", "Month", "Year", "DayOfWeek", "Lag_1", "Lag_7"]
    X = df[features]
    y = df["Sales"]

    split = max(1, int(len(df) * (1 - test_size)))

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test) if len(X_test) else np.array([])

    metrics = {}

    if len(y_test):
        metrics = {
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
        }

    return model, metrics
