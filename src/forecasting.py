
import pandas as pd


def forecast_future(model, historical_data, periods=30):
    """
    Generate future sales forecasts using a trained model.
    """

    history = pd.Series(historical_data).dropna().sort_index()

    if len(history) < 7:
        raise ValueError("At least 7 historical records are required.")

    predictions = []
    dates = []

    working = history.copy()

    for _ in range(periods):
        next_date = working.index[-1] + pd.Timedelta(days=1)

        features = pd.DataFrame([{
            "Day": next_date.day,
            "Month": next_date.month,
            "Year": next_date.year,
            "DayOfWeek": next_date.dayofweek,
            "Lag_1": working.iloc[-1],
            "Lag_7": working.iloc[-7]
        }])

        prediction = float(model.predict(features)[0])
        prediction = max(0, prediction)

        dates.append(next_date)
        predictions.append(prediction)

        working.loc[next_date] = prediction

    forecast = pd.DataFrame({
        "Date": dates,
        "Predicted Sales": predictions
    })

    return forecast
