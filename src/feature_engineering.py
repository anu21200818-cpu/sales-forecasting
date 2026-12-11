
def create_features(data):

    df = data.to_frame()

    df["day"] = df.index.day
    df["month"] = df.index.month
    df["year"] = df.index.year
    df["day_of_week"] = df.index.dayofweek
    df["quarter"] = df.index.quarter

    df["lag_1"] = df["Sales"].shift(1)
    df["lag_7"] = df["Sales"].shift(7)
    df["lag_14"] = df["Sales"].shift(14)

    df["rolling_mean_7"] = (
        df["Sales"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    df["rolling_mean_14"] = (
        df["Sales"]
        .shift(1)
        .rolling(14)
        .mean()
    )

    df = df.dropna()

    return df
