
import os
import pickle
import warnings
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 2. FOLDER CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"

for folder in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, GRAPH_DIR]:
    if folder.exists() and not folder.is_dir():
        st.error(
            f"'{folder}' exists as a file. "
            "Rename or remove that file before continuing."
        )
        st.stop()

    folder.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "sales_model.pkl"

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

h1 {
    color: #243b55;
}

h2, h3 {
    color: #34495e;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

.stButton button {
    border-radius: 8px;
    background-color: #243b55;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. DATA LOADING
# ==========================================

@st.cache_data
def load_data(file):
    return pd.read_excel(file)


def detect_columns(df):

    date_candidates = [
        "date", "order date", "sales date",
        "invoice date", "datetime"
    ]

    sales_candidates = [
        "sales", "revenue", "amount",
        "total sales", "profit", "quantity"
    ]

    date_col = None
    sales_col = None

    for col in df.columns:
        if str(col).strip().lower() in date_candidates:
            date_col = col
            break

    for col in df.columns:
        if str(col).strip().lower() in sales_candidates:
            sales_col = col
            break

    return date_col, sales_col


def clean_data(df, date_col, sales_col):

    df = df.copy()

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    df[sales_col] = pd.to_numeric(
        df[sales_col],
        errors="coerce"
    )

    df = df.dropna(subset=[date_col, sales_col])

    df = df.sort_values(date_col)

    df = df.drop_duplicates()

    df = df[df[sales_col] >= 0]

    return df


# ==========================================
# 5. EXPLORATORY DATA ANALYSIS
# ==========================================

def get_sales_summary(df, sales_col):

    return {
        "Total Sales": df[sales_col].sum(),
        "Average Sales": df[sales_col].mean(),
        "Maximum Sales": df[sales_col].max(),
        "Minimum Sales": df[sales_col].min(),
        "Total Records": len(df)
    }


def monthly_sales(df, date_col, sales_col):

    monthly = df.copy()

    monthly["Month"] = (
        monthly[date_col].dt.to_period("M").dt.to_timestamp()
    )

    return monthly.groupby("Month")[sales_col].sum().reset_index()


def yearly_sales(df, date_col, sales_col):

    yearly = df.copy()

    yearly["Year"] = yearly[date_col].dt.year

    return yearly.groupby("Year")[sales_col].sum().reset_index()


def get_trend(monthly):

    if len(monthly) < 2:
        return "Not enough data"

    first = monthly.iloc[0, 1]
    last = monthly.iloc[-1, 1]

    if last > first:
        return "Increasing"

    elif last < first:
        return "Decreasing"

    return "Stable"


# ==========================================
# 6. FEATURE ENGINEERING
# ==========================================

def create_features(data):

    data = data.copy()

    data["Year"] = data["Month"].dt.year
    data["Month_Number"] = data["Month"].dt.month
    data["Quarter"] = data["Month"].dt.quarter

    data["Time_Index"] = np.arange(len(data))

    data["Lag_1"] = data["Sales"].shift(1)
    data["Lag_2"] = data["Sales"].shift(2)
    data["Lag_3"] = data["Sales"].shift(3)

    return data.dropna().reset_index(drop=True)


# ==========================================
# 7. MODEL TRAINING
# ==========================================

def train_model(feature_data):

    features = [
        "Year",
        "Month_Number",
        "Quarter",
        "Time_Index",
        "Lag_1",
        "Lag_2",
        "Lag_3"
    ]

    X = feature_data[features]
    y = feature_data["Sales"]

    if len(X) < 3:
        raise ValueError(
            "Not enough historical data to train the model."
        )

    split = max(1, int(len(X) * 0.8))

    if split >= len(X):
        split = len(X) - 1

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2 Score": r2_score(y_test, predictions)
    }

    return model, metrics, features


# ==========================================
# 8. FUTURE FORECASTING
# ==========================================

def forecast_future(model, monthly, features, periods):

    history = monthly["Sales"].tolist()

    last_date = monthly["Month"].iloc[-1]

    forecast_results = []

    for i in range(1, periods + 1):

        next_date = last_date + pd.DateOffset(months=i)

        lag_1 = history[-1]
        lag_2 = history[-2]
        lag_3 = history[-3]

        row = pd.DataFrame([{
            "Year": next_date.year,
            "Month_Number": next_date.month,
            "Quarter": next_date.quarter,
            "Time_Index": len(history),
            "Lag_1": lag_1,
            "Lag_2": lag_2,
            "Lag_3": lag_3
        }])

        prediction = max(
            0,
            float(model.predict(row[features])[0])
        )

        history.append(prediction)

        forecast_results.append({
            "Month": next_date,
            "Forecasted Sales": prediction
        })

    return pd.DataFrame(forecast_results)


# ==========================================
# 9. SIDEBAR
# ==========================================

st.sidebar.title("📊 Sales Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Analysis",
        "Sales Visualization",
        "Model Training",
        "Future Forecasting"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Sales Forecasting System\n\n"
    "Python | Streamlit | Machine Learning"
)

# ==========================================
# 10. DATASET INPUT
# ==========================================

st.sidebar.subheader("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Excel or CSV file",
    type=["xls", "xlsx", "csv"]
)

default_file = DATA_DIR / "sales_data.xls"

if uploaded_file is not None:

    try:
        if uploaded_file.name.endswith(".csv"):
            raw_data = pd.read_csv(uploaded_file)
        else:
            raw_data = pd.read_excel(uploaded_file)

    except Exception as e:
        st.error(f"Unable to read dataset: {e}")
        st.stop()

elif default_file.exists():

    try:
        raw_data = load_data(default_file)

    except Exception as e:
        st.error(f"Unable to read sales_data.xls: {e}")
        st.stop()

else:

    st.title("📊 Sales Forecasting Dashboard")

    st.warning(
        "Please upload your sales dataset using the sidebar "
        "or place sales_data.xls inside the data folder."
    )

    st.stop()


# ==========================================
# 11. DATA PREPROCESSING
# ==========================================

date_col, sales_col = detect_columns(raw_data)

st.sidebar.markdown("---")
st.sidebar.subheader("Column Selection")

date_options = list(raw_data.columns)

selected_date = st.sidebar.selectbox(
    "Select Date Column",
    date_options,
    index=date_options.index(date_col)
    if date_col in date_options else 0
)

sales_options = list(raw_data.select_dtypes(
    include=np.number
).columns)

if not sales_options:

    st.error("No numeric columns found in your dataset.")
    st.stop()

selected_sales = st.sidebar.selectbox(
    "Select Sales Column",
    sales_options,
    index=sales_options.index(sales_col)
    if sales_col in sales_options else 0
)

data = clean_data(
    raw_data,
    selected_date,
    selected_sales
)

data = data.rename(columns={
    selected_date: "Date",
    selected_sales: "Sales"
})

if data.empty:
    st.error("No valid sales records found.")
    st.stop()

# ==========================================
# 12. MONTHLY DATA
# ==========================================

monthly = (
    data.set_index("Date")["Sales"]
    .resample("MS")
    .sum()
    .reset_index()
)

monthly.columns = ["Month", "Sales"]

if len(monthly) < 6:

    st.warning(
        "At least 6 months of historical data is recommended "
        "for this forecasting model."
    )


# ==========================================
# 13. HOME PAGE
# ==========================================

if page == "Home":

    st.title("📊 Sales Forecasting Dashboard")

    st.write(
        "Analyze historical sales performance and predict "
        "future sales using Machine Learning."
    )

    summary = get_sales_summary(data, "Sales")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Sales",
        f"{summary['Total Sales']:,.2f}"
    )

    c2.metric(
        "Average Sales",
        f"{summary['Average Sales']:,.2f}"
    )

    c3.metric(
        "Maximum Sales",
        f"{summary['Maximum Sales']:,.2f}"
    )

    c4.metric(
        "Total Records",
        f"{summary['Total Records']:,}"
    )

    st.markdown("---")

    st.subheader("Historical Sales Trend")

    fig = px.line(
        monthly,
        x="Month",
        y="Sales",
        markers=True,
        title="Monthly Sales Performance"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(20),
        use_container_width=True
    )


# ==========================================
# 14. DATASET ANALYSIS
# ==========================================

elif page == "Dataset Analysis":

    st.title("📁 Dataset Analysis")

    st.subheader("Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", len(data))
    c2.metric("Columns", len(data.columns))
    c3.metric("Missing Values", int(data.isnull().sum().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(data, use_container_width=True)

    st.subheader("Statistical Description")

    st.dataframe(
        data.describe(),
        use_container_width=True
    )

    st.subheader("Missing Values")

    missing = data.isnull().sum().reset_index()

    missing.columns = ["Column", "Missing Values"]

    st.dataframe(missing, use_container_width=True)

    st.subheader("Monthly Sales Summary")

    st.dataframe(
        monthly,
        use_container_width=True
    )

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Cleaned Dataset",
        csv,
        "cleaned_sales_data.csv",
        "text/csv"
    )


# ==========================================
# 15. SALES VISUALIZATION
# ==========================================

elif page == "Sales Visualization":

    st.title("📈 Sales Visualization")

    st.subheader("Monthly Sales")

    fig1 = px.bar(
        monthly,
        x="Month",
        y="Sales",
        title="Monthly Sales Analysis",
        color="Sales"
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Yearly Sales")

    yearly = (
        data.groupby(data["Date"].dt.year)["Sales"]
        .sum()
        .reset_index()
    )

    yearly.columns = ["Year", "Sales"]

    fig2 = px.bar(
        yearly,
        x="Year",
        y="Sales",
        title="Yearly Sales Analysis"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Sales Distribution")

    fig3 = px.histogram(
        data,
        x="Sales",
        nbins=30,
        title="Sales Distribution"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Sales Trend")

    trend = get_trend(monthly)

    st.info(f"Overall Sales Trend: {trend}")


# ==========================================
# 16. MODEL TRAINING
# ==========================================

elif page == "Model Training":

    st.title("🤖 Machine Learning Model Training")

    st.write(
        "Train a Random Forest Regression model using "
        "historical monthly sales data."
    )

    feature_data = monthly.rename(
        columns={"Sales": "Sales"}
    )

    feature_data = create_features(feature_data)

    st.subheader("Feature Engineering")

    st.dataframe(
        feature_data,
        use_container_width=True
    )

    if st.button("Train Forecasting Model"):

        try:

            model, metrics, features = train_model(feature_data)

            model_data = {
                "model": model,
                "features": features
            }

            with open(MODEL_PATH, "wb") as file:
                pickle.dump(model_data, file)

            st.session_state["model"] = model
            st.session_state["features"] = features
            st.session_state["metrics"] = metrics

            st.success("Model trained successfully!")

            st.subheader("Model Performance")

            c1, c2, c3 = st.columns(3)

            c1.metric("MAE", f"{metrics['MAE']:,.2f}")
            c2.metric("RMSE", f"{metrics['RMSE']:,.2f}")
            c3.metric("R² Score", f"{metrics['R2 Score']:.4f}")

        except Exception as e:

            st.error(f"Model training failed: {e}")

    if "metrics" in st.session_state:

        st.subheader("Training Results")

        st.json(st.session_state["metrics"])


# ==========================================
# 17. FUTURE FORECASTING
# ==========================================

elif page == "Future Forecasting":

    st.title("🔮 Future Sales Forecasting")

    st.write(
        "Predict upcoming monthly sales using the trained "
        "Random Forest model."
    )

    periods = st.slider(
        "Select Forecast Period (Months)",
        min_value=1,
        max_value=24,
        value=6
    )

    model = st.session_state.get("model")
    features = st.session_state.get("features")

    if model is None and MODEL_PATH.exists():

        try:

            with open(MODEL_PATH, "rb") as file:
                saved_model = pickle.load(file)

            model = saved_model["model"]
            features = saved_model["features"]

        except Exception:
            model = None

    if st.button("Generate Sales Forecast"):

        if model is None:

            st.warning(
                "Please train the model first in the "
                "Model Training section."
            )

        elif len(monthly) < 3:

            st.error(
                "At least 3 months of historical data is "
                "required for forecasting."
            )

        else:

            try:

                forecast = forecast_future(
                    model,
                    monthly,
                    features,
                    periods
                )

                st.success("Forecast generated successfully!")

                st.subheader("Forecast Results")

                st.dataframe(
                    forecast,
                    use_container_width=True
                )

                st.subheader("Historical vs Forecasted Sales")

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=monthly["Month"],
                        y=monthly["Sales"],
                        mode="lines+markers",
                        name="Historical Sales"
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=forecast["Month"],
                        y=forecast["Forecasted Sales"],
                        mode="lines+markers",
                        name="Forecasted Sales",
                        line=dict(dash="dash")
                    )
                )

                fig.update_layout(
                    title="Future Sales Prediction",
                    xaxis_title="Month",
                    yaxis_title="Sales",
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                total_forecast = forecast[
                    "Forecasted Sales"
                ].sum()

                st.metric(
                    "Total Forecasted Sales",
                    f"{total_forecast:,.2f}"
                )

                csv = forecast.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Forecast Report",
                    csv,
                    "sales_forecast.csv",
                    "text/csv"
                )

                fig.write_html(
                    str(GRAPH_DIR / "sales_forecast.html")
                )

            except Exception as e:

                st.error(f"Forecasting failed: {e}")


# ==========================================
# 18. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<center>Sales Forecasting System | "
    "Python • Streamlit • Machine Learning</center>",
    unsafe_allow_html=True
)
