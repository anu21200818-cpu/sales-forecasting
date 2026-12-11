
import pandas as pd
import os

def load_data(file):
    """Load CSV or Excel sales data."""

    filename = file.name if hasattr(file, "name") else str(file)

    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file)
    elif filename.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(file)
    else:
        raise ValueError("Unsupported file format. Upload CSV or Excel.")

    df.columns = df.columns.astype(str).str.strip()

    return df


def clean_data(df, date_col, sales_col, frequency="D"):

    df = df.copy()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce")

    df = df.dropna(subset=[date_col, sales_col])

    df = df.sort_values(date_col)

    sales = df.set_index(date_col)[sales_col]

    sales = sales.resample(frequency).sum().fillna(0)

    sales.name = "Sales"

    return sales


def save_processed_data(data):

    os.makedirs("data/processed", exist_ok=True)

    data.to_csv("data/processed/cleaned_sales.csv")
