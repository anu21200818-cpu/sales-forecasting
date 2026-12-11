
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def get_sales_summary(data):
    sales = pd.Series(data).dropna()

    return {
        "Total Sales": sales.sum(),
        "Average Sales": sales.mean(),
        "Maximum Sales": sales.max(),
        "Minimum Sales": sales.min(),
        "Total Records": len(sales)
    }


def get_trend(data):
    return data.rolling(window=7, min_periods=1).mean()


def monthly_sales(data):
    return data.resample("ME").sum()


def plot_sales_trend(data):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(data.index, data.values)
    ax.set_title("Sales Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.grid(True)
    plt.tight_layout()
    return fig


def plot_sales_distribution(data):
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(data, kde=True, ax=ax)
    ax.set_title("Sales Distribution")
    plt.tight_layout()
    return fig


def plot_monthly_sales(data):
    monthly = monthly_sales(data)
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly.plot(kind="bar", ax=ax)
    ax.set_title("Monthly Sales")
    plt.tight_layout()
    return fig
