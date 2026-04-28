import numpy as np
import pandas as pd


def safe_div(a, b, eps=1e-12):
    return a / np.maximum(b, eps)


def realized_abs_variation(x):
    x = np.asarray(x, dtype=float)
    if len(x) <= 1:
        return 0.0
    return float(np.sum(np.abs(np.diff(x))))


def price_range(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return 0.0
    return float(np.max(x) - np.min(x))


def make_bin(seconds_in_bucket, n_bins=10, bin_seconds=60):
    b = (seconds_in_bucket // bin_seconds).astype(int)
    return np.clip(b, 0, n_bins - 1)


def add_book_derived(book_df: pd.DataFrame) -> pd.DataFrame:
    df = book_df.copy()
    df["mid_price1"] = (df["bid_price1"] + df["ask_price1"]) / 2.0
    df["spread1"] = df["ask_price1"] - df["bid_price1"]
    df["relative_spread1"] = safe_div(df["spread1"], df["mid_price1"])
    df["depth1"] = df["bid_size1"] + df["ask_size1"]
    df["depth_top2"] = df["bid_size1"] + df["ask_size1"] + df["bid_size2"] + df["ask_size2"]
    df["imbalance1"] = safe_div(df["bid_size1"] - df["ask_size1"], df["bid_size1"] + df["ask_size1"])
    df["wap1"] = safe_div(
        df["bid_price1"] * df["ask_size1"] + df["ask_price1"] * df["bid_size1"],
        df["bid_size1"] + df["ask_size1"]
    )
    return df
