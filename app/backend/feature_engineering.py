import numpy as np
import pandas as pd
from .utils import add_book_derived, realized_abs_variation, price_range, make_bin

SEQUENCE_FEATURES = [
    "wap1_mean",
    "spread1_mean",
    "imbalance1_mean",
    "depth1_mean",
    "price_mean",
    "size_mean",
    "order_count_mean",
    "trade_count",
]

def validate_book_columns(df: pd.DataFrame):
    required = {
        "seconds_in_bucket",
        "bid_price1", "ask_price1",
        "bid_price2", "ask_price2",
        "bid_size1", "ask_size1",
        "bid_size2", "ask_size2",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Book CSV missing required columns: {missing}")

def validate_trade_columns(df: pd.DataFrame):
    required = {"seconds_in_bucket", "price", "size", "order_count"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Trade CSV missing required columns: {missing}")

def build_state_features_for_one_window(book_df_window: pd.DataFrame, trade_df_window: pd.DataFrame | None):
    validate_book_columns(book_df_window)
    book_df = add_book_derived(book_df_window)

    state_dict = {
        "avg_spread1": float(book_df["spread1"].mean()),
        "avg_relative_spread1": float(book_df["relative_spread1"].mean()),
        "avg_depth1": float(book_df["depth1"].mean()),
        "avg_total_depth_top2": float(book_df["depth_top2"].mean()),
        "avg_imbalance1": float(book_df["imbalance1"].mean()),
        "std_spread1": float(book_df["spread1"].std() if len(book_df) > 1 else 0.0),
        "std_imbalance1": float(book_df["imbalance1"].std() if len(book_df) > 1 else 0.0),
        "wap1_mean": float(book_df["wap1"].mean()),
        "wap1_std": float(book_df["wap1"].std() if len(book_df) > 1 else 0.0),
        "wap1_range": float(price_range(book_df["wap1"].values)),
        "book_realized_abs_var": float(realized_abs_variation(book_df["wap1"].values)),
    }

    if trade_df_window is not None and len(trade_df_window) > 0:
        validate_trade_columns(trade_df_window)
        state_dict.update({
            "total_trade_volume": float(trade_df_window["size"].sum()),
            "avg_trade_size": float(trade_df_window["size"].mean()),
            "total_order_count": float(trade_df_window["order_count"].sum()),
            "avg_order_count": float(trade_df_window["order_count"].mean()),
            "trade_observations": float(trade_df_window["price"].count()),
            "trade_price_mean": float(trade_df_window["price"].mean()),
            "trade_price_std": float(trade_df_window["price"].std() if len(trade_df_window) > 1 else 0.0),
            "trade_price_range": float(price_range(trade_df_window["price"].values)),
            "trade_realized_abs_var": float(realized_abs_variation(trade_df_window["price"].values)),
        })
        state_dict["trade_intensity"] = float(state_dict["trade_observations"] / 600.0)
    else:
        state_dict.update({
            "total_trade_volume": 0.0,
            "avg_trade_size": 0.0,
            "total_order_count": 0.0,
            "avg_order_count": 0.0,
            "trade_observations": 0.0,
            "trade_price_mean": 0.0,
            "trade_price_std": 0.0,
            "trade_price_range": 0.0,
            "trade_realized_abs_var": 0.0,
            "trade_intensity": 0.0,
        })

    state_df = pd.DataFrame([state_dict]).fillna(0.0)
    return state_df

def build_sequence_for_one_window(book_df_window: pd.DataFrame, trade_df_window: pd.DataFrame | None, n_bins=10, bin_seconds=60):
    validate_book_columns(book_df_window)
    book_df = add_book_derived(book_df_window.copy())
    book_df["bin_id"] = make_bin(book_df["seconds_in_bucket"].values, n_bins, bin_seconds)

    book_bin = (
        book_df.groupby("bin_id")
        .agg(
            wap1_mean=("wap1", "mean"),
            spread1_mean=("spread1", "mean"),
            imbalance1_mean=("imbalance1", "mean"),
            depth1_mean=("depth1", "mean"),
        )
        .reset_index()
    )

    if trade_df_window is not None and len(trade_df_window) > 0:
        validate_trade_columns(trade_df_window)
        trade_df = trade_df_window.copy()
        trade_df["bin_id"] = make_bin(trade_df["seconds_in_bucket"].values, n_bins, bin_seconds)

        trade_bin = (
            trade_df.groupby("bin_id")
            .agg(
                price_mean=("price", "mean"),
                size_mean=("size", "mean"),
                order_count_mean=("order_count", "mean"),
                trade_count=("price", "count"),
            )
            .reset_index()
        )
    else:
        trade_bin = pd.DataFrame(columns=["bin_id", "price_mean", "size_mean", "order_count_mean", "trade_count"])

    seq_bin = pd.merge(book_bin, trade_bin, on="bin_id", how="outer")
    full_index = pd.DataFrame({"bin_id": np.arange(n_bins)})
    seq_bin = full_index.merge(seq_bin, on="bin_id", how="left").sort_values("bin_id").reset_index(drop=True)

    for col in SEQUENCE_FEATURES:
        if col not in seq_bin.columns:
            seq_bin[col] = 0.0
        seq_bin[col] = seq_bin[col].fillna(seq_bin[col].median() if seq_bin[col].notna().any() else 0.0)
        seq_bin[col] = seq_bin[col].fillna(0.0)

    return seq_bin[SEQUENCE_FEATURES].values.astype(float)
