import os
import requests
import streamlit as st
import pandas as pd

API_BASE_URL = os.environ.get("API_BASE_URL", "http://backend:8000/api")

st.set_page_config(page_title="Intraday Volatility Forecasting", layout="wide")
st.title("Intraday Volatility Forecasting Prototype")
st.write(
    "Upload one order-book CSV and one trade CSV for a single stock-window. "
    "The app returns the final late-fusion volatility prediction and forecast ranges."
)

with st.expander("Expected input columns", expanded=False):
    st.markdown(
        '''
**Order-book CSV**
- seconds_in_bucket
- bid_price1
- ask_price1
- bid_price2
- ask_price2
- bid_size1
- ask_size1
- bid_size2
- ask_size2

**Trade CSV**
- seconds_in_bucket
- price
- size
- order_count
'''
    )

book_file = st.file_uploader("Upload order-book CSV", type=["csv"])
trade_file = st.file_uploader("Upload trade CSV", type=["csv"])

col1, col2 = st.columns(2)
with col1:
    if st.button("Health check"):
        try:
            r = requests.get(f"{API_BASE_URL}/health", timeout=20)
            st.json(r.json())
        except Exception as e:
            st.error(f"Health check failed: {e}")

with col2:
    predict_clicked = st.button("Predict")

if predict_clicked:
    if book_file is None:
        st.error("Please upload the order-book CSV.")
    else:
        files = {
            "book_file": (book_file.name, book_file.getvalue(), "text/csv"),
        }
        if trade_file is not None:
            files["trade_file"] = (trade_file.name, trade_file.getvalue(), "text/csv")

        try:
            with st.spinner("Running inference..."):
                r = requests.post(f"{API_BASE_URL}/predict", files=files, timeout=120)

            if r.status_code != 200:
                try:
                    st.error(r.json().get("detail", "Prediction failed"))
                except Exception:
                    st.error(f"Prediction failed with status {r.status_code}")
            else:
                data = r.json()
                preds = data["predictions"]

                st.success("Prediction complete")

                c1, c2, c3 = st.columns(3)
                c1.metric("Late-fusion volatility", f"{preds['late_fusion_prediction']:.6f}")
                c2.metric("90% range", f"{preds['volatility_range_90'][0]:.6f} to {preds['volatility_range_90'][1]:.6f}")
                c3.metric("95% range", f"{preds['volatility_range_95'][0]:.6f} to {preds['volatility_range_95'][1]:.6f}")

                st.subheader("Component predictions")
                st.write({
                    "Linear Regression": preds["linear_regression_prediction"],
                    "Random Forest": preds["random_forest_prediction"],
                    "GRU": preds["gru_prediction"],
                    "Late Fusion": preds["late_fusion_prediction"],
                })

                range_df = pd.DataFrame({
                    "metric": ["lower_90", "point", "upper_90", "lower_95", "upper_95"],
                    "value": [
                        preds["volatility_range_90"][0],
                        preds["late_fusion_prediction"],
                        preds["volatility_range_90"][1],
                        preds["volatility_range_95"][0],
                        preds["volatility_range_95"][1],
                    ]
                })
                st.subheader("Forecast summary")
                st.dataframe(range_df, use_container_width=True)

                st.subheader("Full response")
                st.json(data)

        except Exception as e:
            st.error(f"Request failed: {e}")
