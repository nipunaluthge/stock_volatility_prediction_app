import os
import json
import joblib
import tensorflow as tf

from .feature_engineering import build_state_features_for_one_window, build_sequence_for_one_window

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

class ModelBundle:
    def __init__(self):
        self.lr = None
        self.rf = None
        self.gru = None
        self.seq_scaler = None
        self.state_feature_columns = None
        self.fusion_config = None

    @property
    def is_loaded(self):
        return all([
            self.lr is not None,
            self.rf is not None,
            self.gru is not None,
            self.seq_scaler is not None,
            self.state_feature_columns is not None,
            self.fusion_config is not None,
        ])

    def load(self):
        self.lr = joblib.load(os.path.join(MODEL_DIR, "linear_regression_model.pkl"))
        self.rf = joblib.load(os.path.join(MODEL_DIR, "random_forest_model.pkl"))
        self.gru = tf.keras.models.load_model(os.path.join(MODEL_DIR, "gru_model.keras"))
        self.seq_scaler = joblib.load(os.path.join(MODEL_DIR, "sequence_scaler.pkl"))
        self.state_feature_columns = joblib.load(os.path.join(MODEL_DIR, "state_feature_columns.pkl"))
        with open(os.path.join(MODEL_DIR, "fusion_config.json"), "r", encoding="utf-8") as f:
            self.fusion_config = json.load(f)

bundle = ModelBundle()

def predict_from_raw_window(book_df_window, trade_df_window=None):
    if not bundle.is_loaded:
        raise RuntimeError("Model bundle is not loaded")

    state_df = build_state_features_for_one_window(book_df_window, trade_df_window)
    for col in bundle.state_feature_columns:
        if col not in state_df.columns:
            state_df[col] = 0.0
    state_df = state_df[bundle.state_feature_columns]

    n_bins = int(bundle.fusion_config.get("n_sequence_bins", 10))
    bin_seconds = int(bundle.fusion_config.get("bin_seconds", 60))
    seq_array = build_sequence_for_one_window(book_df_window, trade_df_window, n_bins=n_bins, bin_seconds=bin_seconds)
    seq_array = seq_array.reshape(1, seq_array.shape[0], seq_array.shape[1])

    seq_2d = seq_array.reshape(-1, seq_array.shape[-1])
    seq_scaled = bundle.seq_scaler.transform(seq_2d).reshape(seq_array.shape)

    lr_pred = float(bundle.lr.predict(state_df)[0])
    rf_pred = float(bundle.rf.predict(state_df)[0])
    gru_pred = float(bundle.gru.predict(seq_scaled, verbose=0).flatten()[0])

    w_lr = float(bundle.fusion_config["best_w_lr"])
    w_rf = float(bundle.fusion_config["best_w_rf"])
    w_gru = float(bundle.fusion_config["best_w_gru"])

    point = w_lr * lr_pred + w_rf * rf_pred + w_gru * gru_pred

    q90 = float(bundle.fusion_config["q90"])
    q95 = float(bundle.fusion_config["q95"])

    lower_90 = max(point - q90, 0.0)
    upper_90 = point + q90
    lower_95 = max(point - q95, 0.0)
    upper_95 = point + q95

    return {
        "linear_regression_prediction": lr_pred,
        "random_forest_prediction": rf_pred,
        "gru_prediction": gru_pred,
        "late_fusion_prediction": point,
        "volatility_range_90": [lower_90, upper_90],
        "volatility_range_95": [lower_95, upper_95],
    }
