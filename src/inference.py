# src/inference.py
"""
INFERENCE MODULE

Responsibilities:
- Load the trained model from models/success_model.pkl
- Provide functions to:
    - preprocess RAW user input
    - run predictions

Used by:
    app/streamlit_app.py
"""

import os
import joblib
import pandas as pd

from .utils import ensure_directories
from .data_pipeline import preprocess_dataframe, FEATURE_COLUMNS

MODEL_PATH = os.path.join("models", "success_model.pkl")


def load_trained_model(model_path: str = MODEL_PATH):
    """
    Load the trained model from disk.
    """
    ensure_directories()

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            f"Did you run the training pipeline first?"
        )

    model = joblib.load(model_path)
    return model


def prepare_features_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Take RAW user inputs (feature_1, feature_2, feature_3),
    apply the SAME preprocessing used in data_pipeline, and
    return the final feature dataframe with FEATURE_COLUMNS.
    """
    processed_df = preprocess_dataframe(raw_df)
    features = processed_df[FEATURE_COLUMNS]
    return features


def predict_from_raw(model, raw_df: pd.DataFrame):
    """
    Full inference step:
    - raw_df has columns: feature_1, feature_2, feature_3
    - we preprocess it
    - we call model.predict on the final features
    """
    features = prepare_features_from_raw(raw_df)
    preds = model.predict(features)
    return preds
