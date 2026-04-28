from pydantic import BaseModel
from typing import List


class PredictionResult(BaseModel):
    linear_regression_prediction: float
    random_forest_prediction: float
    gru_prediction: float
    late_fusion_prediction: float
    volatility_range_90: List[float]
    volatility_range_95: List[float]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
