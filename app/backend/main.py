import io
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import HealthResponse
from .inference import bundle, predict_from_raw_window

app = FastAPI(title="Intraday Volatility Forecasting API", root_path="/api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    try:
        bundle.load()
    except Exception as e:
        print(f"Model load failed: {e}")

@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok", "models_loaded": bundle.is_loaded}

@app.post("/predict")
async def predict(
    book_file: UploadFile = File(...),
    trade_file: UploadFile | None = File(default=None),
):
    if not bundle.is_loaded:
        raise HTTPException(status_code=500, detail="Models are not loaded. Copy trained model files into app/models/")

    try:
        book_content = await book_file.read()
        book_df = pd.read_csv(io.BytesIO(book_content))

        trade_df = None
        if trade_file is not None:
            trade_content = await trade_file.read()
            if len(trade_content) > 0:
                trade_df = pd.read_csv(io.BytesIO(trade_content))

        result = predict_from_raw_window(book_df, trade_df)

        return {
            "status": "success",
            "input_summary": {
                "book_rows": int(len(book_df)),
                "trade_rows": int(len(trade_df)) if trade_df is not None else 0,
            },
            "predictions": result,
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
