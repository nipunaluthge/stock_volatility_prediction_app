# Intraday Volatility Forecasting Prototype

This zip contains the full prototype project structure for the final application.

## Stack
- Frontend: Streamlit
- Backend: FastAPI
- Reverse proxy: Nginx
- Containerization: Docker + Docker Compose
- Hosting target: AWS EC2

## What the app does
The user uploads:
- one order-book CSV for a single stock-window
- one trade CSV for a single stock-window

The backend:
1. validates input columns
2. builds the state-feature vector
3. builds the 10 x 8 sequence tensor
4. loads the saved Linear Regression, Random Forest, and GRU models
5. applies the late-fusion weights
6. returns:
   - Linear Regression prediction
   - Random Forest prediction
   - GRU prediction
   - late-fusion prediction
   - 90 percent volatility range
   - 95 percent volatility range

## Important
The actual trained model binaries are **not bundled** in this zip because they come from your own training environment.
Copy these files into `app/models/`:

- linear_regression_model.pkl
- random_forest_model.pkl
- gru_model.keras
- sequence_scaler.pkl
- state_feature_columns.pkl
- fusion_config.json

## Quick local run
### Backend
```bash
pip install -r requirements-backend.txt
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend
```bash
pip install -r requirements-frontend.txt
streamlit run app/frontend/streamlit_app.py
```

## Docker run
```bash
docker compose up --build
```

Then open:
- Frontend: http://localhost
- Backend docs: http://localhost/api/docs
