from fastapi import FastAPI
from pydantic import BaseModel

from predict import predict_freight_rate


# ==========================================
# CREATE FASTAPI APP
# ==========================================

app = FastAPI(
    title="FreightAI Prediction API",
    description="API for intelligent freight-rate forecasting",
    version="1.0"
)


# ==========================================
# INPUT DATA MODEL
# ==========================================

class FreightInput(BaseModel):

    route: str
    vessel_type: str
    cargo_type: str
    cargo_quantity: float
    distance: float
    fuel_price: float
    port_congestion: str
    weather: str
    date: str


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "FreightAI API is running",
        "status": "success"
    }


# ==========================================
# PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(data: FreightInput):

    predicted_rate = predict_freight_rate(
        route=data.route,
        vessel_type=data.vessel_type,
        cargo_type=data.cargo_type,
        cargo_quantity=data.cargo_quantity,
        distance=data.distance,
        fuel_price=data.fuel_price,
        port_congestion=data.port_congestion,
        weather=data.weather,
        date=data.date
    )

    return {
        "predicted_freight_rate_usd_per_tonne": round(
            float(predicted_rate),
            2
        ),
        "model": "Gradient Boosting",
        "r2_score": 0.743
    }
