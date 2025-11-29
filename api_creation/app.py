from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import pandas as pd
import requests
import os
import joblib
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
MAPBOX_ACCESS_TOKEN = os.getenv("MAPBOX_ACCESS_TOKEN")

# Initialize FastAPI app
app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check
@app.get("/")
def root():
    return {"message": "API is running"}

# Predictions from CSV
@app.get("/predictions")
def get_predictions():
    df = pd.read_csv("data/predicted_component.csv")
    sorted_df = df.sort_values(by="failure_probability", ascending=False)
    return sorted_df.to_dict(orient="records")

# Mapbox route planning
class BikeRouteRequest(BaseModel):
    bike_ids: List[str]
    locations: Dict[str, List[float]]  # {bike_id: [lon, lat]}

@app.post("/plan_route")
def plan_route(request: BikeRouteRequest):
    try:
        coordinates = [request.locations[bike_id] for bike_id in request.bike_ids]
        coord_str = ";".join([f"{lon},{lat}" for lon, lat in coordinates])
        url = f"https://api.mapbox.com/optimized-trips/v1/mapbox/driving/{coord_str}?access_token={MAPBOX_ACCESS_TOKEN}&geometries=geojson"

        response = requests.get(url)
        if response.status_code != 200:
            raise HTTPException(status_code=500, detail="Mapbox API error")

        data = response.json()
        if not data.get("trips") or len(data["trips"]) == 0:
            raise HTTPException(status_code=400, detail="No route returned from Mapbox")

        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Route planning failed: {str(e)}")

# Load ML model
model = joblib.load("model/bike_maintenance_model.pkl")

# Input schema for prediction
class PredictionInput(BaseModel):
    ride_duration: float
    distance: float
    avg_vibration: float
    component_failed: str
    avg_vibration_last_10_rides: float
    total_km_since_last_maintenance: float
    rain: int
    num_rides_in_rain_last_30_days: float
    days_since_last_serviced: float

# Prediction endpoint
@app.post("/predict")
def predict_failure(data: PredictionInput):
    try:
        # Convert input to DataFrame with correct column names
        input_dict = data.dict()
        df = pd.DataFrame([input_dict])

        # Predict using the model
        probability = model.predict_proba(df)[:,1] * 100
        print(model.predict_proba(df)[:,1], probability)


        # Convert numpy.float32 → Python float
        probability = float(probability)

        return {"failure_probability": round(probability, 2)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
