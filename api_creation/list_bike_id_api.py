from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import pandas as pd
import requests
import os
from dotenv import load_dotenv

load_dotenv()
MAPBOX_ACCESS_TOKEN = os.getenv("MAPBOX_ACCESS_TOKEN")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "API is running"}

@app.get("/predictions")
def get_predictions():
    df = pd.read_csv("data/predicted_component.csv")
    sorted_df = df.sort_values(by="failure_probability", ascending=False)
    return sorted_df.to_dict(orient="records")

class BikeRouteRequest(BaseModel):
    bike_ids: List[str]
    locations: Dict[str, List[float]]  # {bike_id: [lon, lat]}

@app.post("/plan_route")
def plan_route(request: BikeRouteRequest):
    print("Received:", request.dict())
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