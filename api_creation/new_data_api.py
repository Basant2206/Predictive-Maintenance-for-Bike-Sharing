from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, String, Float, Integer
from sqlalchemy.orm import sessionmaker, declarative_base, Session
import uuid
from dotenv import load_dotenv
import os

load_dotenv()  # Loads variables from .env into environment
# create engine
engine = create_engine(os.getenv("DATABASE_URL"))


SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# --- Models ---
class Ride(Base):
    __tablename__ = "rides"
    ride_id = Column(String, primary_key=True, index=True)
    bike_id = Column(String)
    ride_duration = Column(Integer)
    distance = Column(Float)
    avg_vibration = Column(Float)

class Bike(Base):
    __tablename__ = "bikes"
    bike_id = Column(String, primary_key=True, index=True)

# --- Pydantic Schema ---
class RideCreate(BaseModel):
    bike_id: str
    ride_duration: int
    distance: float
    avg_vibration: float

# --- FastAPI App ---
app = FastAPI()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/rides")
def create_ride(ride: RideCreate, db: Session = Depends(get_db)):
    # Check if bike_id exists
    bike_exists = db.query(Bike).filter(Bike.bike_id == ride.bike_id).first()
    if not bike_exists:
        raise HTTPException(status_code=400, detail="Bike ID does not exist")

    # Insert ride
    new_ride = Ride(
        ride_id=str(uuid.uuid4()),
        bike_id=ride.bike_id,
        ride_duration=ride.ride_duration,
        distance=ride.distance,
        avg_vibration=ride.avg_vibration
    )
    db.add(new_ride)
    db.commit()
    db.refresh(new_ride)
    return {"message": "Ride added", "ride_id": new_ride.ride_id}
