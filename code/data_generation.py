import random
import uuid
import datetime
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

load_dotenv()  # Loads variables from .env into environment
# create engine
engine = create_engine(os.getenv("DATABASE_URL"))

# Parameters for create data
NUM_BIKES = 300
NUM_RIDES = 10000
COMPONENTS = ["brakes", "tires", "chain", "gears"]

def historical_data():
    """Generate a random historical data."""
    
    # Data containers
    bikes = []
    rides = []
    maintenance_records = []

    # 1. Create bikes
    for i in range(NUM_BIKES):
        bikes.append({
            "bike_id": str(uuid.uuid4()),
            "status": "active",
            "last_serviced_date": datetime.date.today() - datetime.timedelta(days=random.randint(30, 80))
        })

    # 2. Create rides
    for _ in range(NUM_RIDES):
        bike = random.choice(bikes)
        bike_id = bike["bike_id"]

        # Normal ride
        ride_duration = random.randint(5, 45)  # minutes
        distance = round(random.uniform(1, 10), 2)  # km
        avg_vibration = round(random.uniform(0.5, 2.0), 2)

        # 10% chance of hard ride
        if random.random() < 0.1:
            ride_duration = random.randint(40, 120)
            distance = round(random.uniform(8, 30), 2)
            avg_vibration = round(random.uniform(2.5, 6.0), 2)

            # Create maintenance record ~1-2 weeks later
            maint_date = datetime.date.today() - datetime.timedelta(days=random.randint(7, 40))
            maintenance_records.append({
                "record_id": str(uuid.uuid4()),
                "bike_id": bike_id,
                "maintenance_date": maint_date,
                "component_failed": random.choice(COMPONENTS)
            })

        rides.append({
            "ride_id": str(uuid.uuid4()),
            "bike_id": bike_id,
            "ride_duration": ride_duration,
            "distance": distance,
            "avg_vibration": avg_vibration
        })

    # Convert to DataFrames for inspection
    bikes_df = pd.DataFrame(bikes)
    rides_df = pd.DataFrame(rides)
    maintenance_df = pd.DataFrame(maintenance_records)
    return bikes_df, rides_df, maintenance_df


def load_data_to_postgresql(bikes_df, rides_df, maintenance_df, engine):
    """Load data into PostgreSQL database."""
# Write DataFrame to PostgreSQL as a new table
    bikes_df.to_sql('bikes', engine, if_exists='replace', index=False)
    rides_df.to_sql('rides', engine, if_exists='replace', index=False)
    maintenance_df.to_sql('maintenance_records', engine, if_exists='replace', index=False)
    print("Data loaded into PostgreSQL successfully.")

if __name__ == "__main__":
    bikes_df, rides_df, maintenance_df = historical_data()
    load_data_to_postgresql(bikes_df, rides_df, maintenance_df, engine())