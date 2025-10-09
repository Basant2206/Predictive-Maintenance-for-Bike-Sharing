import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

load_dotenv()  # Loads variables from .env into environment
# create engine
engine = create_engine(os.getenv("DATABASE_URL"))

os.makedirs("data", exist_ok=True)
# opuput path
bikes_path = 'data/bikes.csv'
rides_path = 'data/rides.csv'
maintenance_path = 'data/maintenance_records.csv'


def get_tables(engine):
    """Fetch all tables from the PostgreSQL database and return them as pandas DataFrames."""
    # fetching tables
    bikes = pd.read_sql("SELECT * FROM bikes", engine)
    rides = pd.read_sql("SELECT * FROM rides", engine)
    maintenance_records = pd.read_sql("SELECT * FROM maintenance_records", engine)
    return bikes, rides, maintenance_records

def save_to_csv(bikes, rides, maintenance_records,bikes_path,rides_path,maintenance_path):
    """Save the DataFrames to CSV files."""

    bikes.to_csv(bikes_path, index=False)
    rides.to_csv(rides_path, index=False)
    maintenance_records.to_csv(maintenance_path, index=False)


if __name__ == "__main__":
    bikes, rides, maintenance_records = get_tables(engine)
    save_to_csv(bikes, rides, maintenance_records,bikes_path,rides_path,maintenance_path)
    
    print(f"Saved bikes to {bikes_path}")
    print(f"Saved rides to {rides_path}")
    print(f"Saved maintenance records to {maintenance_path}")
