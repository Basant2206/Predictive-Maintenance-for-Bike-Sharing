# features construction
import numpy as np
from datetime import timedelta
import datetime
import random
import pandas as pd
from sklearn.model_selection import train_test_split    

# input data paths
bikes_path = 'data/bikes.csv'
rides_path = 'data/rides.csv'
maintenance_records_path = 'data/maintenance_records.csv'

# output data paths
train_path = 'data/train.csv'
test_path = 'data/test.csv'

def load_csv_data(bikes_path, rides_path, maintenance_records_path):
    """Load data from CSV files."""
    bikes = pd.read_csv(bikes_path)
    rides = pd.read_csv(rides_path)    
    maintenance_records = pd.read_csv(maintenance_records_path) 
    return bikes, rides, maintenance_records

def join_data(bikes, rides, maintenance_records):
    """Join bikes, rides, and maintenance records on bike_id."""
    # Inner join on 'bike_id'
    result = pd.merge(bikes, rides, on='bike_id', how='inner')
    df = pd.merge(result, maintenance_records, on='bike_id', how='inner')
    return df

def add_ride_date(df):
    """Add a simulated ride_date column."""

    dat= []
    for _ in range(df.shape[0]):
        
        dat.append(datetime.date.today() - datetime.timedelta(days=random.randint(0, 28)))


    df['ride_date']= dat
    return df

def last_10_rides_avg_vibration(df):
    """Compute average vibration over the last 10 rides for each bike."""
    # Sort by bike_id and ride_id descending
    df = df.sort_values(['bike_id', 'ride_id'], ascending=[True, False])
    # Compute rolling average of last 10 rides per bike
    df['avg_vibration_last_10_rides'] = (
        df.groupby('bike_id')['avg_vibration']
        .transform(lambda x: x.rolling(window=10, min_periods=1).mean())
    )
    return df

def total_km_since_last_maintenance(df):
    """Compute features total_km_since_last_maintenance."""
    # Sort by maintenance date and ride date
    df = df.sort_values(['bike_id', 'maintenance_date', 'ride_date'])

    # Forward fill maintenance date per bike
    df['last_maintenance_date'] = (
        df.groupby('bike_id')['maintenance_date']
        .fillna(method='ffill')
    )

    # Filter rides after last maintenance
    df['total_km_since_last_maintenance'] = (
        df.groupby(['bike_id', 'last_maintenance_date'])['distance']
        .transform('sum')
    )

    return df

def rides_in_rain_and_days_since_last_serviced(df):
    """Compute features num_rides_in_rain_last_30_days and days_since_last_serviced."""
    # Simulate rain data: For simplicity, let's assume a random assignment of rain occurrence
    # Simulate rain: 30% chance of rain per ride
    np.random.seed(42)
    df['rain'] = np.random.choice([0, 1], size=len(df), p=[0.7, 0.3])

    # Convert ride date to datetime if needed
    df['ride_date'] = pd.to_datetime(df['ride_date'], errors='coerce')  # Replace with actual ride date column

    # Filter last 30 days
    latest_date = df['ride_date'].max()
    cutoff = latest_date - timedelta(days=30)

    df['num_rides_in_rain_last_30_days'] = (
        df[(df['ride_date'] >= cutoff) & (df['rain'] == 1)]
        .groupby('bike_id')['rain']
        .transform('count')
    )

    df['num_rides_in_rain_last_30_days'] = df['num_rides_in_rain_last_30_days'].fillna(0)
    return df

def days_since_last_serviced(df):
    """Compute days_since_last_serviced feature."""
    # Convert dates to datetime
    df['last_serviced_date'] = pd.to_datetime(df['last_serviced_date'], errors='coerce')
    df['ride_date'] = pd.to_datetime(df['ride_date'], errors='coerce')  # Replace with actual ride date column

    df['days_since_last_serviced'] = (
        (df['ride_date'] - df['last_serviced_date']).dt.days
    )

    return df

# Create labels
def label_failure(row,failures):
    bike_failures = failures[failures['bike_id'] == row['bike_id']]
    future_window = row['ride_date'] + pd.Timedelta(days=15)
    return int(any((bike_failures['maintenance_date'] > row['ride_date']) &
                   (bike_failures['maintenance_date'] <= future_window)))


# feature construction
def feature_construction(bikes, rides, maintenance_records):
    df = join_data(bikes, rides, maintenance_records)
    df = add_ride_date(df)
    df = last_10_rides_avg_vibration(df)
    df = total_km_since_last_maintenance(df)
    df = rides_in_rain_and_days_since_last_serviced(df)
    df = days_since_last_serviced(df)
    return df    

def save_data(df, path):
    """Save DataFrame to CSV."""
    df.to_csv(path, index=False)

if __name__ == "__main__":
    bikes, rides, maintenance_records = load_csv_data(bikes_path, rides_path, maintenance_records_path)
    df = feature_construction(bikes, rides, maintenance_records)

    # Step 1: Convert dates
    df['ride_date'] = pd.to_datetime(df['ride_date'])
    df['maintenance_date'] = pd.to_datetime(df['maintenance_date'])
    # Step 2: Filter failure events
    failures = df[df['component_failed'].notna()][['bike_id', 'maintenance_date']].drop_duplicates()
    # Step 3: Create labels
    df['label'] = df.apply(lambda row: label_failure(row, failures), axis=1)
    df = df.drop(columns=['record_id', 'maintenance_date', 'ride_id','ride_date','last_serviced_date','last_maintenance_date'])
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    save_data(train, train_path)
    save_data(test, test_path)
    
    print(df.columns)
    print(df['label'].value_counts())
    