# bike_features construction for every day
import uuid
import random
import pandas as pd

# input data paths
bikes_path = 'data/bikes.csv'
rides_path = 'data/rides.csv'
maintenance_records_path = 'data/maintenance_records.csv'
# output data paths
output_path = 'data/bike_features.csv'

def load_csv_data(bikes_path, rides_path, maintenance_records_path):
    """Load data from CSV files."""
    bikes = pd.read_csv(bikes_path)
    rides = pd.read_csv(rides_path)    
    maintenance_records = pd.read_csv(maintenance_records_path) 
    return bikes, rides, maintenance_records

def bikes_status(bikes):
    """All features status to each bike."""
    
    bike_features =[]
    for bike_id in bikes['bike_id']:
        status = random.choice(["active","inactive"])
        ride_id = str(uuid.uuid4()) if status == 'active' else 0
        last_serviced_date = bikes[bikes['bike_id'] == bike_id]['last_serviced_date'].values[0]
        ride_duration = random.randint(5, 45) if status == 'active' else 0
        distance = round(random.uniform(1, 10), 2) if status == 'active' else 0
        avg_vibration = round(random.uniform(0.5, 2.0), 2) if status == 'active' else 0
        last_maintenance_date = maintenance_records[maintenance_records['bike_id'] == bike_id].sort_values('maintenance_date',ascending=False)['maintenance_date'].values[0] if bike_id in maintenance_records['bike_id'].values else 'not maintained yet'
        last_component_failed =  maintenance_records[maintenance_records['bike_id'] == bike_id].sort_values('maintenance_date',ascending=False)['component_failed'].values[0] if bike_id in maintenance_records['bike_id'].values else 'Not failed component'
        
        bike_features.append({
            "bike_id" : bike_id,
            "status" : status,
            "ride_id" : ride_id,
            "last_serviced_date" : last_serviced_date,
            "ride_duration" : ride_duration,
            "distance" : distance,
            "avg_vibration" : avg_vibration,
            "record_id" : str(uuid.uuid4()),
            "last_maintenance_date" : last_maintenance_date,
            "last_component_failed" : last_component_failed
            
            
        })

    bike_features = pd.DataFrame(bike_features)
    bike_features
    return bike_features


if __name__ == "__main__":
    bikes, rides, maintenance_records = load_csv_data(bikes_path, rides_path, maintenance_records_path)
    bike_features = bikes_status(bikes)
    bike_features.to_csv(output_path, index=False)
    print(bike_features.columns)
    print(bike_features.head())