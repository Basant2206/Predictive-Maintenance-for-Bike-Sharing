import pandas as pd
import os
from features_construction import feature_construction, label_failure
from data_ingestion import get_tables
from sqlalchemy import create_engine
from dotenv import load_dotenv
import joblib
from typing import List

# Load environment and model
load_dotenv()
model_path = 'model/bike_maintenance_model.pkl'
model = joblib.load(model_path)
engine = create_engine(os.getenv("DATABASE_URL"))



def get_bike_ids_sorted_by_risk() -> List[str]:
    bikes, rides, maintenance_records = get_tables(engine)
    df = feature_construction(bikes, rides, maintenance_records)

    df['ride_date'] = pd.to_datetime(df['ride_date'])
    df['maintenance_date'] = pd.to_datetime(df['maintenance_date'])

    failures = df[df['component_failed'].notna()][['bike_id', 'maintenance_date']].drop_duplicates()
    df['label'] = df.apply(lambda row: label_failure(row, failures), axis=1)

    df = df.drop(columns=['record_id', 'maintenance_date', 'ride_id', 'ride_date', 'last_serviced_date', 'last_maintenance_date'])

    df['failure_probability'] = model.predict_proba(df.iloc[:, 2:-1])[:, 1]

    result = (
        df.loc[df.groupby('bike_id')['failure_probability'].idxmax()]
        [['bike_id', 'failure_probability']]
        .sort_values(by='failure_probability', ascending=False)
        .reset_index(drop=True)
    )

    return result['bike_id'].tolist()
ls = get_bike_ids_sorted_by_risk()



with open('data/list.txt', 'w') as f:
    for item in ls:
        f.write(f"{item}\n")

