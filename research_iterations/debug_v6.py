import pandas as pd
import numpy as np
import time

print("Loading data...")
train = pd.read_csv('train.csv', low_memory=False)
print("Data loaded.")

def preprocess_v6(df, train_ref=None):
    df = df.copy()
    print("Rounding Lat/Lon...")
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    
    print("Amenities...")
    df['amenity_raw'] = df['Mall_Within_1km'].fillna(0) + df['Hawker_Within_1km'].fillna(0)
    
    if train_ref is not None:
        print("Grouping train_ref...")
        if 'grid_id' not in train_ref.columns:
            train_ref['grid_id'] = train_ref['Latitude'].round(3).astype(str) + "_" + train_ref['Longitude'].round(3).astype(str)
        if 'amenity_raw' not in train_ref.columns:
            train_ref['amenity_raw'] = train_ref['Mall_Within_1km'].fillna(0) + train_ref['Hawker_Within_1km'].fillna(0)
            
        print("Calculating grid_amenity_map...")
        grid_amenity_map = train_ref.groupby('grid_id')['amenity_raw'].mean()
        print("Mapping grid_amenity_score...")
        df['grid_amenity_score'] = df['grid_id'].map(grid_amenity_map).fillna(df['amenity_raw'])
        
        print("Target Encoding...")
        m = 10
        global_mean = train_ref['resale_price'].mean()
        for col in ['town', 'flat_type', 'flat_model']:
            agg = train_ref.groupby(col)['resale_price'].agg(['count', 'mean'])
            smooth = (agg['count'] * agg['mean'] + m * global_mean) / (agg['count'] + m)
            df[f'{col}_smooth_enc'] = df[col].map(smooth).fillna(global_mean)

    print("Preprocessing done.")
    return df

start = time.time()
train_v6 = preprocess_v6(train, train)
print(f"Time taken: {time.time() - start:.2f}s")
