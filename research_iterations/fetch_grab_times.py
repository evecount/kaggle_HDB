import pandas as pd
import numpy as np
import requests
import time
import json
import os

GRAB_API_KEY = "bm_1776994823_IGFXgtmqEvWqlVeSXSeRamph7NEpT0aH"
BASE_URL = "https://maps.grab.com/api/v1/maps/eta/v1/direction"
CBD_LOC = [103.8516, 1.2838] # Lon, Lat for Grab API

def get_grab_eta(start_lon, start_lat, end_lon, end_lat):
    params = {
        'profile': 'driving',
        'overview': 'simplified',
        'avoid': 'tolls'
    }
    url = f"{BASE_URL}?profile=driving&overview=simplified&avoid=tolls&coordinates={start_lon},{start_lat}&coordinates={end_lon},{end_lat}"
    try:
        response = requests.get(url, headers={'Authorization': f'Bearer {GRAB_API_KEY}'}, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if 'routes' in data and len(data['routes']) > 0:
                return data['routes'][0]['duration'], data['routes'][0]['distance']
        return None, None
    except Exception as e:
        return None, None

# Load unique grids
print("Loading data...")
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)
full = pd.concat([train[['Latitude', 'Longitude']], test[['Latitude', 'Longitude']]])
full['grid_id'] = full['Latitude'].round(3).astype(str) + "_" + full['Longitude'].round(3).astype(str)

grid_centers = full.groupby('grid_id')[['Latitude', 'Longitude']].mean().reset_index()
print(f"Total unique grids: {len(grid_centers)}")

# Cache results
cache_file = 'grab_grid_times_cache.json'
if os.path.exists(cache_file):
    with open(cache_file, 'r') as f:
        cache = json.load(f)
else:
    cache = {}

results = []
count = 0
for _, row in grid_centers.iterrows():
    gid = row['grid_id']
    if gid in cache:
        results.append({'grid_id': gid, 'grab_duration': cache[gid][0], 'grab_distance': cache[gid][1]})
        continue
    
    # Only fetch if not in cache (limit to 500 for demo/safety first if needed, but we go for all)
    dur, dist = get_grab_eta(row['Longitude'], row['Latitude'], CBD_LOC[0], CBD_LOC[1])
    if dur is not None:
        cache[gid] = [dur, dist]
        results.append({'grid_id': gid, 'grab_duration': dur, 'grab_distance': dist})
        
    count += 1
    if count % 50 == 0:
        print(f"Fetched {count}...")
        with open(cache_file, 'w') as f:
            json.dump(cache, f)
    
    # Respect potential rate limits
    time.sleep(0.05)

df_results = pd.DataFrame(results)
df_results.to_csv('grab_grid_times.csv', index=False)
print("Saved grab_grid_times.csv")
