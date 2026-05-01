import pandas as pd
import numpy as np
import requests
import time
import json
import os

GRAB_API_KEY = "bm_1776994823_IGFXgtmqEvWqlVeSXSeRamph7NEpT0aH"
BASE_URL = "https://maps.grab.com/api/v1/maps/eta/v1/direction"
CBD_LOC = [103.8516, 1.2838]

def get_grab_telemetry(start_lon, start_lat, end_lon, end_lat):
    url = f"{BASE_URL}?profile=driving&overview=simplified&avoid=tolls&coordinates={start_lon},{start_lat}&coordinates={end_lon},{end_lat}"
    try:
        response = requests.get(url, headers={'Authorization': f'Bearer {GRAB_API_KEY}'}, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if 'routes' in data and len(data['routes']) > 0:
                route = data['routes'][0]
                return route['duration'], route['distance'], route.get('traffic_light', 0)
        return None, None, None
    except Exception as e:
        return None, None, None

# Load cache
cache_file = 'grab_grid_times_cache.json'
if os.path.exists(cache_file):
    with open(cache_file, 'r') as f:
        cache = json.load(f)
else:
    cache = {}

# Load unique grids
print("Loading data...")
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)
full = pd.concat([train[['Latitude', 'Longitude']], test[['Latitude', 'Longitude']]])
full['grid_id'] = full['Latitude'].round(3).astype(str) + "_" + full['Longitude'].round(3).astype(str)
grid_centers = full.groupby('grid_id')[['Latitude', 'Longitude']].mean().reset_index()

results = []
count = 0
for _, row in grid_centers.iterrows():
    gid = row['grid_id']
    # Check if we already have traffic_light in cache (cache entries were [dur, dist])
    if gid in cache and len(cache[gid]) == 3:
        results.append({'grid_id': gid, 'grab_duration': cache[gid][0], 'grab_distance': cache[gid][1], 'grab_traffic_lights': cache[gid][2]})
        continue
    
    # Fetch/Update
    dur, dist, tl = get_grab_telemetry(row['Longitude'], row['Latitude'], CBD_LOC[0], CBD_LOC[1])
    if dur is not None:
        cache[gid] = [dur, dist, tl]
        results.append({'grid_id': gid, 'grab_duration': dur, 'grab_distance': dist, 'grab_traffic_lights': tl})
        count += 1
    
    if count > 0 and count % 50 == 0:
        print(f"Updated {count}...")
        with open(cache_file, 'w') as f:
            json.dump(cache, f)
    
    time.sleep(0.05)

df_results = pd.DataFrame(results)
df_results.to_csv('grab_grid_times_v2.csv', index=False)
print("Saved grab_grid_times_v2.csv")
