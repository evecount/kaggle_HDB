import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import os
import time

# 1. Load data
print("Loading data...")
train = pd.read_csv('data/train.csv' if os.path.exists('data/train.csv') else 'train.csv', low_memory=False)
test = pd.read_csv('data/test.csv' if os.path.exists('data/test.csv') else 'test.csv', low_memory=False)

# Load Grab features
grab_path = 'data/grab_grid_times_v2.csv' if os.path.exists('data/grab_grid_times_v2.csv') else \
            ('data/grab_grid_times.csv' if os.path.exists('data/grab_grid_times.csv') else \
            ('grab_grid_times_v2.csv' if os.path.exists('grab_grid_times_v2.csv') else 'grab_grid_times.csv'))
grab_feats = pd.read_csv(grab_path)

def preprocess_v12(df):
    df = df.copy()
    # Grid ID
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    
    # Merge Grab features
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].mean())
    if 'grab_traffic_lights' in df.columns:
        df['grab_traffic_lights'] = df['grab_traffic_lights'].fillna(df['grab_traffic_lights'].mean())
        # AI Heuristic: Commute Cost
        df['commute_cost'] = df['grab_duration'] + (df['grab_traffic_lights'] * 15)
    else:
        df['commute_cost'] = df['grab_duration']
    
    # --- ACCESSIBILITY FEATURES (Research-Backed) ---
    # Travel Time to CBD (Grab duration is driving time to Raffles Place area)
    df['time_to_cbd'] = df['grab_duration'] / 60.0 # minutes
    
    # Walking Time to MRT (assuming 80m/min walking speed)
    df['mrt_walk_time'] = df['mrt_nearest_distance'] / 80.0
    
    # MOP & Lease Decay
    df['lease_age'] = df['Tranc_Year'] - df['lease_commence_date']
    df['rem_lease'] = 99 - df['lease_age']
    df['is_fresh_mop'] = ((df['lease_age'] >= 5) & (df['lease_age'] <= 8)).astype(int)
    
    # Scarcity Premiums
    mature_estates = ['QUEENSTOWN', 'TOA PAYOH', 'BUKIT MERAH', 'BISHAN', 'MARINE PARADE', 
                      'BUKIT TIMAH', 'GEYLANG', 'KALLANG/WHAMPOA', 'CENTRAL AREA', 'CLEMENTI']
    df['is_mature'] = df['town'].str.upper().isin(mature_estates).astype(int)
    
    luxury_models = ['DBSS', 'Terrace', 'Adjoined flat', 'Type S1', 'Type S2', 'Premium Maisonette']
    df['is_luxury_model'] = df['flat_model'].isin(luxury_models).astype(int)
    
    # Clustering (200 clusters)
    coords = df[['Latitude', 'Longitude']]
    kmeans = KMeans(n_clusters=200, random_state=42, n_init=10)
    df['cluster_id'] = kmeans.fit_predict(coords)
    
    # CBD Distance (Haversine)
    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    
    # Drop high-cardinality noise
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'postal', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("V12 Access Push Preprocessing...")
full_df = pd.concat([train, test], axis=0).reset_index(drop=True)
full_v12 = preprocess_v12(full_df)

# Target Encoding with Street Name
def target_encode_v12(train_df, test_df, col, target='resale_price'):
    train_encoded = train_df.copy()
    test_encoded = test_df.copy()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_encoded[f'{col}_target'] = np.zeros(len(train_df), dtype=np.float64)
    for tr_idx, val_idx in kf.split(train_df):
        tr, val = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        mapping = tr.groupby(col)[target].mean()
        train_encoded.iloc[val_idx, train_encoded.columns.get_loc(f'{col}_target')] = val[col].map(mapping)
    global_map = train_df.groupby(col)[target].mean()
    test_encoded[f'{col}_target'] = test_df[col].map(global_map)
    global_mean = train_df[target].mean()
    train_encoded[f'{col}_target'] = train_encoded[f'{col}_target'].fillna(global_mean)
    test_encoded[f'{col}_target'] = test_encoded[f'{col}_target'].fillna(global_mean)
    return train_encoded, test_encoded

train_v12 = full_v12[:len(train)].copy()
test_v12 = full_v12[len(train):].copy()
train_v12['resale_price'] = train['resale_price'].values

print("Target Encoding high-cardinality features...")
for col in ['town', 'flat_model', 'cluster_id', 'street_name', 'planning_area']:
    train_v12, test_v12 = target_encode_v12(train_v12, test_v12, col)

# Final categorical encoding
cat_cols = train_v12.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_v12[col], test_v12[col]]).astype(str))
    train_v12[col] = le.transform(train_v12[col].astype(str))
    test_v12[col] = le.transform(test_v12[col].astype(str))

# Log Transformation
y = np.log1p(train_v12['resale_price'])
X = train_v12.drop(columns=['resale_price', 'id'])
# FIX: Drop resale_price from X_test to match X shape
X_test = test_v12.drop(columns=['resale_price', 'id'])

# Ensure column order is identical
X_test = X_test[X.columns]

print(f"\nV12 Access Push Ensemble (X: {X.shape}, X_test: {X_test.shape})...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
lgb_test_preds = np.zeros(len(X_test))
xgb_test_preds = np.zeros(len(X_test))
cb_test_preds = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
    
    print(f"Fold {fold+1} training...")
    lgb = LGBMRegressor(n_estimators=4000, learning_rate=0.015, num_leaves=255, random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr)
    lgb_test_preds += np.expm1(lgb.predict(X_test)) / 5
    
    xgb = XGBRegressor(n_estimators=1500, learning_rate=0.02, max_depth=10, random_state=42, n_jobs=-1)
    xgb.fit(X_tr, y_tr)
    xgb_test_preds += np.expm1(xgb.predict(X_test)) / 5
    
    cb = CatBoostRegressor(iterations=1500, learning_rate=0.02, depth=10, random_seed=42, verbose=0)
    cb.fit(X_tr, y_tr)
    cb_test_preds += np.expm1(cb.predict(X_test)) / 5

final_preds = (0.4 * lgb_test_preds) + (0.3 * xgb_test_preds) + (0.3 * cb_test_preds)
submission = pd.DataFrame({'Id': test['id'], 'Predicted': final_preds})
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
except:
    pass
submission.to_csv('v12_access_push.csv', index=False)
print("\nV12 Access Push saved to v12_access_push.csv")
