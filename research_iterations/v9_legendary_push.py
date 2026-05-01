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
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

# Load Grab features (v2 if available)
if os.path.exists('grab_grid_times_v2.csv'):
    print("Using Grab V2 features (with traffic lights)...")
    grab_feats = pd.read_csv('grab_grid_times_v2.csv')
    has_v2 = True
else:
    print("Using Grab V1 features...")
    grab_feats = pd.read_csv('grab_grid_times.csv')
    has_v2 = False

def preprocess_v9(df, train_ref=None):
    df = df.copy()
    # Grid ID for merging
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    
    # Merge Grab features
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].mean())
    df['grab_distance'] = df['grab_distance'].fillna(df['grab_distance'].mean())
    
    if 'grab_traffic_lights' in df.columns:
        df['grab_traffic_lights'] = df['grab_traffic_lights'].fillna(df['grab_traffic_lights'].mean())
        # AI Heuristic: Commute Cost (Duration + 15s per traffic light)
        df['commute_cost'] = df['grab_duration'] + (df['grab_traffic_lights'] * 15)
    else:
        df['commute_cost'] = df['grab_duration'] # Fallback
    
    # Spatial Clustering (Higher resolution)
    coords = df[['Latitude', 'Longitude']]
    kmeans = KMeans(n_clusters=150, random_state=42, n_init=10)
    df['cluster_id'] = kmeans.fit_predict(coords)
    
    # Features from V7/V8
    df['is_transit_hub'] = ((df['mrt_interchange'] == 'Y') | (df['bus_interchange'] == 'Y')).astype(int)
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    
    # Feature Interactions
    df['area_storey_inter'] = df['floor_area_sqm'] * df['mid_storey']
    df['area_age_inter'] = df['floor_area_sqm'] * (df['Tranc_Year'] - df['year_completed'])
    
    # CBD Distance (Haversine)
    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    
    # Dropping high-cardinality strings
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("God Mode V9 Preprocessing...")
full_df = pd.concat([train, test], axis=0).reset_index(drop=True)
full_v9 = preprocess_v9(full_df)

# Target Encoding with KFold (The Pro Edge)
def target_encode(train_df, test_df, col, target='resale_price'):
    train_encoded = train_df.copy()
    test_encoded = test_df.copy()
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_encoded[f'{col}_target'] = 0
    
    for tr_idx, val_idx in kf.split(train_df):
        tr, val = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        mapping = tr.groupby(col)[target].mean()
        train_encoded.loc[val_idx, f'{col}_target'] = val[col].map(mapping)
    
    # Global mapping for test and missing in train
    global_map = train_df.groupby(col)[target].mean()
    test_encoded[f'{col}_target'] = test_df[col].map(global_map)
    
    # Fill NaNs with global mean
    global_mean = train_df[target].mean()
    train_encoded[f'{col}_target'] = train_encoded[f'{col}_target'].fillna(global_mean)
    test_encoded[f'{col}_target'] = test_encoded[f'{col}_target'].fillna(global_mean)
    
    return train_encoded, test_encoded

train_v9 = full_v9[:len(train)].copy()
test_v9 = full_v9[len(train):].copy()
train_v9['resale_price'] = train['resale_price'].values

# Apply target encoding to key columns
for col in ['town', 'flat_model', 'cluster_id']:
    train_v9, test_v9 = target_encode(train_v9, test_v9, col)

# Final categorical encoding for remaining
cat_cols = train_v9.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_v9[col], test_v9[col]]).astype(str))
    train_v9[col] = le.transform(train_v9[col].astype(str))
    test_v9[col] = le.transform(test_v9[col].astype(str))

# Log Transformation for target
y = np.log1p(train_v9['resale_price'])
X = train_v9.drop(columns=['resale_price', 'id'])
X_test = test_v9.drop(columns=['id'])

print(f"\nGod Mode V9 Ensemble (X: {X.shape})...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
lgb_test_preds = np.zeros(len(X_test))
xgb_test_preds = np.zeros(len(X_test))
cb_test_preds = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
    
    print(f"Fold {fold+1} training...")
    
    # LGBM (Lower learning rate, more trees)
    lgb = LGBMRegressor(n_estimators=5000, learning_rate=0.015, num_leaves=255, feature_fraction=0.7, random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr)
    lgb_test_preds += np.expm1(lgb.predict(X_test)) / 5
    
    # XGB
    xgb = XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=10, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    xgb.fit(X_tr, y_tr)
    xgb_test_preds += np.expm1(xgb.predict(X_test)) / 5
    
    # CatBoost
    cb = CatBoostRegressor(iterations=2000, learning_rate=0.02, depth=10, random_seed=42, verbose=0)
    cb.fit(X_tr, y_tr)
    cb_test_preds += np.expm1(cb.predict(X_test)) / 5

# Final Weighted Blend
final_preds = (0.4 * lgb_test_preds) + (0.3 * xgb_test_preds) + (0.3 * cb_test_preds)

submission = pd.DataFrame({'Id': test['id'], 'Predicted': final_preds})
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
except:
    pass

submission.to_csv('v9_legendary_final.csv', index=False)
print("\nV9 Legendary Push saved to v9_legendary_final.csv")
