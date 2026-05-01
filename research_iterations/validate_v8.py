import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import time

# 1. Load data
print("Loading data and Grab features...")
train = pd.read_csv('train.csv', low_memory=False)
grab_feats = pd.read_csv('grab_grid_times.csv')

def preprocess_v8(df):
    df = df.copy()
    # Grid ID for merging
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    
    # Merge Grab features
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].mean())
    df['grab_distance'] = df['grab_distance'].fillna(df['grab_distance'].mean())
    
    # K-Means Clustering
    coords = df[['Latitude', 'Longitude']]
    kmeans = KMeans(n_clusters=50, random_state=42, n_init=10)
    df['cluster_id'] = kmeans.fit_predict(coords)
    
    # Standard Features
    df['is_transit_hub'] = ((df['mrt_interchange'] == 'Y') | (df['bus_interchange'] == 'Y')).astype(int)
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    
    # Dropping high-cardinality strings
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Preprocessing...")
train_v8 = preprocess_v8(train)

# Final categorical encoding
cat_cols = train_v8.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    train_v8[col] = le.fit_transform(train_v8[col].astype(str))

X = train_v8.drop(columns=['resale_price', 'id'])
y = train_v8['resale_price']

kf = KFold(n_splits=5, shuffle=True, random_state=42)
train_idx, val_idx = next(kf.split(X, y))
X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

print(f"\nValidating V8 Ensemble...")

# LGBM
lgb = LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=127, random_state=42, n_jobs=-1, verbose=-1)
lgb.fit(X_tr, y_tr)
lgb_preds = lgb.predict(X_va)

# XGB
xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=9, random_state=42, n_jobs=-1)
xgb.fit(X_tr, y_tr)
xgb_preds = xgb.predict(X_va)

# CatBoost
cb = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=9, random_seed=42, verbose=0)
cb.fit(X_tr, y_tr)
cb_preds = cb.predict(X_va)

ensemble_preds = (0.4 * lgb_preds) + (0.3 * xgb_preds) + (0.3 * cb_preds)
rmse = np.sqrt(mean_squared_error(y_va, ensemble_preds))
print(f"V8 VALIDATION RMSE: {rmse}")
