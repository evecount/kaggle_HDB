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
test = pd.read_csv('test.csv', low_memory=False)
grab_feats = pd.read_csv('grab_grid_times.csv')
v7_preds = pd.read_csv('v7_elite_ensemble.csv') # Pseudo-labels

def preprocess_v8(df):
    df = df.copy()
    # Grid ID for merging
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    
    # Merge Grab features
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].mean())
    df['grab_distance'] = df['grab_distance'].fillna(df['grab_distance'].mean())
    
    # K-Means Clustering (The Spatial God)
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

print("God Mode Preprocessing...")
train_v8 = preprocess_v8(train)
test_v8 = preprocess_v8(test)

# 2. Pseudo-Labeling (The Self-Learning God) - FIXED ALIGNMENT
print("Merging Pseudo-labels...")
# Merge v7 predictions onto test_v8 by ID
test_pseudo = test_v8.merge(v7_preds.rename(columns={'Id': 'id', 'Predicted': 'resale_price'}), on='id', how='inner')
# test_pseudo now only contains the 16,735 rows that exist in v7_preds

train_combined = pd.concat([train_v8, test_pseudo], axis=0).reset_index(drop=True)

# Check for NaNs in target
if train_combined['resale_price'].isna().any():
    print("Warning: NaNs found in target! Dropping them...")
    train_combined = train_combined.dropna(subset=['resale_price'])

# Final categorical encoding
cat_cols = train_combined.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_combined[col], test_v8[col]]).astype(str))
    train_combined[col] = le.transform(train_combined[col].astype(str))
    test_v8[col] = le.transform(test_v8[col].astype(str))

X = train_combined.drop(columns=['resale_price', 'id'])
y = train_combined['resale_price']
X_test = test_v8.drop(columns=['id'])

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# --- ENSEMBLE TRAINING ---
print(f"\nGod Mode Ensemble (X: {X.shape}, y: {y.shape})...")
lgb_test_preds = np.zeros(len(X_test))
xgb_test_preds = np.zeros(len(X_test))
cb_test_preds = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
    
    print(f"Fold {fold+1} training...")
    
    # LGBM
    lgb = LGBMRegressor(n_estimators=4000, learning_rate=0.02, num_leaves=127, feature_fraction=0.7, random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr)
    lgb_test_preds += lgb.predict(X_test) / 5
    
    # XGB
    xgb = XGBRegressor(n_estimators=1500, learning_rate=0.03, max_depth=9, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    xgb.fit(X_tr, y_tr)
    xgb_test_preds += xgb.predict(X_test) / 5
    
    # CatBoost
    cb = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=9, random_seed=42, verbose=0)
    cb.fit(X_tr, y_tr)
    cb_test_preds += cb.predict(X_test) / 5

# Final Weighted Blend
final_preds = (0.4 * lgb_test_preds) + (0.3 * xgb_test_preds) + (0.3 * cb_test_preds)

submission = pd.DataFrame({'Id': test['id'], 'Predicted': final_preds})
# Keep only valid IDs from successful list
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
except:
    pass

submission.to_csv('v8_god_mode_final.csv', index=False)
print("\nV8 God Mode Final saved to v8_god_mode_final.csv")
