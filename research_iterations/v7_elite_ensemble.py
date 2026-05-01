import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
import time

# Load data
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

def preprocess_v7(df, train_ref=None):
    df = df.copy()
    # 1. Grid & Hub
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    df['is_transit_hub'] = ((df['mrt_interchange'] == 'Y') | (df['bus_interchange'] == 'Y')).astype(int)
    
    # 2. Neighborhood Context
    if train_ref is not None:
        if 'grid_id' not in train_ref.columns:
            train_ref['grid_id'] = train_ref['Latitude'].round(3).astype(str) + "_" + train_ref['Longitude'].round(3).astype(str)
        train_ref['amenity_raw'] = train_ref['Mall_Within_1km'].fillna(0) + train_ref['Hawker_Within_1km'].fillna(0)
        grid_amenity_map = train_ref.groupby('grid_id')['amenity_raw'].mean()
        df['grid_amenity_score'] = df['grid_id'].map(grid_amenity_map).fillna(df['Mall_Within_1km'].fillna(0) + df['Hawker_Within_1km'].fillna(0))
    
    # 3. Standard & Lease
    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    
    # Dropping high-cardinality strings for boosting models
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Elite Preprocessing...")
train_v7 = preprocess_v7(train, train)
test_v7 = preprocess_v7(test, train)

# Final categorical encoding
cat_cols = train_v7.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_v7[col], test_v7[col]]).astype(str))
    train_v7[col] = le.transform(train_v7[col].astype(str))
    test_v7[col] = le.transform(test_v7[col].astype(str))

X = train_v7.drop(columns=['resale_price', 'id'])
y = train_v7['resale_price']
X_test = test_v7.drop(columns=['id'])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
final_preds = np.zeros(len(X_test))

# --- MODEL 1: LightGBM (The Fast Thinker) ---
print("\nTraining LightGBM...")
lgb_test_preds = np.zeros(len(X_test))
for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    lgb = LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=127, random_state=42, n_jobs=-1)
    lgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[])
    lgb_test_preds += lgb.predict(X_test) / 5
print("LightGBM Done.")

# --- MODEL 2: XGBoost (The Precise Thinker) ---
print("\nTraining XGBoost...")
xgb_test_preds = np.zeros(len(X_test))
for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    xgb = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=8, random_state=42, n_jobs=-1)
    xgb.fit(X_train, y_train)
    xgb_test_preds += xgb.predict(X_test) / 5
print("XGBoost Done.")

# --- MODEL 3: CatBoost (The Categorical Master) ---
print("\nTraining CatBoost...")
cb_test_preds = np.zeros(len(X_test))
for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    cb = CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=8, random_seed=42, verbose=0)
    cb.fit(X_train, y_train)
    cb_test_preds += cb.predict(X_test) / 5
print("CatBoost Done.")

# --- ENSEMBLE BLEND (Consensus) ---
# Weighting: 40% LGBM, 30% XGB, 30% CatBoost
final_preds = (0.4 * lgb_test_preds) + (0.3 * xgb_test_preds) + (0.3 * cb_test_preds)

submission = pd.DataFrame({'Id': test['id'], 'Predicted': final_preds})
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
except:
    pass

submission.to_csv('v7_elite_ensemble.csv', index=False)
print("\nV7 Elite Ensemble saved to v7_elite_ensemble.csv")
