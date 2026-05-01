import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
import os
import sys

# Force UTF-8
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("Loading data...")
train = pd.read_csv('data/train.csv' if os.path.exists('data/train.csv') else 'train.csv', low_memory=False)
test = pd.read_csv('data/test.csv' if os.path.exists('data/test.csv') else 'test.csv', low_memory=False)

grab_path = 'data/grab_grid_times_v2.csv' if os.path.exists('data/grab_grid_times_v2.csv') else \
            ('data/grab_grid_times.csv' if os.path.exists('data/grab_grid_times.csv') else \
            ('grab_grid_times_v2.csv' if os.path.exists('grab_grid_times_v2.csv') else 'grab_grid_times.csv'))
grab_feats = pd.read_csv(grab_path)

def preprocess_v15(df):
    df = df.copy()
    # Grid ID
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].median())
    
    # 1. STABLE V12 FEATURES
    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    
    if 'grab_traffic_lights' in df.columns:
        df['grab_traffic_lights'] = df['grab_traffic_lights'].fillna(df['grab_traffic_lights'].median())
        df['commute_cost'] = df['grab_duration'] + (df['grab_traffic_lights'] * 15)
    else:
        df['commute_cost'] = df['grab_duration']
        
    # 2. THE TIME INDEX
    df['time_index'] = (df['Tranc_Year'] - 2012) * 12 + df['Tranc_Month']
    
    # 3. LEASE DECAY (Bala's Curve)
    df['lease_age'] = df['Tranc_Year'] - df['lease_commence_date']
    df['rem_lease'] = 99 - df['lease_age']
    df['is_fresh_mop'] = ((df['lease_age'] >= 5) & (df['lease_age'] <= 8)).astype(int)
    
    # 4. SCARCITY & LUXURY
    mature_estates = ['QUEENSTOWN', 'TOA PAYOH', 'BUKIT MERAH', 'BISHAN', 'MARINE PARADE', 
                      'BUKIT TIMAH', 'GEYLANG', 'KALLANG/WHAMPOA', 'CENTRAL AREA', 'CLEMENTI']
    df['is_mature'] = df['town'].str.upper().isin(mature_estates).astype(int)
    luxury_models = ['DBSS', 'Terrace', 'Adjoined flat', 'Type S1', 'Type S2', 'Premium Maisonette']
    df['is_luxury_model'] = df['flat_model'].isin(luxury_models).astype(int)
    
    # 5. OUTLIER DETECTION (Isolation Forest)
    print("  Outlier detection (Isolation Forest)...")
    iso = IsolationForest(contamination=0.01, random_state=42)
    # Detect outliers based on area, floor, and location
    geo_features = df[['floor_area_sqm', 'mid_storey', 'dist_to_cbd', 'mrt_nearest_distance']]
    df['is_outlier'] = iso.fit_predict(geo_features)
    df['is_outlier'] = (df['is_outlier'] == -1).astype(int)
    
    # 6. CLUSTERING
    print("  Clustering (MiniBatch)...")
    coords = df[['Latitude', 'Longitude']].values
    km = MiniBatchKMeans(n_clusters=200, random_state=42, n_init=5, batch_size=2048)
    df['cluster_id'] = km.fit_predict(coords)
    
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'postal', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Preprocessing V15 Gambit...")
full_df = pd.concat([train, test], axis=0).reset_index(drop=True)
full_v15 = preprocess_v15(full_df)

def target_encode(train_df, test_df, col, target='resale_price'):
    train_encoded = train_df.copy()
    test_encoded = test_df.copy()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_encoded[f'{col}_te'] = np.zeros(len(train_df), dtype=np.float64)
    for tr_idx, val_idx in kf.split(train_df):
        tr, val = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        mapping = tr.groupby(col)[target].mean()
        train_encoded.iloc[val_idx, train_encoded.columns.get_loc(f'{col}_te')] = val[col].map(mapping)
    global_map = train_df.groupby(col)[target].mean()
    global_mean = train_df[target].mean()
    test_encoded[f'{col}_te'] = test_df[col].map(global_map).fillna(global_mean)
    train_encoded[f'{col}_te'] = train_encoded[f'{col}_te'].fillna(global_mean)
    return train_encoded, test_encoded

train_v15 = full_v15[:len(train)].copy()
test_v15 = full_v15[len(train):].copy()
train_v15['resale_price'] = train['resale_price'].values

print("Target encoding...")
for col in ['town', 'flat_model', 'cluster_id', 'street_name', 'planning_area']:
    train_v15, test_v15 = target_encode(train_v15, test_v15, col)

cat_cols = train_v15.select_dtypes(include=['object', 'str']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_v15[col], test_v15[col]]).astype(str))
    train_v15[col] = le.transform(train_v15[col].astype(str))
    test_v15[col] = le.transform(test_v15[col].astype(str))

# TIME-WEIGHTED TRAINING
# Give more weight to recent years (2019-2021)
train_v15['sample_weight'] = 1.0
train_v15.loc[train_v15['Tranc_Year'] >= 2019, 'sample_weight'] = 1.5
train_v15.loc[train_v15['Tranc_Year'] >= 2021, 'sample_weight'] = 2.0

y = np.log1p(train_v15['resale_price'])
weights = train_v15['sample_weight']
X = train_v15.drop(columns=['resale_price', 'id', 'sample_weight'])
X_test = test_v15.drop(columns=['resale_price', 'id'])[X.columns]

print(f"V15 Gambit Ensemble (X: {X.shape})...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
lgb_test_p = np.zeros(len(X_test))
xgb_test_p = np.zeros(len(X_test))
cb_test_p = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
    w_tr = weights.iloc[tr_idx]
    
    print(f"\n--- Fold {fold+1} ---")
    
    # LGBM with time weights and V12-style params
    lgb = LGBMRegressor(n_estimators=5000, learning_rate=0.015, num_leaves=255, random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr, sample_weight=w_tr)
    lgb_val_preds = lgb.predict(X_va)
    lgb_test_p += np.expm1(lgb.predict(X_test)) / 5
    
    # XGB with weights
    xgb = XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=10, random_state=42, n_jobs=-1, verbosity=0)
    xgb.fit(X_tr, y_tr, sample_weight=w_tr)
    xgb_val_preds = xgb.predict(X_va)
    xgb_test_p += np.expm1(xgb.predict(X_test)) / 5
    
    # CatBoost (CatBoost uses weight parameter in Pool or fit)
    cb = CatBoostRegressor(iterations=2000, learning_rate=0.02, depth=10, random_seed=42, verbose=0)
    cb.fit(X_tr, y_tr, sample_weight=w_tr)
    cb_val_preds = cb.predict(X_va)
    cb_test_p += np.expm1(cb.predict(X_test)) / 5
    
    # Combine OOF for this fold
    oof_preds[va_idx] = (0.4 * lgb_val_preds) + (0.3 * xgb_val_preds) + (0.3 * cb_val_preds)
    print(f"  Fold {fold+1} combined.")

from sklearn.metrics import mean_squared_error
oof_rmse = np.sqrt(mean_squared_error(train_v15['resale_price'], np.expm1(oof_preds)))
print(f"\n[GAMBIT SUCCESS] V15 OOF RMSE: {oof_rmse:.2f}")

final_preds = (0.4 * lgb_test_p) + (0.3 * xgb_test_p) + (0.3 * cb_test_p)
submission = pd.DataFrame({'Id': test['id'], 'Predicted': final_preds})
submission.to_csv('v15_gambit_push.csv', index=False)
print("Saved: v15_gambit_push.csv")
