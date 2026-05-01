import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import os
import sys

# Force UTF-8 for Windows
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("--- V15.1: THE STOREY RATIO GAMBIT ---")
print("Loading data...")
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

if os.path.exists('grab_grid_times_v2.csv'):
    grab_feats = pd.read_csv('grab_grid_times_v2.csv')
else:
    grab_feats = pd.read_csv('grab_grid_times.csv')

def preprocess_v15_1(df):
    df = df.copy()
    # Grid ID for Grab matching
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].median())
    
    # 1. STOREY RATIO (Relative Height Premium)
    df['max_floor_lvl_adj'] = df['max_floor_lvl'].replace(0, 1) # Avoid div by zero
    df['storey_ratio'] = df['mid_storey'] / df['max_floor_lvl_adj']
    
    # 2. ACCESSIBILITY HEURISTICS
    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    
    if 'grab_traffic_lights' in df.columns:
        df['grab_traffic_lights'] = df['grab_traffic_lights'].fillna(df['grab_traffic_lights'].median())
        df['traffic_light_density'] = df['grab_traffic_lights'] / (df['grab_duration'] + 1)
        df['commute_cost'] = df['grab_duration'] + (df['grab_traffic_lights'] * 15)
    else:
        df['commute_cost'] = df['grab_duration']
        
    # 3. TIME & DECAY
    df['time_index'] = (df['Tranc_Year'] - 2012) * 12 + df['Tranc_Month']
    df['lease_age'] = df['Tranc_Year'] - df['lease_commence_date']
    df['rem_lease'] = 99 - df['lease_age']
    df['rem_lease_root'] = df['rem_lease'] ** 0.5 # Non-linear decay
    df['is_fresh_mop'] = ((df['lease_age'] >= 5) & (df['lease_age'] <= 8)).astype(int)
    
    # 4. SCARCITY
    mature_estates = ['QUEENSTOWN', 'TOA PAYOH', 'BUKIT MERAH', 'BISHAN', 'MARINE PARADE', 
                      'BUKIT TIMAH', 'GEYLANG', 'KALLANG/WHAMPOA', 'CENTRAL AREA', 'CLEMENTI']
    df['is_mature'] = df['town'].str.upper().isin(mature_estates).astype(int)
    
    # 5. OUTLIER SEGMENTATION
    iso = IsolationForest(contamination=0.02, random_state=42)
    geo_features = df[['floor_area_sqm', 'mid_storey', 'dist_to_cbd', 'mrt_nearest_distance']]
    df['is_outlier'] = iso.fit_predict(geo_features)
    df['is_outlier'] = (df['is_outlier'] == -1).astype(int)
    
    # 6. CLUSTERING
    coords = df[['Latitude', 'Longitude']].values
    km = MiniBatchKMeans(n_clusters=250, random_state=42, n_init=5)
    df['cluster_id'] = km.fit_predict(coords)
    
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'postal', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Preprocessing...")
full_df = pd.concat([train, test], axis=0).reset_index(drop=True)
full_processed = preprocess_v15_1(full_df)

def target_encode(train_df, test_df, col, target='resale_price'):
    train_encoded = train_df.copy()
    test_encoded = test_df.copy()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_encoded[f'{col}_te'] = np.zeros(len(train_df))
    for tr_idx, val_idx in kf.split(train_df):
        tr, val = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        mapping = tr.groupby(col)[target].mean()
        train_encoded.iloc[val_idx, train_encoded.columns.get_loc(f'{col}_te')] = val[col].map(mapping)
    global_map = train_df.groupby(col)[target].mean()
    global_mean = train_df[target].mean()
    test_encoded[f'{col}_te'] = test_df[col].map(global_map).fillna(global_mean)
    train_encoded[f'{col}_te'] = train_encoded[f'{col}_te'].fillna(global_mean)
    return train_encoded, test_encoded

train_proc = full_processed[:len(train)].copy()
test_proc = full_processed[len(train):].copy()
train_proc['resale_price'] = train['resale_price'].values

print("Target encoding high-cardinality features...")
for col in ['town', 'flat_model', 'cluster_id', 'street_name', 'planning_area']:
    train_proc, test_proc = target_encode(train_proc, test_proc, col)

cat_cols = train_proc.select_dtypes(include=['object', 'str']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_proc[col], test_proc[col]]).astype(str))
    train_proc[col] = le.transform(train_proc[col].astype(str))
    test_proc[col] = le.transform(test_proc[col].astype(str))

# Weights for recency
train_proc['sample_weight'] = 1.0
train_proc.loc[train_proc['Tranc_Year'] >= 2019, 'sample_weight'] = 1.2
train_proc.loc[train_proc['Tranc_Year'] >= 2021, 'sample_weight'] = 1.5

y = np.log1p(train_proc['resale_price'])
weights = train_proc['sample_weight']
X = train_proc.drop(columns=['resale_price', 'id', 'sample_weight'])
X_test = test_proc.drop(columns=['resale_price', 'id'])[X.columns]

print(f"Starting Stacked Ensemble (X: {X.shape})...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# OOF Meta-features
oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
oof_cb = np.zeros(len(X))

test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))
test_cb = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
    w_tr = weights.iloc[tr_idx]
    
    print(f"Fold {fold+1} Training...")
    
    # LGBM
    lgb = LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=127, random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr, sample_weight=w_tr)
    oof_lgb[va_idx] = lgb.predict(X_va)
    test_lgb += lgb.predict(X_test) / 5
    
    # XGB
    xgb = XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=8, random_state=42, n_jobs=-1, verbosity=0)
    xgb.fit(X_tr, y_tr, sample_weight=w_tr)
    oof_xgb[va_idx] = xgb.predict(X_va)
    test_xgb += xgb.predict(X_test) / 5
    
    # CB
    cb = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=8, random_seed=42, verbose=0)
    cb.fit(X_tr, y_tr, sample_weight=w_tr)
    oof_cb[va_idx] = cb.predict(X_va)
    test_cb += cb.predict(X_test) / 5

# Stacking with Ridge
print("Meta-Model Stacking (Ridge)...")
train_meta = np.column_stack([oof_lgb, oof_xgb, oof_cb])
test_meta = np.column_stack([test_lgb, test_xgb, test_cb])

meta_model = Ridge(alpha=1.0)
meta_model.fit(train_meta, y)
oof_final = meta_model.predict(train_meta)
test_final = meta_model.predict(test_meta)

oof_rmse = np.sqrt(mean_squared_error(train_proc['resale_price'], np.expm1(oof_final)))
print(f"--- FINAL OOF RMSE: {oof_rmse:.2f} ---")

submission = pd.DataFrame({'Id': test['id'], 'Predicted': np.expm1(test_final)})
submission.to_csv('v15_final_polish.csv', index=False)
print("Saved: v15_final_polish.csv")
