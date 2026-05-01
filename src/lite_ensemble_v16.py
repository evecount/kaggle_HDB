import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error
import os
import sys

# Force UTF-8 for Windows output
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("--- V16: THE FAN SAVER (Lite Ensemble) ---")
print("Loading core data...")
train = pd.read_csv('data/train.csv' if os.path.exists('data/train.csv') else 'train.csv', low_memory=False)
test = pd.read_csv('data/test.csv' if os.path.exists('data/test.csv') else 'test.csv', low_memory=False)

def preprocess_v16(df):
    df = df.copy()
    
    # 1. TIME & LEASE (Bala's Curve)
    df['time_index'] = (df['Tranc_Year'] - 2012) * 12 + df['Tranc_Month']
    df['lease_age'] = df['Tranc_Year'] - df['lease_commence_date']
    df['rem_lease'] = 99 - df['lease_age']
    # Scarcity: 5-8 year old flats (Fresh MOP)
    df['is_fresh_mop'] = ((df['lease_age'] >= 5) & (df['lease_age'] <= 8)).astype(int)
    
    # 2. CBD DISTANCE (The most stable spatial feature)
    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    
    # 3. MATURITY & LUXURY
    mature_estates = ['QUEENSTOWN', 'TOA PAYOH', 'BUKIT MERAH', 'BISHAN', 'MARINE PARADE', 
                      'BUKIT TIMAH', 'GEYLANG', 'KALLANG/WHAMPOA', 'CENTRAL AREA', 'CLEMENTI']
    df['is_mature'] = df['town'].str.upper().isin(mature_estates).astype(int)
    luxury_models = ['DBSS', 'Terrace', 'Adjoined flat', 'Type S1', 'Type S2', 'Premium Maisonette']
    df['is_luxury_model'] = df['flat_model'].isin(luxury_models).astype(int)
    
    # 4. OUTLIER HANDLING (Lite contamination)
    iso = IsolationForest(contamination=0.01, random_state=42)
    geo_feats = df[['floor_area_sqm', 'mid_storey', 'dist_to_cbd', 'mrt_nearest_distance']]
    df['is_outlier'] = iso.fit_predict(geo_feats)
    df['is_outlier'] = (df['is_outlier'] == -1).astype(int)
    
    # 5. FAST CLUSTERING
    coords = df[['Latitude', 'Longitude']].values
    km = MiniBatchKMeans(n_clusters=150, random_state=42, n_init=3)
    df['cluster_id'] = km.fit_predict(coords)
    
    # Drop messy columns
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'postal', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Preprocessing (Stripping Grab Telemetry)...")
full_df = pd.concat([train, test], axis=0).reset_index(drop=True)
full_v16 = preprocess_v16(full_df)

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

train_v16 = full_v16[:len(train)].copy()
test_v16 = full_v16[len(train):].copy()
train_v16['resale_price'] = train['resale_price'].values

print("Target encoding high-cardinality features...")
for col in ['town', 'flat_model', 'cluster_id', 'street_name', 'planning_area']:
    train_v16, test_v16 = target_encode(train_v16, test_v16, col)

# Label encode remaining objects
cat_cols = train_v16.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_v16[col], test_v16[col]]).astype(str))
    train_v16[col] = le.transform(train_v16[col].astype(str))
    test_v16[col] = le.transform(test_v16[col].astype(str))

# Weights for recency (Slightly reduced to prevent overfitting)
train_v16['sample_weight'] = 1.0
train_v16.loc[train_v16['Tranc_Year'] >= 2020, 'sample_weight'] = 1.3

y = np.log1p(train_v16['resale_price'])
X = train_v16.drop(columns=['resale_price', 'id', 'sample_weight'])
X_test = test_v16.drop(columns=['resale_price', 'id'])[X.columns]
weights = train_v16['sample_weight']

print(f"Starting Lite Ensemble (X: {X.shape})...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
lgb_test_p = np.zeros(len(X_test))
xgb_test_p = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
    w_tr = weights.iloc[tr_idx]
    
    print(f"Fold {fold+1}...")
    # LGBM - Reduced iterations for fan health
    lgb = LGBMRegressor(n_estimators=2500, learning_rate=0.02, num_leaves=127, random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr, sample_weight=w_tr)
    lgb_test_p += np.expm1(lgb.predict(X_test)) / 5
    
    # XGB - Balanced depth
    xgb = XGBRegressor(n_estimators=1000, learning_rate=0.03, max_depth=8, random_state=42, n_jobs=-1, verbosity=0)
    xgb.fit(X_tr, y_tr, sample_weight=w_tr)
    xgb_test_p += np.expm1(xgb.predict(X_test)) / 5
    
    # Blend OOF
    oof_preds[va_idx] = (0.6 * lgb.predict(X_va)) + (0.4 * xgb.predict(X_va))

oof_rmse = np.sqrt(mean_squared_error(train_v16['resale_price'], np.expm1(oof_preds)))
print(f"\n--- [V16 LITE] OOF RMSE: {oof_rmse:.2f} ---")

final_preds = (0.6 * lgb_test_p) + (0.4 * xgb_test_p)
submission = pd.DataFrame({'Id': test['id'], 'Predicted': final_preds})
submission.to_csv('v16_lite_push.csv', index=False)
print("Saved: v16_lite_push.csv")
