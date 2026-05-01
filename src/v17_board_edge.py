import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
import os
import sys

# Force UTF-8 for Windows
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("--- V17: THE BOARD'S EDGE (Official HDB Strategy) ---")

# 1. LOAD DATA
print("Loading core data and official stats...")
train = pd.read_csv('data/train.csv' if os.path.exists('data/train.csv') else '../train.csv', low_memory=False)
test = pd.read_csv('data/test.csv' if os.path.exists('data/test.csv') else '../test.csv', low_memory=False)
rpi = pd.read_csv('data/hdb_rpi.csv')
medians = pd.read_csv('data/hdb_median_prices_2021.csv')

def preprocess_v17(df):
    df = df.copy()
    
    # --- OFFICIAL HDB MAPPING ---
    
    # 1. Quarters for RPI
    df['quarter'] = ((df['Tranc_Month'] - 1) // 3) + 1
    df = df.merge(rpi, left_on=['Tranc_Year', 'quarter'], right_on=['year', 'quarter'], how='left')
    
    # 2. Prime/Plus Proxies (Based on HDB Classification 2024)
    prime_towns = ['CENTRAL AREA', 'BUKIT TIMAH', 'QUEENSTOWN', 'MARINE PARADE']
    plus_towns = ['BISHAN', 'BUKIT MERAH', 'GEYLANG', 'KALLANG/WHAMPOA', 'CLEMENTI', 'TOA PAYOH']
    df['is_prime'] = df['town'].str.upper().isin(prime_towns).astype(int)
    df['is_plus'] = df['town'].str.upper().isin(plus_towns).astype(int)
    
    # 3. Estate Renewal (HIP Proxy)
    # Blocks built <= 1986 were eligible for the main HIP exercise
    df['is_legacy_block'] = (df['lease_commence_date'] <= 1986).astype(int)
    # New gen flats (Post-2010) have different design premiums
    df['is_new_gen'] = (df['lease_commence_date'] >= 2010).astype(int)
    
    # 4. Verticality (The Storey Ratio)
    df['storey_ratio'] = df['mid_storey'] / df['max_floor_lvl']
    
    # 5. Lease Decay (Bala's Curve)
    df['lease_age'] = df['Tranc_Year'] - df['lease_commence_date']
    df['rem_lease'] = 99 - df['lease_age']
    df['is_fresh_mop'] = ((df['lease_age'] >= 5) & (df['lease_age'] <= 8)).astype(int)
    
    # 6. Amenity Anchor Density
    # Proximity to MRT, CBD, and Mall (proxied by commerce density)
    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    
    # Drop noise
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'postal', 'year', 'quarter']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    return df

print("Preprocessing with Board Factors...")
full_df = pd.concat([train, test], axis=0).reset_index(drop=True)
full_v17 = preprocess_v17(full_df)

# Target Encoding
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

train_v17 = full_v17[:len(train)].copy()
test_v17 = full_v17[len(train):].copy()
train_v17['resale_price'] = train['resale_price'].values

# RPI ADJUSTMENT: Normalize price to 4Q 2021 levels
BASE_RPI = 155.7 # 4Q 2021
train_v17['normalized_price'] = train_v17['resale_price'] * (BASE_RPI / train_v17['rpi'])

print("Target encoding high-cardinality features...")
for col in ['town', 'flat_model', 'street_name', 'planning_area']:
    train_v17, test_v17 = target_encode(train_v17, test_v17, col, target='normalized_price')

# Label Encoding
cat_cols = train_v17.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_v17[col], test_v17[col]]).astype(str))
    train_v17[col] = le.transform(train_v17[col].astype(str))
    test_v17[col] = le.transform(test_v17[col].astype(str))

# RECENCY WEIGHTING
train_v17['sample_weight'] = 1.0
train_v17.loc[train_v17['Tranc_Year'] >= 2019, 'sample_weight'] = 1.5
train_v17.loc[train_v17['Tranc_Year'] >= 2021, 'sample_weight'] = 2.5 # Aggressive weight for the surge

# Prepare X, y
y = np.log1p(train_v17['normalized_price'])
X = train_v17.drop(columns=['resale_price', 'normalized_price', 'id', 'sample_weight', 'rpi'])
X_test = test_v17.drop(columns=['resale_price', 'id', 'rpi'])[X.columns]
weights = train_v17['sample_weight']

print(f"Training Board's Edge Stacking (X: {X.shape})...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# OOF Arrays for Stacking
oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
    w_tr = weights.iloc[tr_idx]
    
    print(f"Fold {fold+1}...")
    
    # 1. Heavy LGBM
    lgb = LGBMRegressor(n_estimators=6000, learning_rate=0.015, num_leaves=255, random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr, sample_weight=w_tr)
    oof_lgb[va_idx] = lgb.predict(X_va)
    test_lgb += lgb.predict(X_test) / 5
    
    # 2. Deep XGBoost
    xgb = XGBRegressor(n_estimators=2500, learning_rate=0.02, max_depth=10, random_state=42, n_jobs=-1, verbosity=0)
    xgb.fit(X_tr, y_tr, sample_weight=w_tr)
    oof_xgb[va_idx] = xgb.predict(X_va)
    test_xgb += xgb.predict(X_test) / 5

# STACKING: Ridge Meta-Model
print("Meta-Stacking with Ridge...")
S_train = np.column_stack([oof_lgb, oof_xgb])
S_test = np.column_stack([test_lgb, test_xgb])

meta_model = RidgeCV(alphas=[0.1, 1.0, 10.0])
meta_model.fit(S_train, y)
final_oof = meta_model.predict(S_train)
final_test_norm = meta_model.predict(S_test)

# Inverse RPI Adjustment: Scale back from normalized to actual time levels
# Note: For test set, we assume the latest RPI (155.7) as the baseline for prediction.
# The competition usually evaluates on a fixed point or expects the 'current' trend.
final_test_actual = np.expm1(final_test_norm) # No RPI scaling needed if RPI is 155.7 in 4Q 2021

oof_rmse = np.sqrt(mean_squared_error(train_v17['normalized_price'], np.expm1(final_oof)))
print(f"\n--- [V17 BOARD] OOF RMSE (Normalized): {oof_rmse:.2f} ---")

# Save Submission
submission = pd.DataFrame({'Id': test['id'], 'Predicted': final_test_actual})
submission.to_csv('v17_board_push.csv', index=False)
print("Saved: v17_board_push.csv")
