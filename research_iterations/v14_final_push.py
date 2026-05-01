import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import MiniBatchKMeans
import os
import sys

# Force UTF-8 for windows console
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("Loading data...")
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

if os.path.exists('grab_grid_times_v2.csv'):
    grab_feats = pd.read_csv('grab_grid_times_v2.csv')
else:
    grab_feats = pd.read_csv('grab_grid_times.csv')

def preprocess_v14(df):
    df = df.copy()
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].median())

    # Continuous time index
    df['time_index'] = (df['Tranc_Year'] - 2012) * 12 + df['Tranc_Month']

    # Accessibility
    df['mrt_walk_time'] = df['mrt_nearest_distance'] / 80.0
    df['cbd_drive_time'] = df['grab_duration'] / 60.0

    # Lease
    df['lease_age'] = df['Tranc_Year'] - df['lease_commence_date']
    df['rem_lease'] = 99 - df['lease_age']
    df['is_fresh_mop'] = ((df['lease_age'] >= 5) & (df['lease_age'] <= 8)).astype(int)

    # Scarcity
    mature_estates = ['QUEENSTOWN', 'TOA PAYOH', 'BUKIT MERAH', 'BISHAN', 'MARINE PARADE',
                      'BUKIT TIMAH', 'GEYLANG', 'KALLANG/WHAMPOA', 'CENTRAL AREA', 'CLEMENTI']
    df['is_mature'] = df['town'].str.upper().isin(mature_estates).astype(int)

    luxury_models = ['DBSS', 'Terrace', 'Adjoined flat', 'Type S1', 'Type S2', 'Premium Maisonette']
    df['is_luxury_model'] = df['flat_model'].isin(luxury_models).astype(int)

    # Block-level key (for target encoding)
    df['block_street'] = df['block'].astype(str) + " " + df['street_name']

    # 6. INTERACTIONS (V13 Legacy)
    df['mrt_time_interaction'] = df['mrt_walk_time'] * df['time_index']
    df['cbd_time_interaction'] = df['cbd_drive_time'] * df['time_index']

    # MiniBatchKMeans: much faster than KMeans for large data
    print("  Clustering (MiniBatch)...")
    coords = df[['Latitude', 'Longitude']].values
    km = MiniBatchKMeans(n_clusters=200, random_state=42, n_init=5, batch_size=2048)
    df['cluster_id'] = km.fit_predict(coords)

    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'postal',
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Preprocessing...")
full_df = pd.concat([train, test], axis=0).reset_index(drop=True)
full_v14 = preprocess_v14(full_df)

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

train_v14 = full_v14[:len(train)].copy()
test_v14  = full_v14[len(train):].copy()
train_v14['resale_price'] = train['resale_price'].values

print("Target encoding...")
for col in ['town', 'flat_model', 'cluster_id', 'street_name', 'block_street', 'planning_area']:
    train_v14, test_v14 = target_encode(train_v14, test_v14, col)

cat_cols = train_v14.select_dtypes(include=['object', 'str']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_v14[col], test_v14[col]]).astype(str))
    train_v14[col] = le.transform(train_v14[col].astype(str))
    test_v14[col]  = le.transform(test_v14[col].astype(str))

y = np.log1p(train_v14['resale_price'])
X = train_v14.drop(columns=['resale_price', 'id'])
X_test = test_v14.drop(columns=['resale_price', 'id'])[X.columns]

print(f"Feature matrix: {X.shape}, Test: {X_test.shape}")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds    = np.zeros(len(X))
lgb_test_p   = np.zeros(len(X_test))
xgb_test_p   = np.zeros(len(X_test))
cb_test_p    = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
    print(f"\n--- Fold {fold+1} ---")

    lgb = LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=255,
                        random_state=42, n_jobs=-1, verbose=-1)
    lgb.fit(X_tr, y_tr)
    oof_preds[va_idx] = lgb.predict(X_va)
    lgb_test_p += np.expm1(lgb.predict(X_test)) / 5
    print("  LGB done")

    xgb = XGBRegressor(n_estimators=1500, learning_rate=0.02, max_depth=10,
                       random_state=42, n_jobs=-1, verbosity=0)
    xgb.fit(X_tr, y_tr)
    xgb_test_p += np.expm1(xgb.predict(X_test)) / 5
    print("  XGB done")

    cb = CatBoostRegressor(iterations=1500, learning_rate=0.02, depth=10,
                           random_seed=42, verbose=0)
    cb.fit(X_tr, y_tr)
    cb_test_p += np.expm1(cb.predict(X_test)) / 5
    print("  CatBoost done")

from sklearn.metrics import mean_squared_error
oof_rmse = np.sqrt(mean_squared_error(train_v14['resale_price'], np.expm1(oof_preds)))
print(f"\n[SUCCESS] V14 OOF RMSE: {oof_rmse:.2f}")

final_preds = 0.4 * lgb_test_p + 0.3 * xgb_test_p + 0.3 * cb_test_p
submission  = pd.DataFrame({'Id': test['id'], 'Predicted': final_preds})
submission.to_csv('v14_final_push.csv', index=False)
print("Saved: v14_final_push.csv")
