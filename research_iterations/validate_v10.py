import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import os

# 1. Load data
print("Loading data...")
train = pd.read_csv('train.csv', low_memory=False)
grab_feats = pd.read_csv('grab_grid_times_v2.csv')

def preprocess_v10(df):
    df = df.copy()
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    df = df.merge(grab_feats, on='grid_id', how='left')
    df['grab_duration'] = df['grab_duration'].fillna(df['grab_duration'].mean())
    if 'grab_traffic_lights' in df.columns:
        df['grab_traffic_lights'] = df['grab_traffic_lights'].fillna(df['grab_traffic_lights'].mean())
        df['commute_cost'] = df['grab_duration'] + (df['grab_traffic_lights'] * 15)
    else:
        df['commute_cost'] = df['grab_duration']
    
    df['lease_age'] = df['Tranc_Year'] - df['lease_commence_date']
    df['lease_percent_left'] = df['remaining_lease'] / 99.0
    df['is_restricted_lease'] = (df['remaining_lease'] < 60).astype(int)
    
    coords = df[['Latitude', 'Longitude']]
    kmeans = KMeans(n_clusters=200, random_state=42, n_init=10)
    df['cluster_id'] = kmeans.fit_predict(coords)
    
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'postal', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Preprocessing...")
train_v10 = preprocess_v10(train)

# Target Encoding
def target_encode_v10(train_df, col, target='resale_price'):
    train_encoded = train_df.copy()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_encoded[f'{col}_target'] = np.zeros(len(train_df), dtype=np.float64)
    for tr_idx, val_idx in kf.split(train_df):
        tr, val = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        mapping = tr.groupby(col)[target].mean()
        train_encoded.iloc[val_idx, train_encoded.columns.get_loc(f'{col}_target')] = val[col].map(mapping)
    train_encoded[f'{col}_target'] = train_encoded[f'{col}_target'].fillna(train_df[target].mean())
    return train_encoded

for col in ['town', 'flat_model', 'cluster_id', 'street_name']:
    train_v10 = target_encode_v10(train_v10, col)

# Categorical
for col in train_v10.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    train_v10[col] = le.fit_transform(train_v10[col].astype(str))

X = train_v10.drop(columns=['resale_price', 'id'])
y = np.log1p(train_v10['resale_price'])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
tr_idx, va_idx = next(kf.split(X, y))
X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

print("Validating V10 (LGBM only for speed)...")
lgb = LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=127, random_state=42)
lgb.fit(X_tr, y_tr)
preds = np.expm1(lgb.predict(X_va))
rmse = np.sqrt(mean_squared_error(np.expm1(y_va), preds))
print(f"V10 VALIDATION RMSE: {rmse}")
