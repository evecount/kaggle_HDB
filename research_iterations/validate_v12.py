import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import os

# Reuse preprocessing from V12
from v12_access_push import preprocess_v12, target_encode_v12

print("Loading data for V12 validation...")
train = pd.read_csv('train.csv', low_memory=False)
train_v12 = preprocess_v12(train)
train_v12['resale_price'] = train['resale_price'].values

# Just one fold for speed
kf = KFold(n_splits=5, shuffle=True, random_state=42)
train_idx, val_idx = next(kf.split(train_v12))

tr_df, val_df = train_v12.iloc[train_idx].copy(), train_v12.iloc[val_idx].copy()

# Target Encoding
for col in ['town', 'flat_model', 'cluster_id', 'street_name', 'planning_area']:
    tr_df, val_df = target_encode_v12(tr_df, val_df, col)

# Categorical
cat_cols = tr_df.select_dtypes(include=['object']).columns
for col in cat_cols:
    tr_df[col] = pd.factorize(tr_df[col])[0]
    val_df[col] = pd.factorize(val_df[col])[0]

y_tr = np.log1p(tr_df['resale_price'])
y_va = tr_df['resale_price'].values # Note: using original for RMSE
X_tr = tr_df.drop(columns=['resale_price', 'id'])
X_va = val_df.drop(columns=['resale_price', 'id'])

# Keep columns consistent
X_va = X_va[X_tr.columns]

print("Training V12 Baseline (1-fold)...")
lgb = LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=127, random_state=42, n_jobs=-1)
lgb.fit(X_tr, y_tr)
preds = np.expm1(lgb.predict(X_va))
rmse = np.sqrt(mean_squared_error(val_df['resale_price'], preds))
print(f"\nV12 1-Fold RMSE: {rmse:.2f}")
