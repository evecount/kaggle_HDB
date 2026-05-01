import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor, log_evaluation, early_stopping
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
import time

# Load data
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

def preprocess_v6(df, train_ref=None):
    df = df.copy()
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    df['amenity_raw'] = df['Mall_Within_1km'].fillna(0) + df['Hawker_Within_1km'].fillna(0)
    df['is_transit_hub'] = ((df['mrt_interchange'] == 'Y') | (df['bus_interchange'] == 'Y')).astype(int)
    
    if train_ref is not None:
        if 'grid_id' not in train_ref.columns:
            train_ref['grid_id'] = train_ref['Latitude'].round(3).astype(str) + "_" + train_ref['Longitude'].round(3).astype(str)
        if 'amenity_raw' not in train_ref.columns:
            train_ref['amenity_raw'] = train_ref['Mall_Within_1km'].fillna(0) + train_ref['Hawker_Within_1km'].fillna(0)
        grid_amenity_map = train_ref.groupby('grid_id')['amenity_raw'].mean()
        df['grid_amenity_score'] = df['grid_id'].map(grid_amenity_map).fillna(df['amenity_raw'])
        
        m = 10
        global_mean = train_ref['resale_price'].mean()
        for col in ['town', 'flat_type', 'flat_model']:
            agg = train_ref.groupby(col)['resale_price'].agg(['count', 'mean'])
            smooth = (agg['count'] * agg['mean'] + m * global_mean) / (agg['count'] + m)
            df[f'{col}_smooth_enc'] = df[col].map(smooth).fillna(global_mean)

    CBD_LAT, CBD_LON = 1.2838, 103.8516
    lat1, lon1, lat2, lon2 = map(np.radians, [df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    df['dist_to_cbd'] = 6371 * 2 * np.arcsin(np.sqrt(a))
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

print("Preprocessing...")
train_v6 = preprocess_v6(train, train)
test_v6 = preprocess_v6(test, train)

for col in train_v6.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    le.fit(pd.concat([train_v6[col], test_v6[col]]).astype(str))
    train_v6[col] = le.transform(train_v6[col].astype(str))
    test_v6[col] = le.transform(test_v6[col].astype(str))

X = train_v6.drop(columns=['resale_price', 'id'])
y_log = np.log1p(train_v6['resale_price'])
X_test = test_v6.drop(columns=['id'])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds_log = np.zeros(len(X))
test_preds_log = np.zeros(len(X_test))

lgbm_params = {
    'n_estimators': 5000,
    'learning_rate': 0.02, # Slightly faster for log scale
    'num_leaves': 127,
    'max_depth': -1,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'random_state': 42,
    'n_jobs': -1,
    'metric': 'rmse'
}

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_log)):
    print(f"\n--- Fold {fold+1} ---")
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train_log, y_val_log = y_log.iloc[train_idx], y_log.iloc[val_idx]
    
    model = LGBMRegressor(**lgbm_params)
    model.fit(X_train, y_train_log, 
              eval_set=[(X_val, y_val_log)], 
              callbacks=[log_evaluation(period=200), early_stopping(stopping_rounds=100)])
    
    oof_preds_log[val_idx] = model.predict(X_val)
    test_preds_log += model.predict(X_test) / kf.n_splits
    
    fold_rmse = np.sqrt(mean_squared_error(np.expm1(y_val_log), np.expm1(oof_preds_log[val_idx])))
    print(f"Fold {fold+1} PRICE RMSE: {fold_rmse:.2f}")

overall_rmse = np.sqrt(mean_squared_error(train_v6['resale_price'], np.expm1(oof_preds_log)))
print(f"\nOVERALL OOF PRICE RMSE: {overall_rmse:.2f}")

submission = pd.DataFrame({'Id': test['id'], 'Predicted': np.expm1(test_preds_log)})
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
except:
    pass
submission.to_csv('v6_log_push.csv', index=False)
print("V6 log submission saved.")
