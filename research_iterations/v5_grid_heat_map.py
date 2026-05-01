import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Load data
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

CBD_LAT, CBD_LON = 1.2838, 103.8516

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def preprocess_v5(df, train_ref=None):
    df = df.copy()
    
    # 1. Grid Leveling (Hyperlocal context)
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    
    # 2. Amenity Density
    df['amenity_raw'] = df['Mall_Within_1km'].fillna(0) + df['Hawker_Within_1km'].fillna(0)
    
    # 3. USER IDEA: Transit Hubs
    # A hub is where you have an MRT interchange or a Bus interchange
    df['is_transit_hub'] = ((df['mrt_interchange'] == 'Y') | (df['bus_interchange'] == 'Y')).astype(int)
    
    # 4. USER IDEA: Grid-based Amenity Density (Neighborhood Heat Map)
    if train_ref is not None:
        # We need to make sure grid_id exists in train_ref too
        if 'grid_id' not in train_ref.columns:
            train_ref['grid_id'] = train_ref['Latitude'].round(3).astype(str) + "_" + train_ref['Longitude'].round(3).astype(str)
        if 'amenity_raw' not in train_ref.columns:
            train_ref['amenity_raw'] = train_ref['Mall_Within_1km'].fillna(0) + train_ref['Hawker_Within_1km'].fillna(0)
            
        grid_amenity_map = train_ref.groupby('grid_id')['amenity_raw'].mean()
        df['grid_amenity_score'] = df['grid_id'].map(grid_amenity_map).fillna(df['amenity_raw'])
    
    # 4. Standard features
    df['dist_to_cbd'] = haversine(df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON)
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    
    # 5. Target Encoding with Smoothing
    if train_ref is not None:
        m = 10 # Smoothing factor
        global_mean = train_ref['resale_price'].mean()
        for col in ['town', 'flat_type', 'flat_model']:
            agg = train_ref.groupby(col)['resale_price'].agg(['count', 'mean'])
            smooth = (agg['count'] * agg['mean'] + m * global_mean) / (agg['count'] + m)
            df[f'{col}_smooth_enc'] = df[col].map(smooth).fillna(global_mean)

    # Drop high cardinality
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    return df

# Apply V5 logic
train_v5 = preprocess_v5(train, train_ref=train)
test_v5 = preprocess_v5(test, train_ref=train)

# Final categorical encoding
for col in train_v5.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    le.fit(pd.concat([train_v5[col], test_v5[col]]).astype(str))
    train_v5[col] = le.transform(train_v5[col].astype(str))
    test_v5[col] = le.transform(test_v5[col].astype(str))

X = train_v5.drop(columns=['resale_price', 'id'])
y = train_v5['resale_price']
X_test = test_v5.drop(columns=['id'])

# K-Fold CV
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

lgbm_params = {
    'n_estimators': 4000, # More trees
    'learning_rate': 0.015, # Slow and steady
    'num_leaves': 127,
    'max_depth': -1,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'random_state': 42,
    'n_jobs': -1,
    'metric': 'rmse'
}

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    print(f"Fold {fold+1}")
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    model = LGBMRegressor(**lgbm_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[])
    
    oof_preds[val_idx] = model.predict(X_val)
    test_preds += model.predict(X_test) / kf.n_splits
    
    print(f"Fold {fold+1} RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds[val_idx]))}")

overall_rmse = np.sqrt(mean_squared_error(y, oof_preds))
print(f"Overall OOF RMSE: {overall_rmse}")

# Save V5 submission
submission = pd.DataFrame({'Id': test['id'], 'Predicted': test_preds})
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
except:
    pass

submission.to_csv('v5_heat_map.csv', index=False)
print("V5 submission saved to v5_heat_map.csv")
