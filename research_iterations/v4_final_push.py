import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Load data
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

# CBD Coordinates
CBD_LAT, CBD_LON = 1.2838, 103.8516

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def preprocess_v4(df, train_ref=None):
    df = df.copy()
    
    # 1. USER IDEA: Grid Leveling
    # Rounding to 3 decimal places creates grids of ~110m x 110m
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    
    # 2. Distance to CBD
    df['dist_to_cbd'] = haversine(df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON)
    
    # 3. Remaining Lease
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    
    # 4. Amenity Density
    cols_to_zero = ['Mall_Within_1km', 'Hawker_Within_1km']
    for col in cols_to_zero:
        df[col] = df[col].fillna(0)
    df['amenity_score'] = df['Mall_Within_1km'] + df['Hawker_Within_1km']

    # 5. Target Encoding (using train_ref if provided)
    if train_ref is not None:
        # Simple Target Encoding for Town and Flat Type
        for col in ['town', 'flat_type', 'flat_model']:
            mapping = train_ref.groupby(col)['resale_price'].mean()
            df[f'{col}_target_enc'] = df[col].map(mapping)
            # Fill new categories in test with global mean
            df[f'{col}_target_enc'] = df[f'{col}_target_enc'].fillna(train_ref['resale_price'].mean())

    # Drop columns
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    return df

# Initial target encoding prep
train_df = preprocess_v4(train, train_ref=train)
test_df = preprocess_v4(test, train_ref=train)

# Categorical encoding for the rest
cat_cols = train_df.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
    le.fit(combined)
    train_df[col] = le.transform(train_df[col].astype(str))
    test_df[col] = le.transform(test_df[col].astype(str))

X = train_df.drop(columns=['resale_price', 'id'])
y = train_df['resale_price']
X_test = test_df.drop(columns=['id'])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

# Balanced parameters for speed and accuracy
lgbm_params = {
    'n_estimators': 2000,
    'learning_rate': 0.05,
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
    
    fold_rmse = np.sqrt(mean_squared_error(y_val, oof_preds[val_idx]))
    print(f"Fold {fold+1} RMSE: {fold_rmse}")

overall_rmse = np.sqrt(mean_squared_error(y, oof_preds))
print(f"Overall OOF RMSE: {overall_rmse}")

# Create final submission
submission = pd.DataFrame({
    'Id': test['id'],
    'Predicted': test_preds
})
# Filter to match successful template
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
except FileNotFoundError:
    pass

submission.to_csv('v4_final_push.csv', index=False)
print("v4 submission saved to v4_final_push.csv")
