import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Load data
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# CBD Coordinates (Raffles Place)
CBD_LAT, CBD_LON = 1.2838, 103.8516

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def preprocess_optimized(df):
    df = df.copy()
    
    # Remaining lease
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    
    # Distance to CBD
    df['dist_to_cbd'] = haversine(df['Latitude'], df['Longitude'], CBD_LAT, CBD_LON)
    
    # Fill missing values
    cols_to_zero = ['Mall_Within_500m', 'Mall_Within_1km', 'Mall_Within_2km', 
                    'Hawker_Within_500m', 'Hawker_Within_1km', 'Hawker_Within_2km']
    for col in cols_to_zero:
        if col in df.columns:
            df[col] = df[col].fillna(0)
            
    if 'Mall_Nearest_Distance' in df.columns:
        df['Mall_Nearest_Distance'] = df['Mall_Nearest_Distance'].fillna(df['Mall_Nearest_Distance'].max() * 2)

    # Interaction features
    df['area_age'] = df['floor_area_sqm'] / (df['hdb_age'] + 1)
    
    # Drop high cardinality or redundant columns
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    return df

train_df = preprocess_optimized(train)
test_df = preprocess_optimized(test)

# Categorical encoding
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

# K-Fold Cross Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

lgbm_params = {
    'n_estimators': 2000,
    'learning_rate': 0.03,
    'max_depth': 10,
    'num_leaves': 127,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'random_state': 42,
    'n_jobs': -1,
    'importance_type': 'gain'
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

print("X_test shape before prediction:", X_test.shape)
# Create optimized submission
submission = pd.DataFrame({
    'Id': test['id'],
    'Predicted': test_preds
})

# Filter to match successful template if it exists
try:
    successful = pd.read_csv('submission_successful.csv')
    submission = submission[submission.Id.isin(successful.Id)]
    print(f"Filtered submission to {len(submission)} rows to match successful template.")
except FileNotFoundError:
    print("submission_successful.csv not found, using all test rows.")

print("Submission shape:", submission.shape)
submission.to_csv('optimized_submission.csv', index=False)
print("Optimized submission saved to optimized_submission.csv")
