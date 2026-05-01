import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Load data
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# Preprocessing function
def preprocess(df):
    df = df.copy()
    
    # Fill missing values
    # For counts, NaN likely means 0
    cols_to_zero = ['Mall_Within_500m', 'Mall_Within_1km', 'Mall_Within_2km', 
                    'Hawker_Within_500m', 'Hawker_Within_1km', 'Hawker_Within_2km']
    for col in cols_to_zero:
        if col in df.columns:
            df[col] = df[col].fillna(0)
            
    # For distance, fill with a large number or median
    if 'Mall_Nearest_Distance' in df.columns:
        df['Mall_Nearest_Distance'] = df['Mall_Nearest_Distance'].fillna(df['Mall_Nearest_Distance'].max() * 2)

    # Dropping original date and non-numeric columns that might be hard to encode or redundant
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    return df

# Apply preprocessing
train_df = preprocess(train)
test_df = preprocess(test)

# Categorical encoding
cat_cols = train_df.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    # Combine train and test to ensure all labels are covered
    combined = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
    le.fit(combined)
    train_df[col] = le.transform(train_df[col].astype(str))
    test_df[col] = le.transform(test_df[col].astype(str))

# Prepare features and target
X = train_df.drop(columns=['resale_price', 'id'])
y = train_df['resale_price']
X_test = test_df.drop(columns=['id'])

# Train-test split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42)

# Model
model = LGBMRegressor(n_estimators=1000, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[]) # LGBM 4.x uses callbacks for early stopping if needed, or just fit

# Validation score
preds_val = model.predict(X_val)
rmse = np.sqrt(mean_squared_error(y_val, preds_val))
print(f"Validation RMSE: {rmse}")

print("X_test shape before prediction:", X_test.shape)
# Predict on test set
test_preds = model.predict(X_test)
print("Test predictions shape:", test_preds.shape)

# Create submission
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

submission.to_csv('baseline_submission.csv', index=False)
print("Submission saved to baseline_submission.csv")
