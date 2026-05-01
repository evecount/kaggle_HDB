import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
import matplotlib.pyplot as plt

# Load preprocessed data from v4 logic
train = pd.read_csv('train.csv', low_memory=False)
test = pd.read_csv('test.csv', low_memory=False)

def preprocess(df, train_ref=None):
    df = df.copy()
    df['grid_id'] = df['Latitude'].round(3).astype(str) + "_" + df['Longitude'].round(3).astype(str)
    df['dist_to_cbd'] = 0 # Dummy for now
    df['remaining_lease'] = 99 - (df['Tranc_Year'] - df['lease_commence_date'])
    if train_ref is not None:
        for col in ['town', 'flat_type']:
            mapping = train_ref.groupby(col)['resale_price'].mean()
            df[f'{col}_target_enc'] = df[col].map(mapping)
    drop_cols = ['Tranc_YearMonth', 'address', 'block', 'street_name', 'postal', 'planning_area', 
                 'mrt_name', 'bus_stop_name', 'pri_sch_name', 'sec_sch_name']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

train_df = preprocess(train, train)
test_df = preprocess(test, train)

# Categorical encoding
from sklearn.preprocessing import LabelEncoder
cat_cols = train_df.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_df[col], test_df[col]]).astype(str))
    train_df[col] = le.transform(train_df[col].astype(str))

X = train_df.drop(columns=['resale_price', 'id'])
y = train_df['resale_price']

model = LGBMRegressor(n_estimators=500, learning_rate=0.1, random_state=42)
model.fit(X, y)

# Get feature importance
importance = pd.DataFrame({'feature': X.columns, 'importance': model.feature_importances_})
importance = importance.sort_values('importance', ascending=False)
print(importance.head(20))
