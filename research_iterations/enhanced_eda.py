import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
train = pd.read_csv('train.csv')

# 1. Target Distribution
plt.figure(figsize=(10, 6))
sns.histplot(train['resale_price'], kde=True)
plt.title('Distribution of Resale Price')
plt.savefig('price_dist.png')
print("Saved price_dist.png")

# 2. Correlation with numerical features
numerical_cols = train.select_dtypes(include=[np.number]).columns
corr = train[numerical_cols].corr()['resale_price'].sort_values(ascending=False)
print("\nTop Correlations with Resale Price:")
print(corr.head(15))
print(corr.tail(5))

# 3. Storey Range Analysis
print("\nStorey Range Unique Values:")
print(train['storey_range'].unique())

# 4. Town vs Price
plt.figure(figsize=(15, 8))
sns.boxplot(x='town', y='resale_price', data=train)
plt.xticks(rotation=90)
plt.title('Town vs Resale Price')
plt.savefig('town_price.png')
print("Saved town_price.png")

# 5. Area vs Price
plt.figure(figsize=(10, 6))
sns.scatterplot(x='floor_area_sqm', y='resale_price', data=train, alpha=0.1)
plt.title('Floor Area vs Resale Price')
plt.savefig('area_price.png')
print("Saved area_price.png")
