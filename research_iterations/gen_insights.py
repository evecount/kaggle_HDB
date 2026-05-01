import pandas as pd
import numpy as np

print("Generating Neighborhood Insights...")
train = pd.read_csv('train.csv', low_memory=False)

# Group by planning_area to find 'Luxury vs Value' hubs
stats = train.groupby('planning_area').agg({
    'resale_price': ['mean', 'count', 'std'],
    'floor_area_sqm': 'mean',
    'hdb_age': 'mean'
}).reset_index()

stats.columns = ['planning_area', 'avg_price', 'sales_volume', 'price_volatility', 'avg_sqm', 'avg_age']
stats['price_per_sqm'] = stats['avg_price'] / stats['avg_sqm']

# Sort by price per sqm
stats = stats.sort_values('price_per_sqm', ascending=False)

# Save as a JSON for the 'Semantic Atlas' or UI use
stats.to_json('neighborhood_insights.json', orient='records', indent=2)
print("Saved neighborhood_insights.json")

# Generate a markdown summary
with open('NEIGHBORHOOD_REPORT.md', 'w') as f:
    f.write("# HDB Semantic Atlas: Neighborhood Insights\n\n")
    f.write("This report aggregates the 'vibe' of different planning areas to inform the Unity OS Functional Grids.\n\n")
    f.write(stats.head(10).to_string(index=False))
    f.write("\n\n*Generated for Phase 4: Adaptive Grid Leveling*")
