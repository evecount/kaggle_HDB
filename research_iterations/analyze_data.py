import pandas as pd

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nTrain columns:", train.columns.tolist())
print("\nNull values in train:\n", train.isnull().sum()[train.isnull().sum() > 0])
print("\nNull values in test:\n", test.isnull().sum()[test.isnull().sum() > 0])
