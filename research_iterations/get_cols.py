import pandas as pd
train = pd.read_csv('train.csv', nrows=1)
with open('columns.txt', 'w') as f:
    f.write('\n'.join(train.columns.tolist()))
print("Columns saved to columns.txt")
