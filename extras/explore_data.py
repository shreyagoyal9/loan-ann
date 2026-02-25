import pandas as pd

train = pd.read_csv("data/train.csv")

print("First 5 rows:\n", train.head())
print("\nSummary info:")
print(train.info())
print("\nMissing values:\n", train.isnull().sum())
