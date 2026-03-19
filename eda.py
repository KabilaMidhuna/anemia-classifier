import pandas as pd

df = pd.read_csv("data/anemia.csv")

print(f"✅ Shape     : {df.shape}")
print(f"✅ Columns   : {df.columns.tolist()}")
print(f"\n✅ First 5 rows:")
print(df.head())

print(f"\n✅ Class Distribution:")
target_col = df.columns[-1]
print(df[target_col].value_counts())

print(f"\n✅ Missing Values:")
print(df.isnull().sum())