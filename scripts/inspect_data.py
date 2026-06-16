import pandas as pd

df = pd.read_csv(
    "data/python_questions.csv",
    encoding="latin1",
    nrows=5
)

print("Columns:")
print(df.columns.tolist())

print("\nShape:")
print(df.shape)

print("\nFirst Title:")
print(df.iloc[0]["Title"])