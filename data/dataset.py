import pandas as pd

df = pd.read_csv("data/clima_lluvia.csv", encoding="latin-1")
print(len(df))
print(df["lluvia"].value_counts())