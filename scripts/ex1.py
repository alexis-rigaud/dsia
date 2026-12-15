import pandas as pd

df = pd.read_csv("data/raw/ESC-50-master/meta/esc50.csv")

# display file + tag
print(df[["filename", "category"]].head())

# display files per tags
print(df["category"].value_counts())