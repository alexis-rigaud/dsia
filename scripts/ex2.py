import pandas as pd

df = pd.read_csv("data/raw/ESC-50-master/meta/esc50.csv")

dog_clips = df[df["category"] == "dog"]

#display 5 files
print(dog_clips[["filename", "category"]].head())

#disp all
print(dog_clips[["filename", "category"]])
print("Number of dog clips:", len(dog_clips))

# get first file
filename = dog_clips["filename"].iloc[0]
print(filename)