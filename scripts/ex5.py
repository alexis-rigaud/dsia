from pathlib import Path

import pandas as pd
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/ESC-50-master/meta/esc50.csv")

dog_clips = df[df["category"] == "dog"]

audio_dir = Path("data/raw/ESC-50-master/audio")
features = dog_clips.copy()

for index, row in dog_clips.iterrows():
    samples, sample_rate = sf.read(audio_dir / row["filename"])

    features.loc[index, "duration_s"] = len(samples) / sample_rate
    features.loc[index, "rms"] = np.sqrt(np.mean(samples ** 2))
    features.loc[index, "peak"] = np.max(np.abs(samples))

print(features[["filename", "category", "duration_s", "rms", "peak"]].head())
print("Table shape:", features.shape)
print(features[["duration_s", "rms", "peak"]].describe())

# look RMS level
low_index = features["rms"].idxmin()
high_index = features["rms"].idxmax()

print(features.loc[
    [low_index, high_index],
    ["filename", "rms", "peak"]
])

print("Duplicate filenames:", features["filename"].duplicated().sum())

print("Missing measurements:")
print(features[["duration_s", "rms", "peak"]].isna().sum())

source_folds = features.groupby("src_file")["fold"].nunique()

print("Sources spanning multiple folds:", (source_folds > 1).sum())
features.to_csv("data/processed/dog_features.csv", index=False)