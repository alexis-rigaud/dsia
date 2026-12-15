from pathlib import Path

import pandas as pd
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/ESC-50-master/meta/esc50.csv")

dog_clips = df[df["category"] == "dog"]

filename = dog_clips["filename"].iloc[0]

audio_path = Path("data/raw/ESC-50-master/audio") / filename

samples, sample_rate = sf.read(audio_path)
time = samples.shape[0] / sample_rate

print("time", time)


rms = np.sqrt(np.mean(samples ** 2))
peak = np.max(np.abs(samples))

print("RMS:", rms)
print("Peak:", peak)