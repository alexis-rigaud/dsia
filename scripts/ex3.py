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

print("Array shape:", samples.shape)
print("Sample rate:", sample_rate)

time = np.arange(len(samples)) / sample_rate

plt.plot(time, samples)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title(filename)
plt.grid(True, alpha=0.3)
plt.show()

