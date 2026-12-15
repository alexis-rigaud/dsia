from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import pandas as pd
import soundfile as sf
import torch

N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 64

df = pd.read_csv("data/raw/ESC-50-master/meta/esc50.csv")
dog_clips = df[df["category"] == "dog"]
filename = dog_clips["filename"].iloc[0]
audio_path = Path("data/raw/ESC-50-master/audio") / filename

samples, sample_rate = sf.read(audio_path, dtype="float32")

# Compute a power spectrogram and combine FFT bins into mel bands.
mel_power = librosa.feature.melspectrogram(
    y=samples,
    sr=sample_rate,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    power=2.0,
    center=True,
)

# Use a fixed power reference; these values are not calibrated SPL.
log_mel = librosa.power_to_db(mel_power, ref=1.0, top_db=None)
x = torch.from_numpy(log_mel)
x = x.unsqueeze(0).unsqueeze(0)
print("CNN input shape:", x.shape)

print("Filename:", filename)
print("Sample rate:", sample_rate)
print("Log-mel shape:", log_mel.shape)

"""
fig, ax = plt.subplots(figsize=(10, 4))
image = librosa.display.specshow(
    log_mel,
    sr=sample_rate,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="mel",
    ax=ax,
)
ax.set_title(filename)
fig.colorbar(image, ax=ax, label="Power (dB, ref=1)")
fig.tight_layout()
plt.show()
"""

# we build the NN and run it over one data

from torch import nn

torch.manual_seed(0)

conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
y = conv(x)
print("After convolution:", y.shape)

relu = nn.ReLU()
z = relu(y)

print("After ReLU:", z.shape)
print("Minimum value:", z.min().item())

pool = nn.MaxPool2d(kernel_size=2)
p = pool(z)

print("After pooling:", p.shape)

conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
q = conv2(p)

print("After second convolution:", q.shape)
print("Filter weights:", conv2.weight.shape)

r = relu(q)

average = nn.AdaptiveAvgPool2d((1, 1))
pooled = average(r)

print("After average pooling:", pooled.shape)

flatten = nn.Flatten()
features = flatten(pooled)

print("Feature vector shape:", features.shape)

classifier = nn.Linear(16, 50)
logits = classifier(features)

print("Class score shape:", logits.shape)

# Compare this clip's class scores with its known metadata label.
target = torch.tensor([int(dog_clips["target"].iloc[0])], dtype=torch.long)
criterion = nn.CrossEntropyLoss()
loss = criterion(logits, target)

print("Target class:", target.item())
print("Cross-entropy loss:", loss.item())

loss.backward()

print("Classifier gradients:", classifier.weight.grad.shape)
print("First convolution gradients:", conv.weight.grad.shape)

parameters = (
    list(conv.parameters())
    + list(conv2.parameters())
    + list(classifier.parameters())
)

optimizer = torch.optim.SGD(parameters, lr=0.001)

before = classifier.weight.detach().clone()
optimizer.step()

change = (classifier.weight.detach() - before).abs().max().item()
print("Largest classifier weight change:", change)