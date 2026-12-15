import json
import os
from pathlib import Path

# Keras supplies the model/training API; PyTorch supplies the compute backend.
os.environ["KERAS_BACKEND"] = "torch"

import keras
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from keras import layers
from threadpoolctl import threadpool_limits

SEED = 0
SAMPLE_RATE = 44100
N_SAMPLES = 5 * SAMPLE_RATE
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 64
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH
N_CLASSES = 50
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 10
LEARNING_RATE = 0.001

AUDIO_DIR = Path("data/raw/ESC-50-master/audio")
MANIFEST_PATH = Path("data/processed/esc50_splits.csv")
CHECKPOINT_PATH = Path("models/esc50_keras.keras")
METADATA_PATH = Path("models/esc50_keras_metadata.json")
HISTORY_PATH = Path("reports/ex9_history.csv")


def load_features(rows, split_name):
    """Compute each selected clip once and keep its spectrogram in RAM."""
    print(f"Loading {split_name}: {len(rows)} clips", flush=True)
    # Keras uses channels last: [clips, frequency, time, channels].
    images = np.empty((len(rows), N_MELS, N_FRAMES, 1), dtype=np.float32)
    with threadpool_limits(limits=1, user_api="blas"):
        for position, filename in enumerate(rows["filename"]):
            samples, sample_rate = sf.read(AUDIO_DIR / filename, dtype="float32")
            if (
                sample_rate != SAMPLE_RATE
                or samples.ndim != 1
                or len(samples) != N_SAMPLES
                or not np.isfinite(samples).all()
            ):
                raise ValueError(f"Expected finite 5-second mono 44.1 kHz audio: {filename}")
            mel_power = librosa.feature.melspectrogram(
                y=samples, sr=sample_rate, n_fft=N_FFT,
                hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0, center=True,
            )
            log_mel = librosa.power_to_db(mel_power, ref=1.0, top_db=None)
            if not np.isfinite(log_mel).all():
                raise ValueError(f"Nonfinite spectrogram: {filename}")
            images[position, :, :, 0] = log_mel
    return images, rows["target"].to_numpy(dtype=np.int64)


def make_model(mean, variance):
    """The Exercise 8 CNN, with fixed input normalization saved in the model."""
    return keras.Sequential([
        layers.Input(shape=(N_MELS, N_FRAMES, 1)),
        layers.Normalization(axis=None, mean=mean, variance=variance),
        layers.Conv2D(16, 3, padding="same", use_bias=False, kernel_initializer="glorot_uniform"),
        # Keras retains old statistics by 0.9; PyTorch weights new ones by 0.1.
        layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding="same", use_bias=False, kernel_initializer="glorot_uniform"),
        layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", use_bias=False, kernel_initializer="glorot_uniform"),
        layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.GlobalAveragePooling2D(),
        layers.Dense(N_CLASSES, kernel_initializer="glorot_uniform"),  # Raw logits.
    ], name="esc50_cnn")


def main(
    device="cpu", *, checkpoint_path=CHECKPOINT_PATH,
    metadata_path=METADATA_PATH, history_path=HISTORY_PATH,
):
    keras.utils.set_random_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest = pd.read_csv(MANIFEST_PATH)
    train_rows = manifest[manifest["split"] == "train"]
    validation_rows = manifest[manifest["split"] == "validation"]
    test_rows = manifest[manifest["split"] == "test"]
    train_sources = set(train_rows["src_file"])
    validation_sources = set(validation_rows["src_file"])
    test_sources = set(test_rows["src_file"])
    assert train_sources.isdisjoint(validation_sources)
    assert train_sources.isdisjoint(test_sources)
    assert validation_sources.isdisjoint(test_sources)
    train_x, train_y = load_features(train_rows, "train")
    validation_x, validation_y = load_features(validation_rows, "validation")

    # Fit scalar normalization on training values only; apply it inside the model.
    mean = float(train_x.mean(dtype=np.float64))
    variance = max(float(train_x.var(dtype=np.float64)), 1e-12)
    # Initialize on CPU: the OpenCL backend has no torch.Generator support.
    with keras.device("cpu"):
        model = make_model(mean, variance)
    model.to(device)
    model.summary()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        class_names=manifest.drop_duplicates("target").sort_values("target")["category"].tolist(),
        preprocessing=dict(
            sample_rate=SAMPLE_RATE, n_samples=N_SAMPLES, n_fft=N_FFT,
            hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0,
            center=True, ref=1.0, top_db=None, data_format="channels_last",
        ),
        seed=SEED, batch_size=BATCH_SIZE, epochs=EPOCHS, learning_rate=LEARNING_RATE,
        device=device, early_stopping_patience=PATIENCE,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Training device:", device, flush=True)
    with keras.device(device):
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=LEARNING_RATE, beta_1=0.9, beta_2=0.999, epsilon=1e-8,
            ),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
            jit_compile=False,
        )
        history = model.fit(
            train_x, train_y,
            validation_data=(validation_x, validation_y),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            shuffle=True,
            callbacks=[
                keras.callbacks.ModelCheckpoint(
                    checkpoint_path, monitor="val_loss", mode="min", save_best_only=True,
                ),
                keras.callbacks.CSVLogger(history_path),
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", mode="min", patience=PATIENCE,
                    restore_best_weights=True, verbose=1,
                ),
            ],
            verbose=2,
        )
    metadata.update(
        epochs_completed=len(history.epoch),
        best_epoch=int(np.argmin(history.history["val_loss"])) + 1,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Saved best model (including normalization):", checkpoint_path)
    print("Saved class names and preprocessing settings:", metadata_path)
    print("Saved learning history:", history_path)


if __name__ == "__main__":
    main()
