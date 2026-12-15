"""Classify ESC-50 sounds directly from waveform samples."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

import ex9
from keras import layers

SAMPLE_RATE = ex9.SAMPLE_RATE // 2
N_SAMPLES = ex9.N_SAMPLES // 2
EPOCHS = 20

CHECKPOINT_PATH = Path("models/esc50_waveform.keras")
METADATA_PATH = Path("models/esc50_waveform_metadata.json")
HISTORY_PATH = Path("reports/ex10_history.csv")


def load_waveforms(rows, split_name):
    print(f"Loading {split_name}: {len(rows)} waveforms", flush=True)
    # Keras Conv1D expects [clips, time samples, channels].
    waveforms = np.empty((len(rows), N_SAMPLES, 1), dtype=np.float32)
    for index, filename in enumerate(rows["filename"]):
        samples, sample_rate = sf.read(ex9.AUDIO_DIR / filename, dtype="float32")
        if (
            sample_rate != ex9.SAMPLE_RATE
            or samples.shape != (ex9.N_SAMPLES,)
            or not np.isfinite(samples).all()
        ):
            raise ValueError(f"Expected finite 5-second mono 44.1 kHz audio: {filename}")
        # Low-pass filter before decimating by two.
        waveforms[index, :, 0] = resample_poly(samples, up=1, down=2)
    return waveforms, rows["target"].to_numpy(dtype=np.int64)


def make_model(mean, variance, *, convolutions_per_block=1):
    if convolutions_per_block < 1:
        raise ValueError("Each block needs at least one convolution.")

    model = ex9.keras.Sequential([
        layers.Input(shape=(N_SAMPLES, 1)),
        layers.Normalization(axis=None, mean=mean, variance=variance),
    ], name="esc50_waveform")

    blocks = [(16, 64, 16), (32, 5, 1), (64, 9, 1)]
    for filters, first_kernel_size, first_stride in blocks:
        for depth in range(convolutions_per_block):
            if depth == 0:
                kernel_size, stride = first_kernel_size, first_stride
            else:
                # Extra convolutions keep the time resolution of the feature maps.
                kernel_size, stride = 3, 1
            model.add(layers.Conv1D(
                filters, kernel_size, strides=stride, padding="same", use_bias=False,
            ))
            model.add(layers.BatchNormalization(momentum=0.9, epsilon=1e-5))
            model.add(layers.ReLU())
        model.add(layers.MaxPooling1D(4))

    model.add(layers.GlobalAveragePooling1D())
    model.add(layers.Dense(ex9.N_CLASSES))
    return model


def main(
    *, convolutions_per_block=1, checkpoint_path=CHECKPOINT_PATH,
    metadata_path=METADATA_PATH, history_path=HISTORY_PATH,
):
    keras = ex9.keras
    keras.utils.set_random_seed(ex9.SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    manifest = pd.read_csv(ex9.MANIFEST_PATH)
    included = manifest[manifest["split"].isin(["train", "validation", "test"])]
    assert included.groupby("src_file")["split"].nunique().eq(1).all()
    train_x, train_y = load_waveforms(included[included["split"] == "train"], "train")
    val_x, val_y = load_waveforms(included[included["split"] == "validation"], "validation")

    mean = float(train_x.mean(dtype=np.float64))
    variance = max(float(train_x.var(dtype=np.float64)), 1e-12)
    with keras.device("cpu"):
        model = make_model(mean, variance, convolutions_per_block=convolutions_per_block)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=ex9.LEARNING_RATE, epsilon=1e-8),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
            jit_compile=False,
        )
        model.summary()

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history = model.fit(
            train_x, train_y,
            validation_data=(val_x, val_y),
            batch_size=ex9.BATCH_SIZE, epochs=EPOCHS, shuffle=True, verbose=2,
            callbacks=[
                keras.callbacks.ModelCheckpoint(
                    checkpoint_path, monitor="val_loss", mode="min", save_best_only=True,
                ),
                keras.callbacks.CSVLogger(history_path),
            ],
        )
        best_epoch = int(np.argmin(history.history["val_loss"])) + 1
        saved_model = keras.models.load_model(checkpoint_path)
        scores = saved_model.evaluate(val_x, val_y, batch_size=ex9.BATCH_SIZE, verbose=0, return_dict=True)

    metadata = dict(
        class_names=manifest.drop_duplicates("target").sort_values("target")["category"].tolist(),
        preprocessing=dict(
            source_sample_rate=ex9.SAMPLE_RATE, sample_rate=SAMPLE_RATE, n_samples=N_SAMPLES,
            resampling="scipy.signal.resample_poly(up=1, down=2)",
        ),
        convolutions_per_block=convolutions_per_block,
        seed=ex9.SEED, batch_size=ex9.BATCH_SIZE, epochs_completed=len(history.epoch),
        learning_rate=ex9.LEARNING_RATE, best_epoch=best_epoch, validation=scores,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved epoch {best_epoch} to {checkpoint_path}")
    print(f"Reloaded validation loss {scores['loss']:.4f}, accuracy {scores['accuracy']:.1%}")


if __name__ == "__main__":
    main()
