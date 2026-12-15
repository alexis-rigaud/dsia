from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
SAMPLE_RATE = 44100
N_SAMPLES = 5 * SAMPLE_RATE
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 64
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH
N_CLASSES = 50
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

AUDIO_DIR = Path("data/raw/ESC-50-master/audio")
MANIFEST_PATH = Path("data/processed/esc50_splits.csv")
CHECKPOINT_PATH = Path("models/esc50_cnn_v2.pt")
HISTORY_PATH = Path("reports/ex8_v2_history.csv")


def load_features(rows, split_name):
    """Compute each selected clip once and keep its spectrogram in RAM."""
    print(f"Loading {split_name}: {len(rows)} clips", flush=True)
    images = np.empty((len(rows), 1, N_MELS, N_FRAMES), dtype=np.float32)
    # Small mel matrix products run efficiently with one BLAS thread.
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
            images[position, 0] = log_mel
    labels = torch.tensor(rows["target"].to_numpy(), dtype=torch.long)
    return torch.from_numpy(images), labels


def make_model():
    """Three convolution blocks, followed by a 50-class classifier."""
    model = nn.Sequential(
        # Batch normalization supplies a bias, so convolutions omit theirs.
        nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
        # PyTorch weights new statistics by 0.1; Keras retains old ones by 0.9.
        nn.BatchNorm2d(16, momentum=0.1, eps=1e-5),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(32, momentum=0.1, eps=1e-5),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64, momentum=0.1, eps=1e-5),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(64, N_CLASSES),
    )
    # Xavier uniform is the Glorot uniform initialization used in Exercise 9.
    for layer in model:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return model


def evaluate(model, loader, criterion):
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main(device="cpu", *, checkpoint_path=CHECKPOINT_PATH, history_path=HISTORY_PATH):
    torch.manual_seed(SEED)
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

    # Same scalar statistics and float64 accumulation as Exercise 9.
    train_values = train_x.numpy()
    mean = torch.tensor(train_values.mean(dtype=np.float64), dtype=train_x.dtype)
    variance = max(float(train_values.var(dtype=np.float64)), 1e-12)
    std = torch.tensor(variance, dtype=train_x.dtype).sqrt()
    train_x.sub_(mean).div_(std)
    validation_x.sub_(mean).div_(std)
    train_loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(
        TensorDataset(validation_x, validation_y), batch_size=BATCH_SIZE,
    )
    model = make_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8,
    )
    class_names = (
        manifest.drop_duplicates("target").sort_values("target")["category"].tolist()
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    print("Training device:", device, flush=True)
    best_loss = float("inf")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
        train_loss = total_loss / len(train_y)
        train_accuracy = correct / len(train_y)
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, criterion,
        )
        # Match Keras CSVLogger: zero-based epoch index and the same column names.
        history.append(dict(
            epoch=epoch - 1, accuracy=train_accuracy, loss=train_loss,
            val_accuracy=validation_accuracy, val_loss=validation_loss,
        ))
        pd.DataFrame(history).to_csv(history_path, index=False)
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save({
                "architecture": "cnn_v2",
                # Save portable tensors: this backend cannot reload OCL storage.
                "model_state_dict": {
                    name: value.detach().cpu() for name, value in model.state_dict().items()
                },
                "normalization_mean": mean,
                "normalization_std": std,
                "preprocessing": dict(
                    sample_rate=SAMPLE_RATE, n_samples=N_SAMPLES, n_fft=N_FFT,
                    hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0,
                    center=True, ref=1.0, top_db=None,
                ),
                "class_names": class_names,
                "epoch": epoch,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "device": device,
            }, checkpoint_path)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss {train_loss:.4f}, accuracy {train_accuracy:.1%} | "
            f"val loss {validation_loss:.4f}, accuracy {validation_accuracy:.1%}",
            flush=True,
        )

    print("Saved best model:", checkpoint_path)
    print("Saved learning history:", history_path)


if __name__ == "__main__":
    main()
