# DSIA — Environmental sound classification

The exercises use [ESC-50](https://github.com/karolpiczak/ESC-50), a dataset
of 2,000 five-second WAV clips across 50 sound classes. Run all commands from
the repository root.

## Install ESC-50

You need `curl`, `unzip` and about 1.5 GiB of free space for the archive and
extracted files. If you already have `data/raw/ESC-50-master/`, skip to
[Verify the installation](#verify-the-installation).

```bash
mkdir -p data/raw data/processed
curl -fL https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip \
  -o data/raw/ESC-50.zip
unzip -qn data/raw/ESC-50.zip -d data/raw/
```

The archive already contains the `ESC-50-master` directory. Extract it directly
into `data/raw/` so the scripts find these paths.

```text
data/raw/ESC-50-master/
├── audio/          # One WAV file per clip
└── meta/
    └── esc50.csv   # Filenames, labels, source IDs and folds
```

Keep the original WAVs and metadata unchanged. Git ignores both `data/raw/`
and `data/processed/`.

## Verify the installation

Use Python 3 with pandas installed. This check matches the CSV entries to
the files on disk without loading the audio.

```bash
python3 - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("data/raw/ESC-50-master")
clips = pd.read_csv(root / "meta/esc50.csv")
assert len(clips) == clips["filename"].nunique() == 2000
assert clips["category"].nunique() == 50
missing = [name for name in clips["filename"] if not (root / "audio" / name).is_file()]
assert not missing, f"{len(missing)} missing WAVs, including {missing[0]}"
print("Found all 2,000 WAV files across 50 classes.")
PY
```

## Run the exercises

Run `python3 scripts/ex1.py` to preview the labels and counts. Each class
should have 40 clips.

Before training in exercises 8–11, generate the split file once.

```bash
python3 scripts/ex7.py
```

This writes `data/processed/esc50_splits.csv` with 1,200 training clips,
398 validation clips and 400 held-out test clips. Two validation clips
are marked `excluded` because they share source recordings with the test set.
See [TRAINING.md](TRAINING.md) for the exercise notes and results.
