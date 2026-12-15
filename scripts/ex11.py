"""Train a deeper waveform CNN with two convolutions per block."""
from pathlib import Path

import ex10


if __name__ == "__main__":
    ex10.main(
        convolutions_per_block=2,
        checkpoint_path=Path("models/esc50_waveform_deep.keras"),
        metadata_path=Path("models/esc50_waveform_deep_metadata.json"),
        history_path=Path("reports/ex11_history.csv"),
    )
