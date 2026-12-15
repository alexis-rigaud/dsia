"""Run Exercise 8 on the locally built OpenCL backend."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build/opencl"))
import pytorch_ocl  # Registers the ocl device before training starts.
import ex8

if __name__ == "__main__":
    ex8.main(
        device="ocl:0",
        checkpoint_path=Path("models/esc50_cnn_v2_opencl.pt"),
        history_path=Path("reports/ex8_opencl_history.csv"),
    )
