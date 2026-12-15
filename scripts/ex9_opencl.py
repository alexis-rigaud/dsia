"""Run Exercise 9 on the locally built OpenCL backend."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build/opencl"))
import pytorch_ocl  # Registers the ocl device before Keras is imported.
import ex9

if __name__ == "__main__":
    ex9.main(
        device="ocl:0",
        checkpoint_path=Path("models/esc50_keras_opencl.keras"),
        metadata_path=Path("models/esc50_keras_opencl_metadata.json"),
        history_path=Path("reports/ex9_opencl_history.csv"),
    )
