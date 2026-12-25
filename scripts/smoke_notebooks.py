"""Run bounded teaching notebook smoke tests in fresh, real Jupyter kernels.

This is active-tutorial compatibility testing, never scientific replication.
The checked-in notebooks and their retained evidence are read-only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "01_intuition.ipynb",
    "15_lehami_symplectic_dynamics.ipynb",
    "18_qantara_three_inference_modes.ipynb",
)
KERNEL = "jepa-ci-smoke"


def main() -> None:
    # A disposable kernelspec explicitly points at this locked interpreter.
    # CPU-only, bounded, no checkpoints/datasets/network fetches.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with TemporaryDirectory(prefix="jepa-notebook-smoke-") as directory:
        temporary = Path(directory)
        jupyter_path = temporary / "jupyter"
        kernel_dir = jupyter_path / "kernels" / KERNEL
        kernel_dir.mkdir(parents=True)
        (kernel_dir / "kernel.json").write_text(
            json.dumps({
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "JEPA locked smoke Python",
                "language": "python",
            }),
            encoding="utf-8",
        )
        old = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = str(jupyter_path) + (os.pathsep + old if old else "")
        try:
            for name in NOTEBOOKS:
                source = ROOT / "notebooks" / name
                original = source.read_bytes()
                nb = nbformat.reads(original.decode("utf-8"), as_version=4)
                if name == NOTEBOOKS[0]:
                    # Change only the in-memory copy. Fail closed if lesson
                    # parameters change, rather than accidentally run long training.
                    old_setting = "NUM_EPOCHS = 1500"
                    cells = [
                        cell for cell in nb.cells
                        if cell.cell_type == "code" and old_setting in cell.source
                    ]
                    if len(cells) != 1 or cells[0].source.count(old_setting) != 1:
                        raise RuntimeError("Notebook 01 epoch override no longer matches exactly")
                    cells[0].source = cells[0].source.replace(old_setting, "NUM_EPOCHS = 1")
                # A real kernel, fresh for every notebook, with scratch cwd.
                # The notebook is never serialized or persisted.
                client = NotebookClient(
                    nb, timeout=120, kernel_name=KERNEL, allow_errors=False,
                    resources={"metadata": {"path": directory}},
                )
                client.execute()
                if source.read_bytes() != original:
                    raise RuntimeError(f"Source notebook changed: {source}")
                count = sum(cell.cell_type == "code" for cell in nb.cells)
                print(f"PASS {name}: {count} code cells; source unchanged", flush=True)
        finally:
            if old is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = old


if __name__ == "__main__":
    main()
