"""Execute the complete notebook in the repository's native preprocessing venv."""
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
os.environ["IPYTHONDIR"] = str(WORKSPACE / "notebook_runs/postfilter_ipython")
JUPYTER_DATA = WORKSPACE / "notebook_runs/postfilter_jupyter"
kernel_dir = JUPYTER_DATA / "kernels/python3"
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir / "kernel.json").write_text(json.dumps({
    "argv": [str(WORKSPACE / ".venv/Scripts/python.exe"), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Native preprocessing Python", "language": "python"}), encoding="utf-8")
os.environ["JUPYTER_PATH"] = str(JUPYTER_DATA)

import nbformat
from nbclient import NotebookClient
from build_postfilter_notebook import build

path = build()
notebook = nbformat.read(path, as_version=4)
started = time.perf_counter()


def save_progress(cell, cell_index, **kwargs):
    nbformat.write(notebook, path)
    print(f"Saved cell {cell_index}, elapsed {time.perf_counter()-started:.1f}s", flush=True)


client = NotebookClient(notebook, timeout=7200, kernel_name="python3",
                        resources={"metadata": {"path": str(ROOT)}},
                        on_cell_executed=save_progress,
                        record_timing=True)
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
print(f"Completed {path} in {time.perf_counter()-started:.1f}s", flush=True)
