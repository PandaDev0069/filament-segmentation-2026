"""Execute sequentially, checkpointing the new notebook after every cell."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    os.environ["FILAMENT_STRUCTURE_MODE"] = args.mode
    os.environ["FILAMENT_STRUCTURE_EPOCHS"] = str(args.epochs)
    out = ROOT / "processed_images" / ("structure_controlled_"+args.mode)
    kernel_root = out / "jupyter"
    kernel = kernel_root / "kernels/filament-structure-python"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                        "display_name": "Filament structure Python", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(kernel_root)+os.pathsep+os.environ.get("JUPYTER_PATH", "")
    path = ROOT / "solar-filament-structure-controlled-experiments.ipynb"
    nb = nbformat.read(path, as_version=4)
    destination = path if args.mode == "full" else out / "smoke-executed.ipynb"
    def save(cell=None, cell_index=None, **kwargs):
        nbformat.write(nb, destination)
        print(f"Saved cell {cell_index}: {cell.metadata.get('tags', [])}", flush=True)
    client = NotebookClient(nb, timeout=None, kernel_name="filament-structure-python",
            resources={"metadata": {"path": str(ROOT)}}, on_cell_executed=save)
    try:
        client.execute()
    finally:
        nbformat.write(nb, destination)
    print("Executed:", destination, flush=True)


if __name__ == "__main__":
    main()
