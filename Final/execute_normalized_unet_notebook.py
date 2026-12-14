"""Execute the new notebook with this Python interpreter, saving cell outputs."""
import argparse
import json
import os
from pathlib import Path
import sys
import asyncio

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "smoke"), default="smoke")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--recompute-inference", action="store_true", help="Ignore saved prediction journals")
    args = parser.parse_args()
    os.environ["FILAMENT_UNET_MODE"] = args.mode
    os.environ["FILAMENT_UNET_EPOCHS"] = str(args.epochs)
    if args.recompute_inference:
        os.environ["FILAMENT_UNET_REUSE_PREDICTIONS"] = "0"
    output_root = ROOT / "processed_images" / ("normalized_unet_multiview_" + args.mode)
    kernel_root = output_root / "jupyter"
    kernel = kernel_root / "kernels" / "filament-current-python"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Filament current Python", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    source = ROOT / "solar-filament-normalized-three-level-unet.ipynb"
    destination = (output_root / "smoke-executed.ipynb") if args.mode == "smoke" else source
    nb = nbformat.read(source, as_version=4)

    def save_cell(cell=None, cell_index=None, **kwargs):
        nbformat.write(nb, destination)
        print(f"Saved cell {cell_index}: {cell.metadata.get('tags', [])}", flush=True)

    client = NotebookClient(nb, timeout=None, kernel_name="filament-current-python",
                            resources={"metadata": {"path": str(ROOT)}},
                            on_cell_executed=save_cell)
    try:
        client.execute()
    finally:
        nbformat.write(nb, destination)
    print("Executed notebook:", destination, flush=True)


if __name__ == "__main__":
    main()
