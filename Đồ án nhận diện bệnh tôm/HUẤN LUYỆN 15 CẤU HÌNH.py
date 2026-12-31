"""Entry point for three datasets and five architectures in PyCharm."""
from pathlib import Path
import subprocess
import sys

from shrimp_ml import runtime


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    python = root / ".venv/Scripts/python.exe"
    command = [str(python), "-B", "-u", str(root / "scripts/train_official_twenty.py"),
               "--active-three", *sys.argv[1:]]
    raise SystemExit(subprocess.call(command, cwd=root))
