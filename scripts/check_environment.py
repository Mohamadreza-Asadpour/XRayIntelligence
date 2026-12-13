#!/usr/bin/env python3
"""Environment sanity check: python/deps/device/dirs/registry.

Usage: python scripts/check_environment.py
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import distributions
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED = ["torch", "torchvision", "fastapi", "sqlalchemy", "PIL", "cv2", "albumentations", "sklearn"]
CHECK_FILES = [
    "configs/models/registry.json",
    "configs/labels/chestxray14.yaml",
    "app/main.py",
    "training/train.py",
    "training/experiments/exp_smoke_synthetic.yaml",
]


def main() -> None:
    report: dict = {"python": sys.version.split()[0]}
    missing = []
    for module in REQUIRED:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    report["required_modules_ok"] = not missing
    report["missing"] = missing

    import torch

    report["torch"] = torch.__version__
    report["cuda_available"] = torch.cuda.is_available()
    report["cpu_count"] = __import__("os").cpu_count()

    report["missing_files"] = [f for f in CHECK_FILES if not (PROJECT_ROOT / f).is_file()]
    report["files_ok"] = not report["missing_files"]

    report["installed_packages"] = sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions()
        if d.metadata.get("Name", "").lower() in {
            "torch", "torchvision", "fastapi", "uvicorn", "sqlalchemy", "pydantic",
            "numpy", "pandas", "scikit-learn", "opencv-python-headless", "pillow",
            "albumentations", "pytest", "httpx",
        }
    )

    ok = report["required_modules_ok"] and report["files_ok"]
    report["status"] = "ok" if ok else "degraded"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
