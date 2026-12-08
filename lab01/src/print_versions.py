"""Environment inventory utility for Lab 01 (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import platform
from pathlib import Path

PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "torch",
    "torchvision",
    "torchinfo",
    "thop",
    "psutil",
    "joblib",
)


def collect_versions() -> list[str]:
    """Return formatted runtime and library version lines."""
    lines = [f"Python version: {platform.python_version()}"]
    for pkg in PACKAGES:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
        except ImportError:
            ver = "not installed"
        lines.append(f"{pkg}: {ver}")
    return lines


def main() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    lines = collect_versions()
    output_text = "\n".join(lines) + "\n"
    (results_dir / "versions.txt").write_text(output_text, encoding="utf-8")
    print(output_text, end="")


if __name__ == "__main__":
    main()
