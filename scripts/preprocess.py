from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gpt_small.data import preprocess_text


def main() -> None:
    input_path = REPO_ROOT / "data" / "raw" / "input.txt"
    out_dir = REPO_ROOT / "data" / "processed"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing dataset at {input_path}. Run fetch script first.")

    preprocess_text(input_path=input_path, output_dir=out_dir)
    print(f"Wrote processed artifacts to {out_dir}")


if __name__ == "__main__":
    main()
