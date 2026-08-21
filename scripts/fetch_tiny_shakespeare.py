from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_path = repo_root / "data" / "raw" / "input.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"Data already present: {out_path}")
        return
    print(f"Downloading tiny Shakespeare to {out_path}...")
    urlretrieve(URL, out_path)
    print("Done.")


if __name__ == "__main__":
    main()
