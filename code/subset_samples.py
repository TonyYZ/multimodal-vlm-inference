"""Keep the first N samples (pseudo-participants) of sampled rating files, so that prompt versions run
with different sample counts are compared at the same n.

Usage: python code/subset_samples.py N OUT_DIR FILE [FILE ...]
Writes OUT_DIR/<name with _n99 replaced by _n{N}>.
"""
import json
import sys
from pathlib import Path


def main():
    n, out = int(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for path in map(Path, sys.argv[3:]):
        rows = [line for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line)["sample"] < n]
        target = out / path.name.replace("_n99", f"_n{n}")
        target.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"{target}: {len(rows)} rows")


if __name__ == "__main__":
    main()
