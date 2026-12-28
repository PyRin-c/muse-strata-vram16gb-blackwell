"""Compare two aligned V5 vision probe outputs without loading a language model."""
import argparse
from pathlib import Path

import numpy as np


def features(path):
    if path.stat().st_size == 0 or path.stat().st_size % (6656 * 4):
        raise ValueError(f"Invalid V5 float32 embedding file: {path}")
    return np.memmap(path, mode="r", dtype="<f4").reshape(-1, 6656)


def compare(ref, candidate):
    x, y = features(ref), features(candidate)
    if x.shape != y.shape:
        raise ValueError(f"Token counts differ: {len(x)} vs {len(y)}")
    cosines = []
    identical = True
    for start in range(0, len(x), 128):
        a, b = (z[start : start + 128].astype(np.float64) for z in (x, y))
        identical &= np.array_equal(a, b)
        scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        if not np.isfinite(scale).all() or np.any(scale == 0):
            raise ValueError("Non-finite or zero-length token")
        cosines.extend(np.einsum("ij,ij->i", a, b) / scale)
    return len(x), np.mean(cosines), np.percentile(cosines, 1), identical


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("outputs", type=Path, nargs="+")
    parser.add_argument("--require-equal", action="store_true")
    args = parser.parse_args()
    for output in args.outputs:
        n, mean, p01, equal = compare(args.reference, output)
        print(f"{output.name} tokens={n} mean={mean:.6f} p01={p01:.6f} equal={equal}")
        if args.require_equal and not equal:
            raise SystemExit(1)
