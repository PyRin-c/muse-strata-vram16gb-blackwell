"""Run one set of cold-input snapshots and summarize the paired layer timings."""
import argparse
import csv
import io
import os
from pathlib import Path
import statistics
import subprocess

from capture import BUILD


def run(folder, seg, repeats):
    paths = sorted(folder.glob("layer-*.bin"), key=lambda p: int(p.stem.split("-")[1]))
    if len(paths) != 13:
        raise ValueError("expected the 13 Global layers")
    env = dict(os.environ, GLIMMER_S4_GLOBAL="1")
    exe = BUILD / "bench.exe"
    subprocess.run([exe], env=env, check=True)
    text = subprocess.check_output([exe, str(seg), str(repeats), *paths], env=env, text=True)
    rows = list(csv.DictReader(io.StringIO(text)))
    if len(rows)!=len(paths):
        raise RuntimeError("missing layer measurements")
    out = folder / f"layers-{seg}.csv"
    out.write_text(text, encoding="utf-8")
    print(out)
    ms = {key:sum(float(r[key+"_ms"]) for r in rows) for key in ("s4","fp4","qres")}
    print("Sum of 13 layer medians (ms)", ms)
    for name in ("fp4","qres"):
        err = [float(r[name+"_rel_l2"]) for r in rows]
        cos = [float(r[name+"_cos"]) for r in rows]
        print(f"{name}: {ms['s4']/ms[name]:.3f}x, relative L2 median {statistics.median(err):.5f}, "
              f"max {max(err):.5f}, median cosine {statistics.median(cos):.6f}, min {min(cos):.6f}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--segment", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=9)
    args=parser.parse_args()
    run(args.folder,args.segment,args.repeats)
