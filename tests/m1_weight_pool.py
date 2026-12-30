"""Opt-in V9/V5 integration test. Run on an idle SM120 GPU with the patched CUDA build."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(exe, models, model_path, folder, ctx, pooled):
    # In the 1M configuration, >32K crosses the segmented attention threshold.
    # The short generation exercises the independent LM head and DFlash after the pool.
    long = ctx == 1048576
    name = ("pool" if pooled else "control") if long else "fallback"
    dest = folder / name
    dest.mkdir()
    rng = random.Random(42)
    tokens = [rng.randrange(100, 10000) for _ in range(36880)]
    jobs = [dict(id="warm", prompt_ids=[42], gen=1, tf=0)]
    if long:
        jobs.extend([
            dict(id="scores", prompt_ids=tokens[:36864], cont_ids=tokens[-16:], gen=0, tf=16),
            dict(id="decode", prompt_ids=tokens[:4097], gen=24, tf=0),
        ])
    source = dest / "jobs.jsonl"
    source.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="ascii")
    args = [
        str(exe), "--model", str(model_path),
        "--draft", str(models / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
        "--mmproj", str(models / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
        "--vision-mode", "cpu", "--ctx", str(ctx), "--kv", "nvfp4_v2" if long else "nvfp4",
        "--kv-swa", "q8_0", "--prefill-chunk", "512" if long else "1024",
        "--elastic", "1", "--kv-init", "65536", "--host-selector", "1",
        "--cpu-ffn", "0", "--suffix", "1", "--jobs", str(source), "--jobs-out", str(dest),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GLIMMER_")}
    env.update(GLIMMER_S1_LUT="1", GLIMMER_S2_PAIR="1", GLIMMER_S4_GLOBAL="1")
    if pooled:
        env["GLIMMER_M1_POOL"] = "1"
    print("Running", name, flush=True)
    with (dest / "stderr.log").open("wb") as err, (dest / "stdout.log").open("wb") as out:
        subprocess.run(args, env=env, stdout=out, stderr=err, check=True)
    log = (dest / "stderr.log").read_text(encoding="utf-8", errors="replace")
    require(f"total={len(jobs)} ok={len(jobs)} failed=0 nan=0" in
            (dest / "stdout.log").read_text(encoding="utf-8", errors="replace"), name)
    require(("[m1] pooled target weights:" in log) == (pooled and long), log)
    if not long:
        require("[m1] inactive:" in log, log)
        return
    for marker in [
        r"res=13/13,host_mib=0\.0", r"chunk=512 ", r"draft=1", r"cpu_ffn=0/",
        r"\[s1\] completed eligible projections: [1-9]", r"\[s2\] mode=1 pairs=[1-9]",
        r"\[s4\] ready=1 single=[1-9]\d* segmented=[1-9]",
    ]:
        require(re.search(marker, log), f"Missing {marker} in {name}\n{log}")
    scores = (dest / "scores.tf.bin").read_bytes()
    require(struct.unpack_from("<ii", scores) == (16, 64) and
            len(scores) == 8 + 16 * (64 * 8 + 4), "Missing teacher-forced data")
    decoded = json.loads((dest / "decode.gen.json").read_text(encoding="ascii"))
    require(decoded["gen_ids"] and decoded["drafts_offered"] > 0, str(decoded))
    return scores, decoded["gen_ids"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT / "build/strata/Release/strata-glimmer.exe")
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--model-file", type=str, default="muse-glimmer-1.5-pyrin-custom-v9.gguf",
                   help="Target GGUF filename under --models (or absolute path; falls back to V5 if default is absent)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    models_dir = args.models.resolve()
    model_path = Path(args.model_file)
    if not model_path.is_absolute():
        model_path = models_dir / args.model_file
        if not model_path.is_file() and args.model_file == "muse-glimmer-1.5-pyrin-custom-v9.gguf":
            v5_fallback = models_dir / "muse-glimmer-1.5-pyrin-custom-v5.gguf"
            if v5_fallback.is_file():
                model_path = v5_fallback
    model_path = model_path.resolve()
    dest = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="m1-glimmer-"))
    dest.mkdir(parents=True, exist_ok=True)
    print("Model:", model_path, flush=True)
    print("Logs in", dest, flush=True)
    control = run(args.exe.resolve(), models_dir, model_path, dest, 1048576, False)
    pooled = run(args.exe.resolve(), models_dir, model_path, dest, 1048576, True)
    require(control[0] == pooled[0], "Teacher-forced IDs, logits or logsumexp changed")
    require(control[1] == pooled[1], "Greedy decode changed")
    run(args.exe.resolve(), models_dir, model_path, dest, 524288, True)
    print(f"PASS: {model_path.name} teacher-forced top-64, greedy DFlash and 512K fallback")


if __name__ == "__main__":
    main()
