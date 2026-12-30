"""Opt-in V9/V5 A/B verification & throughput benchmark for PASTree-16 (`--draft-tree pastree`).

Run on an idle SM120 GPU (e.g. RTX 5080 16 GB) after building `strata-glimmer`:
    python tests/pastree16_model_ab.py

What it verifies:
  1. Single-split (`GLIMMER_KV_SPLITS_T1=1`, `GLIMMER_KV_SPLITS_T16=1`) greedy & filtered-sampling
     parity between `--draft-tree chain` and `--draft-tree pastree`, plus `[pastree] active` &
     `tree_rounds > 0` instrumentation checks.
  2. Production SM120 configuration (`serve_512k` / `serve_1m` defaults: `nvfp4` / `nvfp4_v2`,
     `q8_0` SWA, `--host-selector 1`, `S1/S2/S4`) interleaved ABBA (`chain -> pastree -> pastree -> chain`)
     decode throughput (`tok/s`), round reduction, and mean accepted tokens per round (`tau`).
"""
import argparse
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def resolve_models_dir(requested: Path) -> Path:
    if requested.is_dir() and any(requested.glob("*.gguf")):
        return requested.resolve()
    fallback = Path("E:/git_repo/muse-strata-vram16gb-blackwell/models")
    if fallback.is_dir() and any(fallback.glob("*.gguf")):
        return fallback.resolve()
    return requested.resolve()


def find_default_models(models_dir: Path, model_file: str) -> tuple[Path, Path, Path | None]:
    model_path = Path(model_file)
    if not model_path.is_absolute():
        model_path = models_dir / model_file
        if not model_path.is_file() and model_file == "muse-glimmer-1.5-pyrin-custom-v9.gguf":
            v5 = models_dir / "muse-glimmer-1.5-pyrin-custom-v5.gguf"
            if v5.is_file():
                model_path = v5
    draft_path = models_dir / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    mmproj_path = models_dir / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
    require(model_path.is_file(), f"Target GGUF not found: {model_path}")
    require(draft_path.is_file(), f"DFlash-2 GGUF not found: {draft_path}")
    return model_path.resolve(), draft_path.resolve(), (mmproj_path.resolve() if mmproj_path.is_file() else None)


def try_load_tokenizer(exe: Path, model_path: Path, work_dir: Path):
    tok_dir = ROOT / "build" / "strata_tokenizer"
    if not (tok_dir / "vocab.json").is_file():
        tok_dir = work_dir / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(exe), "--export-tokenizer", str(model_path), str(tok_dir)], check=True)
    import sys
    for p in (ROOT / "vendor" / "Strata" / "terminal", ROOT / "vendor" / "Strata" / "terminal" / "tools"):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)
    import strata_tokenizer as ST  # type: ignore
    from serve.frontend import ChatTemplate  # type: ignore

    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m for m in (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n") if m]
    types = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8"))
    tcfg = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35",
                       tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))
    ct = ChatTemplate(tok_dir / "chat_template.jinja")
    return tok, ct


def encode_chat(tok, ct, user_content: str, effort: str = "low") -> list[int]:
    rendered = ct.render([{"role": "user", "content": user_content}],
                         add_generation_prompt=True, reasoning_effort=effort)
    return [int(x) for x in tok.encode(rendered, parse_special=True)]


def build_benchmark_cases(tok_bundle, gen_tokens: int, long_prompt_tokens: int) -> list[dict]:
    if tok_bundle is not None:
        tok, ct = tok_bundle
        prompts = [
            ("code_py_t0",
             "Write a clean, self-contained Python 3 implementation of an LRU cache using a doubly linked list "
             "and dictionary with O(1) get/put, type annotations, docstrings, and unit tests.",
             dict(temperature=0.0)),
            ("code_cpp_t1",
             "Implement an iterative Tarjan strongly connected components algorithm in C++20 with an example graph.",
             dict(temperature=1.0, top_k=64, top_p=0.95, seed=42)),
            ("ja_chat_t0",
             "投機的デコーディング（Speculative Decoding）において、一本道の候補検証と木構造（Tree Attention）による候補検証の"
             "違い・メリット・メモリ帯域への影響を、具体例を交えて日本語で分かりやすく解説してください。",
             dict(temperature=0.0)),
            ("ja_prose_pen",
             "夜の東京駅を出発する寝台列車の中から、窓の外を流れる街灯りと旅の始まりを描写する短編小説の冒頭を日本語で書いてください。",
             dict(temperature=0.7, top_k=64, top_p=0.95, seed=77,
                  penalty_repeat=1.05, penalty_present=0.25, penalty_last_n=128)),
        ]
        cases = []
        for cid, text, sampling in prompts:
            ids = encode_chat(tok, ct, text, effort="low")
            require(len(ids) >= 8, f"Tokenizer produced too few IDs for {cid}")
            cases.append(dict(id=cid, prompt_ids=ids, gen=gen_tokens, tf=0, **sampling))
        if long_prompt_tokens > 0:
            filler_unit = (
                "Section: Distributed storage engine design notes covering consensus replication, bounded write-ahead "
                "logging, compaction scheduling, snapshot isolation, and NVMe tail-latency mitigation.\n"
            )
            unit_toks = len(tok.encode(filler_unit, parse_special=False))
            reps = max(1, (long_prompt_tokens + unit_toks - 1) // max(1, unit_toks))
            doc = (filler_unit * reps)
            long_user = (
                f"Reference technical notes:\n{doc}\n\n"
                "タスク: 上記の技術ノートの主要な設計トレードオフを日本語の箇条書きで簡潔に要約してください。"
            )
            long_ids = encode_chat(tok, ct, long_user, effort="low")
            if len(long_ids) > long_prompt_tokens + 256:
                # Trim middle body tokens cleanly while keeping chat header and tail question intact.
                head = long_ids[:128]
                tail = long_ids[-256:]
                mid_need = max(0, long_prompt_tokens - len(head) - len(tail))
                long_ids = head + long_ids[128:128 + mid_need] + tail
            cases.append(dict(id=f"ja_long_{len(long_ids) // 1024}k_t0",
                              prompt_ids=long_ids, gen=gen_tokens, tf=0, temperature=0.0))
        return cases

    # Fallback deterministic token IDs if `tokenizers` Python package is not installed.
    rng = random.Random(20261230)
    base = [rng.randrange(200, 8000) for _ in range(512)]
    cases = [
        dict(id="synth_t0", prompt_ids=base[:256], gen=gen_tokens, tf=0, temperature=0.0),
        dict(id="synth_t1_topk64", prompt_ids=base[128:384], gen=gen_tokens, tf=0,
             temperature=1.0, top_k=64, top_p=0.95, seed=42),
    ]
    if long_prompt_tokens > 0:
        long_ids = [rng.randrange(200, 12000) for _ in range(long_prompt_tokens)]
        cases.append(dict(id=f"synth_{long_prompt_tokens // 1024}k_t0",
                          prompt_ids=long_ids, gen=gen_tokens, tf=0, temperature=0.0))
    return cases


def run_jobs_batch(exe: Path, model_path: Path, draft_path: Path, mmproj_path: Path | None,
                   out_dir: Path, mode: str, jobs: list[dict], ctx: int,
                   single_split: bool = False, suffix: int = 1, host_selector: int = 1) -> tuple[dict[str, dict], str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_file = out_dir / "jobs.jsonl"
    warm = [dict(id="__warmup__", prompt_ids=[42, 100, 200, 300], gen=16, tf=0)]
    all_jobs = warm + jobs
    jobs_file.write_text("".join(json.dumps(j) + "\n" for j in all_jobs), encoding="utf-8")

    long_ctx = ctx > 524288
    cmd = [
        str(exe),
        "--model", str(model_path),
        "--draft", str(draft_path),
        "--ctx", str(ctx),
        "--kv", "nvfp4_v2" if long_ctx else "nvfp4",
        "--kv-swa", "q8_0",
        "--prefill-chunk", "512" if long_ctx else "1024",
        "--elastic", "1",
        "--kv-init", "65536",
        "--host-selector", str(host_selector),
        "--cpu-ffn", "0",
        "--suffix", str(suffix),
        "--draft-tree", mode,
        "--profile",
        "--jobs", str(jobs_file),
        "--jobs-out", str(out_dir),
    ]
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path), "--vision-mode", "cpu"])

    env = {k: v for k, v in os.environ.items() if not k.startswith("GLIMMER_")}
    env.update(GLIMMER_S1_LUT="1", GLIMMER_S2_PAIR="1", GLIMMER_S4_GLOBAL="1")
    if long_ctx:
        env["GLIMMER_M1_POOL"] = "1"
    if single_split:
        env["GLIMMER_KV_SPLITS_T1"] = "1"
        env["GLIMMER_KV_SPLITS_T16"] = "1"
        env["GLIMMER_SPEC_MODE"] = "ze"

    with (out_dir / "stdout.log").open("wb") as fout, (out_dir / "stderr.log").open("wb") as ferr:
        subprocess.run(cmd, env=env, stdout=fout, stderr=ferr, check=True)

    stdout_txt = (out_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
    stderr_txt = (out_dir / "stderr.log").read_text(encoding="utf-8", errors="replace")
    require(f"total={len(all_jobs)} ok={len(all_jobs)} failed=0 nan=0" in stdout_txt,
            f"Jobs failed in {mode}:\n{stdout_txt}\n{stderr_txt}")
    if mode == "pastree":
        require("[pastree] active:" in stderr_txt, f"Missing [pastree] active marker:\n{stderr_txt}")

    results = {}
    for j in jobs:
        res = json.loads((out_dir / f"{j['id']}.gen.json").read_text(encoding="utf-8"))
        require(not res["nan"], f"NaN detected in {mode}/{j['id']}")
        if mode == "pastree" and suffix == 0:
            require(res.get("tree_rounds", 0) > 0, f"Expected tree_rounds > 0 in {res}")
        results[j["id"]] = res
    return results, stderr_txt


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT / "build/strata/Release/strata-glimmer.exe")
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--model-file", type=str, default="muse-glimmer-1.5-pyrin-custom-v9.gguf")
    p.add_argument("--ctx", type=int, default=524288)
    p.add_argument("--gen", type=int, default=256)
    p.add_argument("--long-tokens", type=int, default=16384, help="Long-context prompt tokens (0 to skip)")
    p.add_argument("--host-selector", type=int, default=1, choices=[0, 1])
    p.add_argument("--suffix", type=int, default=1, choices=[0, 1])
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    exe = args.exe.resolve()
    require(exe.is_file(), f"Executable not found: {exe}")
    models_dir = resolve_models_dir(args.models)
    model_path, draft_path, mmproj_path = find_default_models(models_dir, args.model_file)
    work_dir = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="pastree16-ab-"))
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model : {model_path.name} (ctx={args.ctx}, host_selector={args.host_selector}, suffix={args.suffix})")
    print(f"Output: {work_dir}", flush=True)

    tok = try_load_tokenizer(exe, model_path, work_dir)
    cases = build_benchmark_cases(tok, args.gen, args.long_tokens)

    if not args.skip_parity:
        print("\n[1/2] Single-split (splits=1, suffix=0) parity & tree_rounds verification...", flush=True)
        parity_jobs = [dict(c, gen=min(64, args.gen)) for c in cases[:2]]
        c_res, _ = run_jobs_batch(exe, model_path, draft_path, mmproj_path,
                                  work_dir / "parity_chain", "chain", parity_jobs, args.ctx,
                                  single_split=True, suffix=0, host_selector=args.host_selector)
        t_res, _ = run_jobs_batch(exe, model_path, draft_path, mmproj_path,
                                  work_dir / "parity_pastree", "pastree", parity_jobs, args.ctx,
                                  single_split=True, suffix=0, host_selector=args.host_selector)
        for j in parity_jobs:
            jid = j["id"]
            cg, tg = c_res[jid]["gen_ids"], t_res[jid]["gen_ids"]
            pfx = common_prefix_len(cg, tg)
            print(f"  {jid:<18} prefix_match={pfx}/{len(cg)} "
                  f"chain_rounds={c_res[jid]['rounds']} pastree_rounds={t_res[jid]['rounds']} "
                  f"(tree_rounds={t_res[jid].get('tree_rounds', 0)})")

    print("\n[2/2] Production ABBA interleaved benchmark (chain -> pastree -> pastree -> chain)...", flush=True)
    schedule = [("run1_chain", "chain"), ("run2_pastree", "pastree"),
                ("run3_pastree", "pastree"), ("run4_chain", "chain")]
    runs: dict[str, list[dict[str, dict]]] = {"chain": [], "pastree": []}
    for label, mode in schedule:
        print(f"  -> {label} ({mode}) ...", flush=True)
        res, _ = run_jobs_batch(exe, model_path, draft_path, mmproj_path,
                                work_dir / label, mode, cases, args.ctx,
                                single_split=False, suffix=args.suffix, host_selector=args.host_selector)
        runs[mode].append(res)

    print("\n| Workload | Chain tok/s | PASTree-16 tok/s | Gain | Chain rounds (tau) | PASTree rounds (tau) | Prefix match |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for c in cases:
        jid = c["id"]
        c_toks = statistics.mean(r[jid]["decode_tok_s"] for r in runs["chain"])
        t_toks = statistics.mean(r[jid]["decode_tok_s"] for r in runs["pastree"])
        gain = ((t_toks / c_toks) - 1.0) * 100.0 if c_toks > 0 else 0.0
        c_r = max(1, runs["chain"][0][jid]["rounds"] - 1)
        t_r = max(1, runs["pastree"][0][jid]["rounds"] - 1)
        c_ids = runs["chain"][0][jid]["gen_ids"]
        t_ids = runs["pastree"][0][jid]["gen_ids"]
        c_tau = max(1, len(c_ids) - 1) / c_r
        t_tau = max(1, len(t_ids) - 1) / t_r
        pfx = common_prefix_len(c_ids, t_ids)
        tot = min(len(c_ids), len(t_ids))
        print(f"| `{jid}` | {c_toks:.1f} | **{t_toks:.1f}** | **{gain:+.1f}%** | "
              f"{c_r} ({c_tau:.2f}) | {t_r} ({t_tau:.2f}) | {pfx}/{tot} |")


if __name__ == "__main__":
    main()
