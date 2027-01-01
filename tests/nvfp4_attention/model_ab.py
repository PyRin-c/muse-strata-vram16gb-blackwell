"""Compare S4, native NVFP4 and Q-residual NVFP4 in one isolated jobs process."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from capture import ROOT, BUILD, BIN

NAMES = ("s4", "fp4", "qres")


def repo_tokens(model):
    """Additional non-looped prose and code for a reproducible smoke test."""
    sys.path.insert(0, str(ROOT / "vendor/Strata/terminal/tools"))
    from strata_tokenizer import Tokenizer
    tokenizer = Tokenizer.from_gguf(str(model))
    files = ["README.md", "README_en.md", "vendor/Strata/engine/src/glimmer/glimmer_main.cpp"]
    return [tokenizer.encode((ROOT / name).read_text(encoding="utf-8")) for name in files]


def run(args):
    n, chunk = args.length, args.chunk
    if n <= 1024 or args.prompt <= 1024 or n % chunk or args.tf < 1 or args.rounds < 1:
        raise ValueError("use full chunks and positive rounds/tf")
    if not args.label or args.label in (".", "..") or Path(args.label).name != args.label:
        raise ValueError("use a single folder name as the label")
    jobs = []
    seq = repo_tokens(args.model) if args.repo_text else [
        json.loads(p.read_text(encoding="utf-8")) for p in args.ids]
    if min(map(len, seq)) < max(n, args.prompt+args.tf) or args.prompt % chunk:
        raise ValueError("need more tokens or an aligned teacher prompt")
    for i in range(args.rounds+1):
        for j in range(3):
            method = (i+j)%3
            size = min(n,4096) if i == 0 else n
            jobs.append(dict(id=f"pp{i}_{method}", prompt_ids=seq[(i-1)%len(seq)][:size],
                             gen=1, tf=0, nvfp4_case=method))
    for i, ids in enumerate(seq):
        cont = ids[args.prompt:args.prompt+args.tf]
        for mode in range(3):
            jobs.append(dict(id=f"tf{i}_{mode}", prompt_ids=ids[:args.prompt],
                             cont_ids=cont, gen=0, tf=len(cont), nvfp4_case=mode))

    dest = BUILD / args.label
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "jobs.jsonl").write_text("".join(json.dumps(j,separators=(",",":"))+"\n" for j in jobs))
    env = dict(os.environ, GLIMMER_S1_LUT="1", GLIMMER_S2_PAIR="1", GLIMMER_S4_GLOBAL="1",
               NVFP4_LOGITS="1", GLIMMER_DISABLE_IQ_REPACK="1", GLIMMER_NVFP4_ATTN="0")
    env.pop("NVFP4_CAPTURE_LENGTH", None)
    with (dest/"engine.log").open("wb") as log:
        subprocess.run([BIN / "Release/strata-glimmer.exe", "--model", args.model.resolve(),
                        "--ctx", str(max(n+chunk,32768,args.prompt+args.tf+chunk)),
                        "--kv", args.kv, "--kv-swa", "q8_0", "--prefill-chunk", str(chunk),
                        "--jobs", "jobs.jsonl", "--jobs-out", "."],
                       stdout=log,stderr=log,cwd=dest,env=env,check=True)

    summarize(dest, chunk, args.kv)


def summarize(dest, chunk, kv):
    jobs = [json.loads(line) for line in (dest/"jobs.jsonl").read_text().splitlines()]
    teacher = [j for j in jobs if j["tf"] and j["nvfp4_case"] == 0]
    targets = [j["cont_ids"] for j in teacher]
    tf = len(targets[0])
    n = len(next(j["prompt_ids"] for j in jobs if j["id"]=="pp1_0"))
    log = (dest/"engine.log").read_text(errors="replace")
    calls = re.findall(r"\[native\] mode=(\d+) calls=(\d+)",log)
    if len(calls) != len(jobs):
        raise RuntimeError("missing native dispatch counters")
    pp = [[] for _ in NAMES]
    generated = [[] for _ in NAMES]
    for j,(mode,count) in zip(jobs,calls):
        # Muse v9 skips the last layer on every chunk except the final one.
        expected = 12*((len(j["prompt_ids"])-1024)//chunk)+1 if j["nvfp4_case"] else 0
        if int(mode)!=j["nvfp4_case"] or int(count)!=expected:
            raise RuntimeError(f"unexpected kernel selection in {j['id']}")
        obj = json.loads((dest/(j["id"]+".gen.json")).read_text())
        if obj["nan"]:
            raise RuntimeError(f"non-finite output in {j['id']}")
        if j["gen"] and not j["id"].startswith("pp0_"):
            if obj["pp_tok_s"] <= 0:
                raise RuntimeError("invalid generation stats")
            pp[int(mode)].append(obj["pp_tok_s"])
            generated[int(mode)].append(obj["gen_ids"][0])

    # Raw vocab logits are produced at identical next-token positions, in job order.
    rows = len(targets)*3*tf
    data = np.memmap(dest/"logits.f32",dtype="<f4",mode="r").reshape(rows,-1)
    if data.shape[1]!=202048 or not np.isfinite(data).all():
        raise ValueError("invalid teacher-forced logits")
    data = data.reshape(len(targets),3,tf,-1)

    def logprobs(i, idx, p):
        a = data[i,idx,p].astype(np.float64)
        a -= a.max()
        return a - np.log(np.exp(a).sum())

    metrics = {}
    for m,name in enumerate(NAMES):
        nll,kl,match = [],[],[]
        for i,cont in enumerate(targets):
            for p,tok in enumerate(cont):
                ref, cur = logprobs(i,0,p),logprobs(i,m,p)
                nll.append(-cur[tok])
                kl.append(np.sum(np.exp(ref)*(ref-cur)))
                match.append(cur.argmax()==ref.argmax())
        metrics[name] = dict(pp=pp[m], median_pp=float(np.median(pp[m])),
            paired_ratio=float(np.median(np.array(pp[m])/pp[0])),
            first_token_matches=sum(a==b for a,b in zip(generated[0],generated[m])),
            nll=float(np.mean(nll)), ppl=float(np.exp(np.mean(nll))),
            kl_from_s4=float(np.mean(kl)), top1_match=float(np.mean(match)),
            top1_matches_by_input=np.asarray(match).reshape(-1,tf).sum(axis=1).tolist())
    report=dict(length=n,chunk=chunk,kv=kv,tf_prompt=len(teacher[0]["prompt_ids"]),
                tf_positions=len(targets)*tf,results=metrics)
    serialized = json.dumps(report,indent=2,allow_nan=False)
    (dest/"summary.json").write_text(serialized+"\n")
    print(serialized)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=Path, nargs="+")
    source.add_argument("--repo-text", action="store_true")
    p.add_argument("--model", type=Path, default=ROOT / "models/muse-glimmer-1.5-pyrin-custom-v9.gguf")
    p.add_argument("--label", default="model_ab")
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--chunk", type=int, choices=[512,1024], default=1024)
    p.add_argument("--kv", choices=["nvfp4","nvfp4_v2"], default="nvfp4")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--prompt", type=int, default=8192)
    p.add_argument("--tf", type=int, default=64)
    run(p.parse_args())
