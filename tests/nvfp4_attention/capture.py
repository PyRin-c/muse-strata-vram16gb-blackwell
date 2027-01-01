"""Build a separate Glimmer probe, then record the last prefill chunk of one job."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "nvfp4_attention"
SRC = ROOT / "vendor" / "Strata" / "engine"
PROBE = BUILD / "probe"
GLIMMER = PROBE / "src" / "glimmer"
BIN = BUILD / "bin"

# Only the copied executable accepts the additional --jobs field. Each job
# performs a cold prefill with no disk cache, proposal model or CUDA graph.
ABI = """
int nvfp4_case = 0;
unsigned long long nvfp4_calls = 0;
"""
SELECT = """
        double test = 0;
        if (get_json_num(line, "nvfp4_case", test) && (test < 0 || test > 2))
            throw std::runtime_error("unknown test case");
        nvfp4_case = int(test);
        nvfp4_calls = 0;
"""
DISPATCH = r"""
            if (::nvfp4_case && w.sm_major==12 && w.sm_minor==0 && sw_win==0 &&
                !tree_mode && (T==512 || T==1024) && end_tokens>1024 &&
                cur_pos0>=0 && cur_pos0%T==0 && end_tokens==cur_pos0+T &&
                w.branch && w.tile_deq_buf && w.tile_deq_pool_bytes >= 32768u*288+size_t(T)*512 &&
                (int(lfmt)==fatc::kKvNvFp4 || int(lfmt)==fatc::kKvNvFp4V2)) {
                cudaStreamCaptureStatus status;
                GLIMMER_CUDA_CHECK(cudaStreamIsCapturing(w.stream,&status));
                if(status!=cudaStreamCaptureStatusNone) throw std::runtime_error("probe requires eager prefill");
                int step = w.tile_deq_pool_bytes >= size_t(end_tokens)*288+size_t(T)*512 ? end_tokens : 32768;
                auto* tiles=reinterpret_cast<::native::Tile*>(w.tile_deq_buf);
                auto* k=static_cast<const uint8_t*>(ck_ptr);
                auto* v=static_cast<const uint8_t*>(cv_ptr);
                for(int start=0;start<end_tokens;start+=step) {
                    const int end=std::min(start+step,end_tokens);
                    ::native::launch(int(lfmt),::nvfp4_case==2,k,v,tiles,w.q,w.attn_out,w.branch,
                                     w.branch+T*32,T,cur_pos0,start,end,w.stream);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                }
                ++::nvfp4_calls;
                return;
            }
"""

HOOK = r"""
            // Test executable only. Write post-norm Q and original cache bytes before S4.
            if (const char* target = std::getenv("NVFP4_CAPTURE_LENGTH")) {
                if (sw_win == 0 && !is_tree && T >= 128 && end_tokens == std::atoi(target) &&
                    (int(lfmt) == fatc::kKvNvFp4 || int(lfmt) == fatc::kKvNvFp4V2)) {
                    int actual = -1;
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpy(&actual, w.d_pos, sizeof(int), cudaMemcpyDeviceToHost));
                    if (actual + T != end_tokens) throw std::runtime_error("capture position mismatch");
                    std::string name = "layer-" + std::to_string(l) + ".bin";
                    std::ofstream dst(name, std::ios::binary);
                    const int hdr[] = {0x41345031, int(lfmt), T, end_tokens, l};
                    dst.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                    auto record = [&](const void* ptr, size_t size) {
                        std::vector<char> data(size);
                        GLIMMER_CUDA_CHECK(cudaMemcpy(data.data(), ptr, size, cudaMemcpyDeviceToHost));
                        dst.write(data.data(), size);
                    };
                    record(w.q, size_t(T)*4096*sizeof(float));
                    record(ck_ptr, size_t(end_tokens)*144);
                    record(cv_ptr, size_t(end_tokens)*(int(lfmt)==fatc::kKvNvFp4 ? 144 : 72));
                    dst.close();
                    if (!dst) throw std::runtime_error("writing snapshot failed");
                }
            }
"""


def build():
    for d in ["src/glimmer", "include", "third_party/stb", "cmake"]:
        shutil.copytree(SRC / d, PROBE / d, dirs_exist_ok=True)
    shutil.copy2(SRC / "CMakeLists.txt", PROBE)
    engine = GLIMMER / "glimmer_engine.cu"
    original = engine.read_text(encoding="utf-8")
    shutil.copy2(Path(__file__).with_name("native.cuh"), GLIMMER)
    original = original.replace('#include "glimmer_flash_attn_tc.cuh"',
                                '#include "native.cuh"\n' + ABI, 1)
    main = GLIMMER / "glimmer_main.cpp"
    source = main.read_text(encoding="utf-8")
    source = source.replace("namespace {", "extern int nvfp4_case;\nextern unsigned long long nvfp4_calls;\nnamespace {", 1)
    job = '        (void)parse_int_array_opt(line, "cont_ids", cont_ids, true);'
    record = '        const float* lg = impl_->h_logits.data();\n        bool any_nonfinite'
    if source.count(job) != 1 or original.count(record) != 1:
        raise RuntimeError("unexpected Glimmer job/teacher code")
    source = source.replace(job, SELECT + job)
    log = '        const double pp_tok_s = (stats.pp_s > 0.0)'
    source = source.replace(log, '        std::fprintf(stderr,"[native] mode=%d calls=%llu\\n",nvfp4_case,nvfp4_calls);\n'+log, 1)
    main.write_text(source, encoding="utf-8")
    original = original.replace(record, '''        const float* lg = impl_->h_logits.data();
        if(std::getenv("NVFP4_LOGITS")) {
            std::ofstream f("logits.f32",std::ios::binary|std::ios::app);
            f.write(reinterpret_cast<const char*>(lg),size_t(vocab)*sizeof(float));
            if(!f) throw std::runtime_error("failed to save logits");
        }
        bool any_nonfinite''')
    marker = "            const size_t stage_half_bytes ="
    if original.count(marker) != 1:
        raise RuntimeError("unexpected Glimmer staging code")
    engine.write_text(original.replace(marker, HOOK + DISPATCH + marker), encoding="utf-8")
    subprocess.run(["cmake", "-S", GLIMMER, "-B", BIN, "-G", "Visual Studio 17 2022",
                    "-A", "x64", "-DCMAKE_CUDA_ARCHITECTURES=120a", "-DSTRATA_BUILD_TESTS=OFF"], check=True)
    subprocess.run(["cmake", "--build", BIN, "--config", "Release", "--target",
                    "strata-glimmer", "--parallel"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--ids", type=Path, help="JSON array of prompt token IDs")
    p.add_argument("--model", type=Path, default=ROOT / "models/muse-glimmer-1.5-pyrin-custom-v9.gguf")
    p.add_argument("--kv", choices=["nvfp4", "nvfp4_v2"], default="nvfp4")
    p.add_argument("--chunk", type=int, choices=[512, 1024], default=512)
    p.add_argument("--length", type=int, default=16384)
    args = p.parse_args()
    if args.build:
        build()
    if args.ids:
        ids = json.loads(args.ids.read_text(encoding="utf-8"))[:args.length]
        if len(ids) != args.length or len(ids) % args.chunk or len(ids) <= 1024:
            p.error("need a whole number of chunks, over 1024 tokens")
        dest = BUILD / f"{args.kv}-{len(ids)}-{args.chunk}"
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "jobs.jsonl").write_text(json.dumps(dict(id="probe", prompt_ids=ids, tf=0, gen=1))+"\n")
        env = dict(os.environ, GLIMMER_S1_LUT="1", GLIMMER_S2_PAIR="1", GLIMMER_S4_GLOBAL="1",
                   NVFP4_CAPTURE_LENGTH=str(len(ids)), GLIMMER_NVFP4_ATTN="0")
        subprocess.run([BIN / "Release/strata-glimmer.exe", "--model", args.model.resolve(),
                        "--ctx", str(max(32768, len(ids)+args.chunk)), "--kv", args.kv,
                        "--kv-swa", "q8_0", "--prefill-chunk", str(args.chunk),
                        "--jobs", "jobs.jsonl", "--jobs-out", "."], cwd=dest, env=env, check=True)
        print("Captured", len(list(dest.glob("layer-*.bin"))), "Global layers in", dest)
