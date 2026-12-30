// Standalone SM80+/SM120 CUDA kernel regression test for PASTree-16:
//   1. GPU `k_dflash_selector_pastree` bit-exact parity with Host `cpu_dflash_selector_pastree`
//   2. `launch_qk_norm_rope_kv_stacked` (Shadow KV + `depth[row]` RoPE) + `launch_gqa16_splitk_tc`
//      (Shadow KV + `anc_mask` + SWA window `depth[row]` correction) across Fp16, Q8_0, Q4_1, NvFp4, NvFp4V2
//      and multiple split counts (splits = 1, 4, 32, including pos0 < splits)
//   3. `launch_commit_tree_kv` + `launch_gather_tree_taps` + `k_verify_exp_race` with `d_tree_depth`
//
// Compile:
//   nvcc -O3 -std=c++20 -arch=sm_120a -I vendor/Strata/engine/src/glimmer tests/pastree16.cu -o build/pastree16_test.exe
// Run on an idle GPU (uses < 16 MiB device allocations).

#include "glimmer_flash_attn_tc.cuh"
#include "glimmer_kernels.cuh"
#include "glimmer_pastree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gk = strata::glimmer::kernels;
namespace fa = strata::glimmer::fatc;
using namespace strata::glimmer;

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL L%d: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

#define CUDA_OK(expr) do { \
    cudaError_t _rc = (expr); \
    if (_rc != cudaSuccess) { \
        std::fprintf(stderr, "CUDA FAIL L%d: %s (%s)\n", __LINE__, #expr, cudaGetErrorString(_rc)); \
        std::exit(1); \
    } \
} while (0)

template <typename T>
static T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    CUDA_OK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) {
        CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return p;
}

static size_t k_stride_for_fmt(gk::KvCacheFmt fmt, int n_kv, int head_dim) {
    switch (fmt) {
        case gk::KvCacheFmt::Fp16:    return static_cast<size_t>(n_kv * head_dim) * sizeof(__half);
        case gk::KvCacheFmt::Q8_0:    return static_cast<size_t>(gk::kv8_stride(n_kv, head_dim));
        case gk::KvCacheFmt::Q4_1:    return static_cast<size_t>(gk::kv_q4_1_stride(n_kv, head_dim));
        case gk::KvCacheFmt::NvFp4:
        case gk::KvCacheFmt::NvFp4V2: return static_cast<size_t>(gk::kv_nvfp4_stride(n_kv, head_dim));
        default: return 0;
    }
}

static size_t v_stride_for_fmt(gk::KvCacheFmt fmt, int n_kv, int head_dim) {
    if (fmt == gk::KvCacheFmt::NvFp4V2) return static_cast<size_t>(gk::kv_v2_stride(n_kv, head_dim));
    return k_stride_for_fmt(fmt, n_kv, head_dim);
}

static void test_gpu_selector_parity() {
    constexpr int kVocab = 512;
    constexpr int kRank = 256;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> w_dist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> s_dist(-3.0f, 3.0f);
    std::uniform_int_distribution<int32_t> id_dist(0, kVocab - 1);

    std::vector<uint16_t> h_pred(static_cast<size_t>(kVocab) * kRank);
    std::vector<uint16_t> h_succ(static_cast<size_t>(kVocab) * kRank);
    for (size_t i = 0; i < h_pred.size(); ++i) {
        float fp = w_dist(rng), fs = w_dist(rng);
        uint32_t bp = 0, bs = 0;
        std::memcpy(&bp, &fp, 4);
        std::memcpy(&bs, &fs, 4);
        h_pred[i] = static_cast<uint16_t>(bp >> 16);
        h_succ[i] = static_cast<uint16_t>(bs >> 16);
    }

    auto* d_pred = reinterpret_cast<__nv_bfloat16*>(upload(h_pred));
    auto* d_succ = reinterpret_cast<__nv_bfloat16*>(upload(h_succ));

    for (int trial = 0; trial < 20; ++trial) {
        std::vector<gk::DraftCand> h_cands(15 * 16);
        std::vector<float> h_gate(15 * kRank);
        std::vector<uint8_t> h_cnt(15, 16);
        if (trial == 19) { h_cnt[0] = 5; h_cnt[1] = 3; h_cnt[2] = 0; }
        for (float& g : h_gate) g = w_dist(rng);
        for (int d = 0; d < 15; ++d) {
            bool used[kVocab] = {};
            for (int c = 0; c < 16; ++c) {
                int32_t cid = id_dist(rng);
                while (used[cid]) cid = (cid + 1) % kVocab;
                used[cid] = true;
                h_cands[d * 16 + c] = {s_dist(rng), cid};
            }
        }
        const int32_t anchor = id_dist(rng);

        PastreePlan ref_plan{};
        cpu_dflash_selector_pastree(h_pred.data(), h_succ.data(), h_cands.data(), h_gate.data(),
                                    &ref_plan, anchor, kRank, kVocab, h_cnt.data(), 16);

        auto* d_cands = upload(h_cands);
        auto* d_gate  = upload(h_gate);
        auto* d_cnt   = upload(h_cnt);
        auto* d_anch  = upload(std::vector<int32_t>{anchor});
        PastreePlan* d_plan = nullptr;
        int32_t* d_ids = nullptr;
        CUDA_OK(cudaMalloc(&d_plan, sizeof(PastreePlan)));
        CUDA_OK(cudaMalloc(&d_ids, 16 * sizeof(int32_t)));
        CUDA_OK(cudaMemset(d_plan, 0, sizeof(PastreePlan)));

        gk::launch_dflash_selector_pastree(
            d_pred, d_succ, d_cands, d_gate, d_plan, d_ids, d_anch, kRank, kVocab, d_cnt, 16, nullptr);
        CUDA_OK(cudaDeviceSynchronize());

        PastreePlan got_plan{};
        CUDA_OK(cudaMemcpy(&got_plan, d_plan, sizeof(PastreePlan), cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(&ref_plan, &got_plan, sizeof(PastreePlan)) == 0);

        CUDA_OK(cudaFree(d_cands));
        CUDA_OK(cudaFree(d_gate));
        CUDA_OK(cudaFree(d_cnt));
        CUDA_OK(cudaFree(d_anch));
        CUDA_OK(cudaFree(d_plan));
        CUDA_OK(cudaFree(d_ids));
    }

    CUDA_OK(cudaFree(d_pred));
    CUDA_OK(cudaFree(d_succ));
    std::printf("[PASS] GPU k_dflash_selector_pastree bit-identical to CPU on-demand selector\n");
}

static void test_tree_attention_and_commit_fmt(gk::KvCacheFmt fmt, int fatc_fmt, const char* fmt_name,
                                               bool is_local, int pos0, int sw_win, int ring_cap, int splits) {
    constexpr int n_head = 32, n_kv = 2, head_dim = 128, W = 16;
    const int q_dim = n_head * head_dim;     // 4096
    const int kv_s_dim = 2 * n_kv * head_dim; // 512
    const float scale = 1.0f / std::sqrt(128.0f);
    const float eps = 1e-5f;
    const float rope_base = 500000.0f;

    // Non-trivial branching tree of 16 nodes up to depth 5:
    //   0 (d=0) -> {1(d=1), 2(d=1), 3(d=1)}
    //   1 (d=1) -> {4(d=2), 5(d=2)}, 2(d=1) -> {6(d=2)}, 3(d=1) -> {7(d=2)}
    //   4 (d=2) -> {8(d=3), 9(d=3)}, 6(d=2) -> {10(d=3), 11(d=3)}
    //   8 (d=3) -> {12(d=4)}, 10(d=3) -> {13(d=4)}
    //   12(d=4) -> {14(d=5)}, 13(d=4) -> {15(d=5)}
    const int8_t parents[16] = {-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 6, 6, 8, 10, 12, 13};
    PastreePlan plan{};
    plan.count = W;
    for (int u = 0; u < W; ++u) {
        plan.ids[u] = 100 + u;
        plan.parent[u] = parents[u];
        plan.depth[u] = (u == 0) ? 0 : static_cast<int8_t>(plan.depth[parents[u]] + 1);
        plan.anc_mask[u] = (u == 0) ? 1u : (plan.anc_mask[parents[u]] | (1u << static_cast<uint32_t>(u)));
    }

    std::mt19937 rng(4242 + static_cast<unsigned>(fatc_fmt * 97 + pos0 * 13 + splits));
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    std::uniform_real_distribution<float> ndist(0.7f, 1.3f);

    std::vector<float> h_qnorm(head_dim), h_knorm(head_dim);
    for (int i = 0; i < head_dim; ++i) { h_qnorm[i] = ndist(rng); h_knorm[i] = ndist(rng); }

    std::vector<float> h_pre_q(static_cast<size_t>(pos0) * q_dim);
    std::vector<float> h_pre_kv(static_cast<size_t>(pos0) * kv_s_dim);
    for (float& x : h_pre_q) x = dist(rng);
    for (float& x : h_pre_kv) x = dist(rng);

    std::vector<float> h_tree_q(static_cast<size_t>(W) * q_dim);
    std::vector<float> h_tree_kv(static_cast<size_t>(W) * kv_s_dim);
    for (float& x : h_tree_q) x = dist(rng);
    for (float& x : h_tree_kv) x = dist(rng);

    const int cap = (ring_cap > 0) ? ring_cap : (pos0 + W + 16);
    const size_t k_rb = k_stride_for_fmt(fmt, n_kv, head_dim);
    const size_t v_rb = v_stride_for_fmt(fmt, n_kv, head_dim);

    uint8_t *d_ck = nullptr, *d_cv = nullptr, *d_sk = nullptr, *d_sv = nullptr;
    CUDA_OK(cudaMalloc(&d_ck, cap * k_rb));
    CUDA_OK(cudaMalloc(&d_cv, cap * v_rb));
    CUDA_OK(cudaMalloc(&d_sk, W * k_rb));
    CUDA_OK(cudaMalloc(&d_sv, W * v_rb));
    CUDA_OK(cudaMemset(d_ck, 0xA5, cap * k_rb)); // poison uncommitted tail
    CUDA_OK(cudaMemset(d_cv, 0x5A, cap * v_rb));
    CUDA_OK(cudaMemset(d_sk, 0, W * k_rb));
    CUDA_OK(cudaMemset(d_sv, 0, W * v_rb));

    auto* d_qnorm = upload(h_qnorm);
    auto* d_knorm = upload(h_knorm);
    auto* d_plan  = upload(std::vector<PastreePlan>{plan});

    // Populate committed prefix [0 .. pos0 - 1].
    if (pos0 > 0) {
        auto* dq0 = upload(h_pre_q);
        auto* dkv0 = upload(h_pre_kv);
        auto* dp0 = upload(std::vector<int>{0});
        gk::launch_qk_norm_rope_kv_stacked(
            fmt, dq0, dkv0, d_qnorm, d_knorm, d_ck, d_cv, dp0,
            pos0, n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, nullptr, true, nullptr);
        CUDA_OK(cudaFree(dq0));
        CUDA_OK(cudaFree(dkv0));
        CUDA_OK(cudaFree(dp0));
    }

    // Snapshot committed KV before tree forward to prove tree verify never mutates main KV!
    std::vector<uint8_t> ck_before(cap * k_rb), cv_before(cap * v_rb);
    CUDA_OK(cudaMemcpy(ck_before.data(), d_ck, ck_before.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(cv_before.data(), d_cv, cv_before.size(), cudaMemcpyDeviceToHost));

    // Run Tree QK-norm + RoPE + Shadow KV write & Tree Split-K Attention.
    auto* d_tq = upload(h_tree_q);
    auto* d_tkv = upload(h_tree_kv);
    auto* d_pos = upload(std::vector<int>{pos0});
    float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_out = nullptr;
    CUDA_OK(cudaMalloc(&d_po, static_cast<size_t>(W * n_head * splits * head_dim) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_pm, static_cast<size_t>(W * n_head * splits) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_pl, static_cast<size_t>(W * n_head * splits) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, static_cast<size_t>(W * q_dim) * sizeof(float)));

    gk::launch_qk_norm_rope_kv_stacked(
        fmt, d_tq, d_tkv, d_qnorm, d_knorm, d_sk, d_sv, d_pos,
        W, n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, nullptr, true, &d_plan->depth[0]);

    REQUIRE(fa::launch_gqa16_splitk_tc(
        fatc_fmt, d_tq, d_ck, d_cv, d_po, d_pm, d_pl, d_pos,
        W, n_head, n_kv, head_dim, sw_win, ring_cap, true, scale, splits, 12, nullptr, 0,
        d_sk, d_sv, &d_plan->depth[0], &d_plan->anc_mask[0], &d_plan->count));
    gk::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out, W, n_head, head_dim, splits, splits, nullptr);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<uint8_t> ck_after(cap * k_rb), cv_after(cap * v_rb);
    CUDA_OK(cudaMemcpy(ck_after.data(), d_ck, ck_after.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(cv_after.data(), d_cv, cv_after.size(), cudaMemcpyDeviceToHost));
    REQUIRE(ck_before == ck_after && cv_before == cv_after); // zero main-KV mutation during speculative tree pass!

    std::vector<float> tree_out(static_cast<size_t>(W) * q_dim);
    CUDA_OK(cudaMemcpy(tree_out.data(), d_out, tree_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare EVERY node u in [0..15] against an independent linear causal reference run of its exact ancestor path!
    uint8_t *d_rk = nullptr, *d_rv = nullptr;
    CUDA_OK(cudaMalloc(&d_rk, cap * k_rb));
    CUDA_OK(cudaMalloc(&d_rv, cap * v_rb));

    float max_abs_diff = 0.0f;
    for (int u = 0; u < W; ++u) {
        CUDA_OK(cudaMemcpy(d_rk, ck_before.data(), ck_before.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_rv, cv_before.data(), cv_before.size(), cudaMemcpyHostToDevice));

        std::vector<int> anc;
        for (int a = 0; a <= u; ++a) {
            if (((plan.anc_mask[u] >> static_cast<uint32_t>(a)) & 1u) != 0u) anc.push_back(a);
        }
        const int path_len = static_cast<int>(anc.size());
        REQUIRE(path_len == static_cast<int>(plan.depth[u]) + 1);

        std::vector<float> p_q(static_cast<size_t>(path_len) * q_dim);
        std::vector<float> p_kv(static_cast<size_t>(path_len) * kv_s_dim);
        for (int i = 0; i < path_len; ++i) {
            std::memcpy(p_q.data() + static_cast<size_t>(i) * q_dim,
                        h_tree_q.data() + static_cast<size_t>(anc[i]) * q_dim, q_dim * sizeof(float));
            std::memcpy(p_kv.data() + static_cast<size_t>(i) * kv_s_dim,
                        h_tree_kv.data() + static_cast<size_t>(anc[i]) * kv_s_dim, kv_s_dim * sizeof(float));
        }

        auto* d_pq = upload(p_q);
        auto* d_pkv = upload(p_kv);
        float* d_rout = nullptr;
        CUDA_OK(cudaMalloc(&d_rout, static_cast<size_t>(path_len * q_dim) * sizeof(float)));

        gk::launch_qk_norm_rope_kv_stacked(
            fmt, d_pq, d_pkv, d_qnorm, d_knorm, d_rk, d_rv, d_pos,
            path_len, n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, nullptr, true, nullptr);
        REQUIRE(fa::launch_gqa16_splitk_tc(
            fatc_fmt, d_pq, d_rk, d_rv, d_po, d_pm, d_pl, d_pos,
            path_len, n_head, n_kv, head_dim, sw_win, ring_cap, true, scale, 1, 12, nullptr));
        gk::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_rout, path_len, n_head, head_dim, 1, 1, nullptr);

        std::vector<float> ref_u(q_dim);
        CUDA_OK(cudaMemcpy(ref_u.data(), d_rout + static_cast<size_t>(path_len - 1) * q_dim,
                           q_dim * sizeof(float), cudaMemcpyDeviceToHost));

        const float* got_u = tree_out.data() + static_cast<size_t>(u) * q_dim;
        for (int i = 0; i < q_dim; ++i) {
            REQUIRE(std::isfinite(got_u[i]) && std::isfinite(ref_u[i]));
            max_abs_diff = std::max(max_abs_diff, std::fabs(got_u[i] - ref_u[i]));
        }

        // On the deepest node (u == 15: path [0, 2, 6, 10, 13, 15], commit_n = 6), also verify `k_commit_tree_kv`!
        if (u == 15) {
            TreePath16 tpath{};
            for (int i = 0; i < path_len; ++i) tpath.idx[i] = static_cast<int8_t>(anc[i]);
            TreeKvLayerDesc desc{d_ck, d_cv, d_sk, d_sv, static_cast<uint32_t>(k_rb), static_cast<uint32_t>(v_rb), ring_cap, 0};
            auto* d_desc = upload(std::vector<TreeKvLayerDesc>{desc});
            gk::launch_commit_tree_kv(d_desc, pos0, tpath, 1, path_len, nullptr);
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<uint8_t> ck_comm(cap * k_rb), cv_comm(cap * v_rb);
            std::vector<uint8_t> rk_ref(cap * k_rb), rv_ref(cap * v_rb);
            CUDA_OK(cudaMemcpy(ck_comm.data(), d_ck, ck_comm.size(), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(cv_comm.data(), d_cv, cv_comm.size(), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(rk_ref.data(), d_rk, rk_ref.size(), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(rv_ref.data(), d_rv, rv_ref.size(), cudaMemcpyDeviceToHost));
            REQUIRE(ck_comm == rk_ref && cv_comm == rv_ref);
            CUDA_OK(cudaFree(d_desc));
        }

        CUDA_OK(cudaFree(d_pq));
        CUDA_OK(cudaFree(d_pkv));
        CUDA_OK(cudaFree(d_rout));
    }

    const float tol = (splits == 1) ? 2.5e-4f : 1.5e-3f;
    if (max_abs_diff >= tol) {
        std::fprintf(stderr, "DIFF EXCEEDED (%s local=%d pos=%d sw=%d splits=%d): max_err=%.6e >= tol=%.6e\n",
                     fmt_name, int(is_local), pos0, sw_win, splits, max_abs_diff, tol);
    }
    REQUIRE(max_abs_diff < tol);
    std::printf("[PASS] tree attention + shadow KV commit (%-8s local=%d pos=%3d sw=%3d splits=%2d max_err=%.2e)\n",
                fmt_name, int(is_local), pos0, sw_win, splits, max_abs_diff);

    CUDA_OK(cudaFree(d_rk));
    CUDA_OK(cudaFree(d_rv));
    CUDA_OK(cudaFree(d_ck));
    CUDA_OK(cudaFree(d_cv));
    CUDA_OK(cudaFree(d_sk));
    CUDA_OK(cudaFree(d_sv));
    CUDA_OK(cudaFree(d_qnorm));
    CUDA_OK(cudaFree(d_knorm));
    CUDA_OK(cudaFree(d_plan));
    CUDA_OK(cudaFree(d_tq));
    CUDA_OK(cudaFree(d_tkv));
    CUDA_OK(cudaFree(d_pos));
    CUDA_OK(cudaFree(d_po));
    CUDA_OK(cudaFree(d_pm));
    CUDA_OK(cudaFree(d_pl));
    CUDA_OK(cudaFree(d_out));
}

static void test_tap_gather_and_exp_race_tree() {
    // 1. Tap gather verification.
    constexpr int W = 16, row_floats = 1024;
    std::vector<float> src(W * row_floats);
    for (int r = 0; r < W; ++r) {
        for (int c = 0; c < row_floats; ++c) src[r * row_floats + c] = static_cast<float>(r * 10000 + c);
    }
    TreePath16 path{};
    const int8_t chosen[5] = {0, 2, 6, 10, 13};
    for (int i = 0; i < 5; ++i) path.idx[i] = chosen[i];

    auto* d_src = upload(src);
    float* d_dst = nullptr;
    CUDA_OK(cudaMalloc(&d_dst, 5 * row_floats * sizeof(float)));
    gk::launch_gather_tree_taps(d_src, d_dst, path, 5, row_floats, nullptr);
    std::vector<float> got(5 * row_floats);
    CUDA_OK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 5; ++i) {
        for (int c = 0; c < row_floats; ++c) {
            REQUIRE(got[i * row_floats + c] == static_cast<float>(chosen[i] * 10000 + c));
        }
    }
    CUDA_OK(cudaFree(d_src));
    CUDA_OK(cudaFree(d_dst));

    // 2. `k_verify_exp_race` with `d_tree_depth` matches serial `pos0 + depth[row]` sampling (both top_k<=64 and top_k=0).
    constexpr int vocab = 256;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> ldist(-3.0f, 3.0f);
    std::vector<float> logits(W * vocab);
    for (float& x : logits) x = ldist(rng);

    const int8_t depths[16] = {0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6};
    std::vector<int8_t> h_depths(depths, depths + 16);
    auto* d_logits = upload(logits);
    auto* d_depths = upload(h_depths);
    int32_t *d_tree_ids = nullptr, *d_one_id = nullptr;
    CUDA_OK(cudaMalloc(&d_tree_ids, W * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_one_id, sizeof(int32_t)));

    for (int top_k : {32, 0}) {
        gk::k_verify_exp_race<<<W, 256>>>(
            d_logits, nullptr, d_tree_ids, nullptr,
            vocab, 1.0f / 0.8f, top_k, 0.92f, 0.05f, 1234567ULL, 500ULL, d_depths);
        std::vector<int32_t> tree_sampled(W);
        CUDA_OK(cudaMemcpy(tree_sampled.data(), d_tree_ids, W * sizeof(int32_t), cudaMemcpyDeviceToHost));

        for (int r = 0; r < W; ++r) {
            gk::k_verify_exp_race<<<1, 256>>>(
                d_logits + r * vocab, nullptr, d_one_id, nullptr,
                vocab, 1.0f / 0.8f, top_k, 0.92f, 0.05f, 1234567ULL, 500ULL + static_cast<uint64_t>(depths[r]), nullptr);
            int32_t serial_id = -1;
            CUDA_OK(cudaMemcpy(&serial_id, d_one_id, sizeof(int32_t), cudaMemcpyDeviceToHost));
            REQUIRE(tree_sampled[r] == serial_id);
        }
    }

    CUDA_OK(cudaFree(d_logits));
    CUDA_OK(cudaFree(d_depths));
    CUDA_OK(cudaFree(d_tree_ids));
    CUDA_OK(cudaFree(d_one_id));
    std::printf("[PASS] tap gather and k_verify_exp_race tree depth parity (top_k=32 & top_k=0)\n");
}

int main() {
    test_gpu_selector_parity();

    // Global NoPE across all supported KV quantization formats & split counts (including splits=1, pos0=0, and pos0 < splits).
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::Fp16,    fa::kKvFp16,    "fp16",     false, 0,   0, 0, 4);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::NvFp4,   fa::kKvNvFp4,   "nvfp4",    false, 197, 0, 0, 1);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::NvFp4,   fa::kKvNvFp4,   "nvfp4",    false, 11,  0, 0, 32);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::NvFp4,   fa::kKvNvFp4,   "nvfp4",    false, 197, 0, 0, 8);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::NvFp4V2, fa::kKvNvFp4V2, "nvfp4_v2", false, 263, 0, 0, 1);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::NvFp4V2, fa::kKvNvFp4V2, "nvfp4_v2", false, 263, 0, 0, 16);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::Q4_1,    fa::kKvQ4_1,    "q4_1",     false, 145, 0, 0, 8);

    // Local SWA + RoPE (`Q8_0` and `Fp16`) with tight sliding window & ring wraparound!
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::Q8_0,    fa::kKvQ8_0,    "q8_0",     true,  211, 64, 96, 1);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::Q8_0,    fa::kKvQ8_0,    "q8_0",     true,  7,   64, 96, 8);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::Q8_0,    fa::kKvQ8_0,    "q8_0",     true,  211, 64, 96, 8);
    test_tree_attention_and_commit_fmt(gk::KvCacheFmt::Fp16,    fa::kKvFp16,    "fp16_swa", true,  150, 48, 64, 4);

    test_tap_gather_and_exp_race_tree();
    std::printf("ALL PASTREE-16 CUDA KERNEL REGRESSION TESTS PASSED\n");
    return 0;
}
