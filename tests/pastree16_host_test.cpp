// Pure-host (0 VRAM) unit test for PASTree-16 selector, topology invariants,
// lossless oracle verification walker, and runtime flag parsing.
#include "glimmer_pastree.hpp"
#include "glimmer_runtime_flags.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::glimmer;

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL L%d: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

static uint16_t f32_to_bf16_trunc(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

static void verify_tree_invariants(const PastreePlan& plan, int pad_w, int vocab) {
    REQUIRE(plan.count >= 1 && plan.count <= pad_w);
    REQUIRE(plan.parent[0] == -1);
    REQUIRE(plan.depth[0] == 0);
    REQUIRE(plan.anc_mask[0] == 1u);

    for (int u = 1; u < plan.count; ++u) {
        REQUIRE(plan.ids[u] >= 0 && plan.ids[u] < vocab);
        // Canonical depth-major monotonicity.
        REQUIRE(plan.depth[u] >= plan.depth[u - 1]);
        REQUIRE(plan.depth[u] >= 1 && plan.depth[u] <= 15);
        const int p = static_cast<int>(plan.parent[u]);
        REQUIRE(p >= 0 && p < u);
        REQUIRE(plan.depth[u] == plan.depth[p] + 1);

        // Verify exact ancestor bitmask by walking parent pointers back to root.
        uint32_t expected_mask = 0u;
        int cur = u;
        int hops = 0;
        while (cur >= 0) {
            expected_mask |= (1u << static_cast<uint32_t>(cur));
            cur = static_cast<int>(plan.parent[cur]);
            ++hops;
            REQUIRE(hops <= 17);
        }
        REQUIRE(hops == static_cast<int>(plan.depth[u]) + 1);
        REQUIRE(plan.anc_mask[u] == expected_mask);
    }

    // Verify padded dummy slots (if count < pad_w) self-attend safely without NaN risk.
    for (int u = plan.count; u < pad_w; ++u) {
        REQUIRE(plan.ids[u] == plan.ids[0]);
        REQUIRE(plan.parent[u] == -1);
        REQUIRE(plan.depth[u] == 0);
        REQUIRE(plan.anc_mask[u] == (1u << static_cast<uint32_t>(u)));
    }
}

static void test_ondemand_matches_full_lattice() {
    constexpr int kVocab = 512;
    constexpr int kRank = 256;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> w_dist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> g_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> s_dist(-4.0f, 4.0f);
    std::uniform_int_distribution<int32_t> id_dist(0, kVocab - 1);

    std::vector<uint16_t> pred_cb(static_cast<size_t>(kVocab) * kRank);
    std::vector<uint16_t> succ_cb(static_cast<size_t>(kVocab) * kRank);
    for (size_t i = 0; i < pred_cb.size(); ++i) {
        pred_cb[i] = f32_to_bf16_trunc(w_dist(rng));
        succ_cb[i] = f32_to_bf16_trunc(w_dist(rng));
    }

    int memo_saved_trials = 0;
    const int widths[] = {1, 5, 8, 9, 16};

    for (int trial = 0; trial < 300; ++trial) {
        const int tree_n = widths[trial % 5];
        const int32_t anchor = id_dist(rng);
        std::vector<CpuDraftCand> cands(15 * 16);
        std::vector<int32_t> cand_ids(15 * 16);
        std::vector<float> gate(15 * kRank);
        for (float& g : gate) g = g_dist(rng);

        for (int d = 0; d < 15; ++d) {
            // Ensure distinct candidate IDs per depth row (as TopK16 produces),
            // while occasionally forcing score ties or converging token IDs across sibling branches.
            bool used[kVocab] = {};
            for (int c = 0; c < 16; ++c) {
                int32_t cid = id_dist(rng);
                while (used[cid]) cid = (cid + 1) % kVocab;
                used[cid] = true;
                float sc = s_dist(rng);
                if ((trial % 17 == 0) && c >= 2 && c <= 4) {
                    sc = cands[d * 16 + 1].score; // exact score tie test
                }
                cands[d * 16 + c] = {sc, cid};
                cand_ids[d * 16 + c] = cid;
            }
        }

        // Build full 15 x 16 x 16 = 3,840-pair lattice reference.
        std::vector<float> logp(15 * 16 * 16, -1e30f);
        bool all_valid[16];
        for (int j = 0; j < 16; ++j) all_valid[j] = true;

        for (int d = 0; d < 15; ++d) {
            const int p_lim = (d == 0) ? 1 : 16;
            const float* gate_row = gate.data() + static_cast<size_t>(d) * kRank;
            for (int ps = 0; ps < p_lim; ++ps) {
                const int32_t pid = (d == 0) ? anchor : cands[(d - 1) * 16 + ps].id;
                const uint16_t* p_row = pred_cb.data() + static_cast<size_t>(pid) * kRank;
                float raw[16];
                for (int c = 0; c < 16; ++c) {
                    const CpuDraftCand& succ = cands[d * 16 + c];
                    const uint16_t* s_row = succ_cb.data() + static_cast<size_t>(succ.id) * kRank;
                    raw[c] = succ.score + cpu_dflash_bilinear_dot32(p_row, s_row, gate_row, kRank);
                }
                float row_lp[16];
                pastree_row_log_softmax16_host(raw, all_valid, row_lp);
                std::memcpy(logp.data() + d * 256 + ps * 16, row_lp, 16 * sizeof(float));
            }
        }

        PastreePlan ref_plan{};
        build_pastree_from_lattice_host(anchor, cand_ids.data(), logp.data(), tree_n, &ref_plan, nullptr, tree_n);

        PastreePlan got_plan{};
        int dot_evals = -1;
        cpu_dflash_selector_pastree(
            pred_cb.data(), succ_cb.data(), cands.data(), gate.data(),
            &got_plan, anchor, kRank, kVocab, nullptr, tree_n, 15, &dot_evals);

        verify_tree_invariants(got_plan, tree_n, kVocab);
        REQUIRE(dot_evals >= 0 && dot_evals <= std::max(0, tree_n - 1) * 16);
        if (tree_n == 16 && dot_evals < 15 * 16) ++memo_saved_trials;

        REQUIRE(got_plan.count == ref_plan.count);
        REQUIRE(std::memcmp(&got_plan, &ref_plan, sizeof(PastreePlan)) == 0);
    }
    std::printf("[PASS] on-demand 240-dot selector == full 3,840-pair lattice (300 trials, memo_hits=%d)\n",
                memo_saved_trials);
}

static void test_adaptive_topology_and_edge_cases() {
    constexpr int kVocab = 128;
    constexpr int kRank = 64;
    std::vector<uint16_t> zero_cb(static_cast<size_t>(kVocab) * kRank, 0);
    std::vector<float> zero_gate(15 * kRank, 0.0f);

    // 1. High-confidence peaked candidates -> PASTree-16 degenerates to exact 16-node linear chain!
    std::vector<CpuDraftCand> peaked(15 * 16);
    for (int d = 0; d < 15; ++d) {
        for (int c = 0; c < 16; ++c) {
            peaked[d * 16 + c] = {(c == 0) ? 5.0f : 0.0f, 10 + (d * 7 + c) % 100};
        }
    }
    int32_t chain_ids[16] = {};
    cpu_dflash_selector_chain15(zero_cb.data(), zero_cb.data(), peaked.data(), zero_gate.data(),
                                chain_ids, nullptr, 5, kRank, kVocab, nullptr);
    PastreePlan peaked_plan{};
    int dots = 0;
    cpu_dflash_selector_pastree(zero_cb.data(), zero_cb.data(), peaked.data(), zero_gate.data(),
                                &peaked_plan, 5, kRank, kVocab, nullptr, 16, 15, &dots);
    verify_tree_invariants(peaked_plan, 16, kVocab);
    REQUIRE(peaked_plan.count == 16);
    for (int u = 0; u < 16; ++u) {
        REQUIRE(peaked_plan.depth[u] == u);
        REQUIRE(peaked_plan.parent[u] == u - 1);
        REQUIRE(peaked_plan.ids[u] == chain_ids[u]);
    }

    // 2. Uncertain 2-way tie at root -> PASTree-16 branches cleanly!
    std::vector<CpuDraftCand> branched = peaked;
    branched[0 * 16 + 0] = {10.0f, 21};
    branched[0 * 16 + 1] = {9.95f, 22};
    PastreePlan branch_plan{};
    cpu_dflash_selector_pastree(zero_cb.data(), zero_cb.data(), branched.data(), zero_gate.data(),
                                &branch_plan, 5, kRank, kVocab, nullptr, 16, 15);
    verify_tree_invariants(branch_plan, 16, kVocab);
    int depth1_children = 0;
    for (int u = 1; u < branch_plan.count; ++u) {
        if (branch_plan.parent[u] == 0) ++depth1_children;
    }
    REQUIRE(depth1_children >= 2);

    // 3. Sparse / partial cand_cnt & invalid IDs -> safe truncation + safe self-attending padding.
    uint8_t sparse_cnt[15] = {2, 1, 0};
    branched[0 * 16 + 1].id = -99; // invalid ID in slot 1 must be rejected!
    PastreePlan sparse_plan{};
    cpu_dflash_selector_pastree(zero_cb.data(), zero_cb.data(), branched.data(), zero_gate.data(),
                                &sparse_plan, 5, kRank, kVocab, sparse_cnt, 16, 15);
    verify_tree_invariants(sparse_plan, 16, kVocab);
    REQUIRE(sparse_plan.count == 3); // root + 1 valid at d=0 + 1 valid at d=1 (d=2 has cnt=0)

    std::printf("[PASS] adaptive chain degeneration, branching, and sparse safety invariants\n");
}

static void test_lossless_oracle_decode() {
    // Deterministic synthetic target oracle: next token is a hash of full prefix history.
    auto oracle_next = [](const std::vector<int32_t>& prefix) -> int32_t {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t t : prefix) {
            h ^= static_cast<uint64_t>(t + 1);
            h *= 1099511628211ULL;
        }
        return static_cast<int32_t>(1 + (h % 31)); // vocab 1..31, EOS = 31 occasionally
    };

    constexpr int32_t kEos = 31;
    constexpr int32_t kEot = 32;
    int total_chain_rounds = 0;
    int total_tree_rounds = 0;

    for (int ep = 0; ep < 100; ++ep) {
        const int max_tokens = 40 + (ep % 25);
        std::vector<int32_t> prompt = {3, static_cast<int32_t>(ep + 1), 7};

        // 1. Serial 1-token reference generation.
        std::vector<int32_t> serial_hist = prompt;
        std::vector<int32_t> serial_gen;
        int32_t first_tok = oracle_next(serial_hist);
        serial_gen.push_back(first_tok);
        while (static_cast<int>(serial_gen.size()) < max_tokens &&
               serial_gen.back() != kEos && serial_gen.back() != kEot) {
            serial_hist.push_back(serial_gen.back());
            serial_gen.push_back(oracle_next(serial_hist));
        }

        // 2. Imperfect drafter where rank-0 guess has ~35% accuracy and rank-1/2 alternatives have ~45% accuracy.
        auto run_spec = [&](bool use_tree, int& out_rounds) -> std::vector<int32_t> {
            std::vector<int32_t> kv_committed = prompt;
            std::vector<int32_t> gen;
            gen.push_back(first_tok);
            int rounds = 1;
            uint64_t step_rng = 99991ULL + static_cast<uint64_t>(ep) * 131ULL;

            while (static_cast<int>(gen.size()) < max_tokens &&
                   gen.back() != kEos && gen.back() != kEot) {
                const int rem_gen = max_tokens - static_cast<int>(gen.size());
                if (rem_gen <= 1) {
                    kv_committed.push_back(gen.back());
                    gen.push_back(oracle_next(kv_committed));
                    ++rounds;
                    break;
                }

                // Construct a synthetic 16-node chain or 16-node branching tree where the true oracle path
                // often lies along branch child #1 or #2 rather than greedy child #0.
                PastreePlan plan{};
                if (!use_tree) {
                    int32_t ids[16];
                    ids[0] = gen.back();
                    std::vector<int32_t> tmp = kv_committed;
                    for (int d = 1; d < 16; ++d) {
                        tmp.push_back(ids[d - 1]);
                        const int32_t truth = oracle_next(tmp);
                        step_rng = step_rng * 6364136223846793005ULL + 1ULL;
                        // Rank-0 guess hits truth ~35% of the time, otherwise misses by +1.
                        ids[d] = ((step_rng >> 32) % 100 < 35) ? truth : ((truth % 30) + 1);
                    }
                    build_linear_pastree_plan(ids, 16, &plan);
                } else {
                    // Build a 16-node binary/ternary tree of depth ~4 where child 0 is the 35% guess and child 1 is truth ~50% of the time.
                    plan.count = 16;
                    plan.ids[0] = gen.back();
                    plan.parent[0] = -1;
                    plan.depth[0] = 0;
                    plan.anc_mask[0] = 1u;
                    int next_u = 1;
                    for (int p = 0; p < next_u && next_u < 16; ++p) {
                        if (plan.depth[p] >= 15) continue;
                        // Reconstruct prefix up to node p.
                        std::vector<int32_t> pfx = kv_committed;
                        for (int a = 0; a <= p; ++a) {
                            if (((plan.anc_mask[p] >> static_cast<uint32_t>(a)) & 1u) != 0u) {
                                pfx.push_back(plan.ids[a]);
                            }
                        }
                        const int32_t truth = oracle_next(pfx);
                        step_rng = step_rng * 6364136223846793005ULL + 1ULL;
                        const bool hit0 = ((step_rng >> 32) % 100 < 35);
                        const int32_t c0 = hit0 ? truth : ((truth % 30) + 1);
                        const int32_t c1 = (!hit0 && ((step_rng >> 20) % 100 < 65)) ? truth : (((truth + 2) % 30) + 1);
                        const int32_t kids[2] = {c0, (c1 == c0) ? (((c0 + 3) % 30) + 1) : c1};
                        const int n_kids = (plan.depth[p] < 3) ? 2 : 1;
                        for (int k = 0; k < n_kids && next_u < 16; ++k) {
                            plan.ids[next_u] = kids[k];
                            plan.parent[next_u] = static_cast<int8_t>(p);
                            plan.depth[next_u] = static_cast<int8_t>(plan.depth[p] + 1);
                            plan.anc_mask[next_u] = plan.anc_mask[p] | (1u << static_cast<uint32_t>(next_u));
                            ++next_u;
                        }
                    }
                    plan.count = next_u;
                }

                // Evaluate target oracle at every node u in `plan` using only its ancestor mask!
                int32_t verified[16] = {};
                for (int u = 0; u < plan.count; ++u) {
                    std::vector<int32_t> pfx = kv_committed;
                    for (int a = 0; a <= u; ++a) {
                        if (((plan.anc_mask[u] >> static_cast<uint32_t>(a)) & 1u) != 0u) {
                            pfx.push_back(plan.ids[a]);
                        }
                    }
                    verified[u] = oracle_next(pfx);
                }

                TreePath16 path{};
                int32_t emitted[16] = {};
                bool hit_eos = false;
                const int commit_n = accept_pastree_host(
                    plan, verified, 16, rem_gen, kEos, kEot, path, emitted, hit_eos);
                REQUIRE(commit_n >= 1 && commit_n <= rem_gen);

                // Commit accepted node inputs into `kv_committed` (mirrors `k_commit_tree_kv`).
                for (int s = 0; s < commit_n; ++s) {
                    kv_committed.push_back(plan.ids[static_cast<int>(path.idx[s])]);
                    gen.push_back(emitted[s]);
                }
                ++rounds;
                if (hit_eos) break;
            }

            // Prefix-cache invariant: committed KV has exact length `prompt.size() + gen.size() - 1`!
            REQUIRE(kv_committed.size() == prompt.size() + gen.size() - 1);
            for (size_t i = 0; i + 1 < gen.size(); ++i) {
                REQUIRE(kv_committed[prompt.size() + i] == gen[i]);
            }
            out_rounds = rounds;
            return gen;
        };

        int r_chain = 0, r_tree = 0;
        const auto gen_chain = run_spec(false, r_chain);
        const auto gen_tree  = run_spec(true, r_tree);
        REQUIRE(gen_chain == serial_gen);
        REQUIRE(gen_tree  == serial_gen);
        total_chain_rounds += r_chain;
        total_tree_rounds  += r_tree;
    }

    REQUIRE(total_tree_rounds < total_chain_rounds);
    std::printf("[PASS] lossless multi-round oracle parity (100 episodes: chain_rounds=%d -> tree_rounds=%d, -%.1f%%)\n",
                total_chain_rounds, total_tree_rounds,
                100.0 * static_cast<double>(total_chain_rounds - total_tree_rounds) / static_cast<double>(total_chain_rounds));
}

static void test_runtime_flags() {
    auto parse_one = [](const char* val) {
        return GlimmerRuntimeFlags::from_env([&](const char* key) -> const char* {
            if (std::strcmp(key, "GLIMMER_DRAFT_TREE") == 0) return val;
            return nullptr;
        }).draft_tree_override;
    };
    REQUIRE(parse_one(nullptr) == -1);
    REQUIRE(parse_one("") == -1);
    REQUIRE(parse_one("invalid") == -1);
    REQUIRE(parse_one("pastree") == 1);
    REQUIRE(parse_one("PASTREE") == 1);
    REQUIRE(parse_one("1") == 1);
    REQUIRE(parse_one("chain") == 0);
    REQUIRE(parse_one("CHAIN") == 0);
    REQUIRE(parse_one("0") == 0);
    std::printf("[PASS] GLIMMER_DRAFT_TREE runtime flag parsing\n");
}

int main() {
    test_ondemand_matches_full_lattice();
    test_adaptive_topology_and_edge_cases();
    test_lossless_oracle_decode();
    test_runtime_flags();
    std::printf("ALL PASTREE-16 HOST TESTS PASSED\n");
    return 0;
}
