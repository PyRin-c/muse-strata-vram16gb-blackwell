// Compile with nvcc -O3 -std=c++20 -arch=sm_120a -I vendor/Strata/engine/src/glimmer
// after applying the patch series. Run on SM120 with GLIMMER_S4_GLOBAL=1.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "glimmer_flash_attn_tc.cuh"

namespace fa = strata::glimmer::fatc;

#define REQUIRE(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "L%d: %s\n", __LINE__, #expr); std::exit(1); \
} } while (0)
#define CUDA_OK(expr) REQUIRE((expr) == cudaSuccess)

template<class T>
T* upload(const std::vector<T>& data) {
    T* result;
    CUDA_OK(cudaMalloc(&result, data.size() * sizeof(T)));
    CUDA_OK(cudaMemcpy(result, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return result;
}

static void compare(fa::S4Global& state, int pos, int t, int step, bool expect_fast) {
    const int length = pos + t;
    const bool seg = step < length;
    const int nr = t * 32;
    const int count = nr * 128;
    const float scale = 1.f / std::sqrt(128.f);
    // Pad physically and poison the logical tail, including unaligned starts and final segments.
    std::vector<__half> keys(((length + 63) & ~63) * 256), values(keys.size());
    std::vector<float> queries(((t + 127) & ~127) * 4096);
    for (int i = 0; i < count; ++i) queries[i] = 5.f * std::sin(.19f * i);
    for (int i = 0; i < int(keys.size()); ++i) {
        keys[i] = __float2half(std::cos(.13f * i));
        values[i] = __float2half(i < length * 256 ? std::sin(i * .057f) : std::numeric_limits<float>::quiet_NaN());
    }
    auto* q = upload(queries);
    auto* k = upload(keys);
    auto* v = upload(values);
    auto* dpos = upload(std::vector<int>{pos});
    std::vector<float> ref(queries.size() + 2 * nr, 0.f), got(ref.size());
    float* outputs[] = {upload(ref), upload(ref)};
    for (int first = 0; first < length; first += step) {
        const int end = std::min(length, first + step);
        const bool last = end == length;
        const auto before = state.single + state.segmented;
        for (int variant = 0; variant < 2; ++variant) {
            float* out = outputs[variant];
            float* m = out + queries.size();
            const fa::StagedGlobal stage{variant ? &state : nullptr, pos, length};
            if (seg) {
                REQUIRE(fa::launch_flash_prefill_gqa16_seg(
                    q, k + first * 256, v + first * 256, out, m, m + nr, dpos, t,
                    32, 2, 128, first, end, last, scale, nullptr, stage));
            } else {
                REQUIRE(fa::launch_flash_prefill_gqa16_tc(
                    fa::kKvFp16, q, k, v, out, dpos, t, 32, 2, 128, 0, length, scale, 12, nullptr, stage));
            }
        }
        REQUIRE(state.single + state.segmented == before + (expect_fast ? 1 : 0));
        CUDA_OK(cudaMemcpy(ref.data(), outputs[0], ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(got.data(), outputs[1], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float x : got) REQUIRE(std::isfinite(x));
        REQUIRE(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0);
    }
    for (auto* ptr : outputs) CUDA_OK(cudaFree(ptr));
    CUDA_OK(cudaFree(q));
    CUDA_OK(cudaFree(k));
    CUDA_OK(cudaFree(v));
    CUDA_OK(cudaFree(dpos));
    std::printf("pos=%d T=%d step=%d fast=%d OK\n", pos, t, step, int(expect_fast));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    fa::S4Global state;
    state.init(prop);
    REQUIRE(state.requested && state.ready);
    fa::StagedGlobal full{&state, 512, 1024};
    REQUIRE(!full.select(512, 32, 2, 4096, 0, 1024, true, false, nullptr)); // SWA
    REQUIRE(!full.select(512, 32, 2, 0, 0, 512, true, false, nullptr));     // wrap
    REQUIRE(!full.select(512, 32, 2, 0, 0, 1023, true, true, nullptr));     // partial segment
    REQUIRE(!full.select(1024, 32, 2, 0, 0, 1536, true, false, nullptr));   // context limit
    REQUIRE(!full.select(512, 32, 2, 0, 0, 1024, false, true, nullptr));    // wrong last flag
    compare(state, 649, 512, 1161, false);
    compare(state, 32905, 512, 32768, false);
    compare(state, 1024, 193, 1217, false);
    compare(state, 1024, 512, 1536, true);
    compare(state, 128, 2048, 512, true); // early return in non-final segments
    compare(state, 32768, 512, 32768, true);
    prop.sharedMemPerBlockOptin = 65536;
    fa::S4Global small;
    small.init(prop);
    REQUIRE(!small.ready);
    compare(small, 1024, 512, 1536, false);
}
