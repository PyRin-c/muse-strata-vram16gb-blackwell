// After applying the Strata series, build with:
// nvcc -O3 -std=c++20 -arch=sm_120a -I vendor/Strata/engine/src/glimmer tests/decode_1m/global_verify.cu -o verify
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "glimmer_flash_attn_tc.cuh"

namespace fa = strata::glimmer::fatc;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "L%d: %s\n", __LINE__, #expr); std::exit(1); \
} } while (0)
#define CUDA_OK(expr) CHECK((expr) == cudaSuccess)

template<class T> T* allocate(size_t count) {
    T* p;
    CUDA_OK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

// The caller uses one CTA per (KV head, split) for four rows.
// Compare the inputs to the unchanged reduction, including empty split sentinels.
int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    CHECK(prop.major == 12 && prop.minor == 0);
    constexpr int capacity = 1048576;
    constexpr int parts = 4 * 32 * 32;
    constexpr int floats = parts * (128 + 2);
    constexpr int fmt = fa::kKvNvFp4V2;
    std::mt19937 rng(7901);
    auto* keys = allocate<unsigned char>(capacity * 144);
    auto* values = allocate<unsigned char>(capacity * 72);
    auto* query = allocate<float>(4 * 32 * 128);
    auto* pos = allocate<int>(1);
    auto* o = allocate<float>(floats);
    auto* m = o + parts * 128;
    auto* l = m + parts;
    const float scale = 1.0f / std::sqrt(128.0f);
    std::vector<unsigned char> packed(capacity * 144);
    for (size_t i = 0; i < packed.size(); ++i)
        packed[i] = (i % 9 == 0) ? 30 + rng() % 25 : rng() & 255;
    CUDA_OK(cudaMemcpy(keys, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    packed.resize(capacity * 72);
    for (size_t i = 0; i < packed.size(); ++i) {
        // Each 2-bit V block begins with a finite half-precision scale and offset.
        const unsigned byte = i % 36;
        packed[i] = byte == 1 ? 0x32 + rng() % 8 : byte == 3 ? 0xb2 + rng() % 12 : rng() & 255;
    }
    CUDA_OK(cudaMemcpy(values, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    std::vector<float> q(4 * 32 * 128), ref(floats), got(floats);
    auto run = [&](int p) {
        CHECK(p >= 0 && p + 4 <= capacity);
        CUDA_OK(cudaMemcpy(pos, &p, sizeof(p), cudaMemcpyHostToDevice));
        for (float& x : q) x = (int(rng() % 4001) - 2000) * 0.001f;
        CUDA_OK(cudaMemcpy(query, q.data(), q.size()*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(o, 0, floats*sizeof(float)));
        CHECK(fa::launch_gqa16_splitk_tc(fmt, query, keys, values, o, m, l, pos, 4, 32, 2, 128,
                                         0, 0, true, scale, 32, 12, nullptr));
        CUDA_OK(cudaMemcpy(ref.data(), o, floats*sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemset(o, 0, floats*sizeof(float)));
        fa::detail::wavefront<fmt, 2><<<dim3(2, 1, 32), 384>>>(query, keys, values, o, m, l, pos, 4, scale);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemcpy(got.data(), o, floats*sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(), got.data(), floats*sizeof(float)) != 0) {
            for (int i=0; i<floats; ++i) {
                if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "Mismatch at pos=%d, index=%d: %g vs %g\n", p, i, ref[i], got[i]);
                    return false;
                }
            }
        }
        return true;
    };
    int count = 0;
    for (int p : {0, 1, 28, 29, 31, 32, 1019, 1020, 1021, 2043, 2044, 2045, 2559, 3071, 65535, capacity-4}) {
        CHECK(run(p));
        ++count;
    }
    for (int i=0; i<32; ++i) {
        CHECK(run(capacity-2048+i));
        CHECK(run(capacity-2048+32*i));
        count += 2;
    }
    for (void* p : std::vector<void*>{keys, values, query, pos, o}) CUDA_OK(cudaFree(p));
    std::printf("%d cases: split outputs, maxima and sums match bit-for-bit\n", count);
}
