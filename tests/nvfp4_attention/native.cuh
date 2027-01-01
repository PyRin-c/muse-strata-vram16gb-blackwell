// Exercise the shipped kernel, plus the experimental residual specialization.
#pragma once
#include "glimmer_nvfp4_attn.cuh"

namespace native {
using Tile = strata::glimmer::native_fp4::Tile;

inline void launch(int fmt, bool residual, const uint8_t* k, const uint8_t* v,
                   Tile* tiles, const float* q, float* out, float* m, float* l,
                   int t, int pos, int start, int end, cudaStream_t stream) {
    namespace fp4 = strata::glimmer::native_fp4;
    if (residual)
        fp4::launch<true>(fmt,k,v,tiles,q,out,m,l,t,pos,start,end,stream);
    else
        fp4::launch<false>(fmt,k,v,tiles,q,out,m,l,t,pos,start,end,stream);
}
} // namespace native
