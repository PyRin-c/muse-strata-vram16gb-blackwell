// Benchmark the same Glimmer attention layer with the same byte-packed inputs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include "native.cuh"
namespace fa = strata::glimmer::fatc;
#define CHECK(x) do { if(!(x)) { std::fprintf(stderr,"line %d: %s failed\n",__LINE__,#x); std::exit(1); } } while(0)
#define CUDA(x) do { auto err=(x); if(err!=cudaSuccess){std::fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(err));std::exit(1);} } while(0)
using Bytes=std::vector<uint8_t>;
using Floats=std::vector<float>;

template<class T>
struct Device {
    T* p=nullptr;
    explicit Device(size_t n) { CUDA(cudaMalloc(&p,n*sizeof(T))); }
    explicit Device(const std::vector<T>& v):Device(v.size()) {
        CUDA(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    Device(const Device&)=delete;
    ~Device(){cudaFree(p);}
};

struct Input {
    int fmt=5, t=128, len=128, layer=-1;
    Floats q;
    Bytes k,v;
    void read(const char* path) {
        std::ifstream file(path,std::ios::binary);
        int h[5];
        CHECK(file.read(reinterpret_cast<char*>(h),sizeof(h)) && h[0]==0x41345031);
        fmt=h[1]; t=h[2]; len=h[3]; layer=h[4];
        CHECK((fmt==5 || fmt==6) && t>0 && t<=2048 && t%128==0 && len>=t && len<=1048576 && len%t==0);
        q.resize(t*4096); k.resize(len*144); v.resize(len*(fmt==5?144:72));
        CHECK(file.read(reinterpret_cast<char*>(q.data()),q.size()*4));
        CHECK(file.read(reinterpret_cast<char*>(k.data()),k.size()));
        CHECK(file.read(reinterpret_cast<char*>(v.data()),v.size()));
        CHECK(file.peek()==EOF);
    }
};

// Exact representable keys: K[i] points along coordinate i, V encodes
// the token, channel and KV head. Q requests a valid token or a future one.
static float sign(int i,int h,int d) {
    unsigned x=unsigned(1+i+128*h+256*d)*2654435761u;
    x^=x>>13; x*=0x85ebca6bu;
    return (x>>31) ? 1.f : -1.f;
}
static int target(int i,int h) {
    return h%4==0 ? i : (h%4==1 ? (i*37+13)%128 : (i+h*11)%(i+1));
}
static Input known(int fmt) {
    Input x; x.fmt=fmt;
    x.q.assign(128*4096,0); x.k.assign(128*144,0); x.v.assign(128*(fmt==5?144:72),0);
    for(int i=0;i<128;i++){
        for(int h=0;h<32;h++) x.q[(i*32+h)*128+target(i,h)]=384.f;
        for(int h=0;h<2;h++) {
            auto* k=x.k.data()+(i*2+h)*72;
            k[i/16*9]=56; k[i/16*9+1+i%16/2]=2<<((i%2)*4);
            auto* v=x.v.data()+(i*2+h)*(fmt==5?72:36);
            if(fmt==6) { // scale=1, min=-1 (FP16 little endian).
                v[0]=0;v[1]=60;v[2]=0;v[3]=188;
            }
            for(int d=0;d<128;d++) {
                bool neg=sign(i,h,d)<0;
                if(fmt==5) {
                    v[d/16*9]=56;
                    v[d/16*9+1+d%16/2]|=(neg?10:2)<<((d%2)*4);
                } else if(!neg) v[4+d/4]|=2<<(2*(d%4));
            }
        }
    }
    return x;
}

struct Bench {
    const Input& x;
    int step;
    Device<float> q,out,m,l;
    Device<uint8_t> k,v,tmp;
    Device<int> pos;
    fa::S4Global s4;
    Bench(const Input& in, int seg):x(in),step(std::min(seg,x.len)),q(x.q),out(x.q.size()),
        m(x.t*32),l(x.t*32),k(x.k),v(x.v),tmp(size_t(step)*1024),pos(std::vector<int>{x.len-x.t}) {
        CHECK(step>=x.t && step%x.t==0);
        cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0));
        s4.init(prop); CHECK(s4.ready);
    }
    void run(int variant) {
        const int t=x.t, length=x.len;
        const float scale=1.f/std::sqrt(128.f);
        for(int start=0;start<length;start+=step) {
            int end=std::min(length,start+step);
            bool last=end==length;
            if(variant==0) {
                auto* sk=reinterpret_cast<__half*>(tmp.p);
                auto* sv=sk+step*256;
                CHECK(fa::launch_stage_kv_to_fp16(x.fmt,k.p,v.p,sk,sv,pos.p,end-start,t,2,nullptr,start));
                fa::StagedGlobal stage{&s4,length-t,length};
                if(step==length) {
                    CHECK(fa::launch_flash_prefill_gqa16_tc(fa::kKvFp16,q.p,sk,sv,out.p,pos.p,
                        t,32,2,128,0,length,scale,12,nullptr,stage));
                } else {
                    CHECK(fa::launch_flash_prefill_gqa16_seg(q.p,sk,sv,out.p,m.p,l.p,pos.p,
                        t,32,2,128,start,end,last,scale,nullptr,stage));
                }
                CHECK(s4.fallback==0 && s4.single+s4.segmented>0);
            } else {
                auto* tiles=reinterpret_cast<native::Tile*>(tmp.p);
                native::launch(x.fmt,variant==2,k.p,v.p,tiles,q.p,out.p,m.p,l.p,t,length-t,start,end,nullptr);
                CUDA(cudaGetLastError());
            }
        }
    }
    Floats output(int method) {
        CUDA(cudaMemset(out.p,255,x.q.size()*sizeof(float)));
        run(method);
        Floats result(x.q.size());
        CUDA(cudaMemcpy(result.data(),out.p,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(float y:result) CHECK(std::isfinite(y));
        return result;
    }
};
static void selftest() {
    for(int fmt:{5,6}) {
        auto x=known(fmt);
        Bench b(x,128);
        for(int method=0;method<3;method++) {
            auto y=b.output(method);
            double maxerr=0;
            for(int i=0;i<128;i++) for(int h=0;h<32;h++) for(int d=0;d<128;d++) {
                int a=target(i,h);
                double want=0;
                if(a<=i) want=sign(a,h/16,d);
                else {
                    for(int j=0;j<=i;j++) want+=sign(j,h/16,d);
                    want/=i+1;
                }
                maxerr=std::max(maxerr,std::abs(y[(i*32+h)*128+d]-want));
            }
            std::printf("fmt=%d method=%d max_err=%.7f\n",fmt,method,maxerr);
            CHECK(maxerr<0.04);
            // A later large V must not affect earlier outputs via a shared
            // quantization scale. Split inside each of the eight groups.
            for(int cut=1;cut<128;cut+=17) {
                auto later=x;
                for(int i=cut;i<128;++i) for(int h=0;h<2;++h) {
                    auto* v=later.v.data()+(i*2+h)*(fmt==5?72:36);
                    if(fmt==5) {
                        for(int d=0;d<8;++d) v[9*d]=104; // 64
                    } else {
                        v[1]=84; v[3]=212; // scale=64, min=-64
                    }
                }
                Bench changed(later,128);
                auto z=changed.output(method);
                CHECK(std::equal(y.begin(),y.begin()+cut*4096,z.begin()));
                CHECK(y!=z);
            }
        }
    }
}

struct Metrics { double rel,cosine; };
static Metrics compare(const Floats& y,const Floats& ref) {
    double d=0,yy=0,rr=0,p=0;
    for(size_t i=0;i<y.size();i++){
        double a=y[i],b=ref[i];
        d+=(a-b)*(a-b); yy+=a*a; rr+=b*b; p+=a*b;
    }
    CHECK(rr>0 && yy>0);
    return {std::sqrt(d/rr),p/std::sqrt(yy*rr)};
}
static float median(Floats v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}
static void measure(const char* path, int seg, int repeats) {
    Input x; x.read(path);
    Bench b(x,seg);
    auto ref=b.output(0);
    auto a=compare(b.output(1),ref);
    auto c=compare(b.output(2),ref);
    cudaEvent_t e,f;
    CUDA(cudaEventCreate(&e)); CUDA(cudaEventCreate(&f));
    Floats times[3];
    for(int r=0;r<repeats+3;r++) for(int j=0;j<3;j++){
        int method=(r+j)%3;
        CUDA(cudaEventRecord(e)); b.run(method); CUDA(cudaEventRecord(f)); CUDA(cudaEventSynchronize(f));
        float ms; CUDA(cudaEventElapsedTime(&ms,e,f));
        if(r>=3) times[method].push_back(ms);
    }
    CUDA(cudaEventDestroy(e)); CUDA(cudaEventDestroy(f));
    std::printf("%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f\n",
        x.fmt,x.len,x.t,b.step,x.layer,median(times[0]),median(times[1]),median(times[2]),
        a.rel,a.cosine,c.rel,c.cosine);
    std::fflush(stdout);
}
int main(int argc,char** argv) {
    if(argc==1) { selftest(); return 0; }
    CHECK(argc>=4);
    int seg=std::atoi(argv[1]), reps=std::atoi(argv[2]);
    CHECK(seg>=128 && seg<=1048576 && reps>0 && reps<=101 && reps%2==1);
    std::puts("fmt,length,chunk,segment,layer,s4_ms,fp4_ms,qres_ms,fp4_rel_l2,fp4_cos,qres_rel_l2,qres_cos");
    for(int i=3;i<argc;++i) measure(argv[i],seg,reps);
}
