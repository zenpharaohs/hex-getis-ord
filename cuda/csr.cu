// FP64 fixed-neighborhood Gi* scoring. RNG and graph construction are external.
// Sequential per-field sums and per-row moment accumulation match the C oracle;
// parallelize fields and (field,row) scores without nondeterministic atomics.
#include "gi_csr.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#ifndef GI_CSR_HOST_ONLY
#include <cuda_runtime.h>
#define GI_HD __host__ __device__
#else
#define GI_HD
#endif

static thread_local char message[512];
static void require(bool ok,const char *s) { if(!ok) throw std::invalid_argument(s); }
static size_t product(int64_t a,int64_t b) {
    require(a>0 && b>0 && uint64_t(a)<=std::numeric_limits<size_t>::max()/sizeof(double)/uint64_t(b),
            "Invalid or overflowing batch dimensions");
    return size_t(a)*size_t(b);
}
GI_HD static void moments_of(const double *x,int64_t k,double &mean,double &sd) {
    double offsets=0,variance=0;
    for(int64_t j=0;j<k;++j) offsets+=x[j]-x[0];
    mean=x[0]+offsets/double(k);
    for(int64_t j=0;j<k;++j) { double d=x[j]-mean; variance+=d*d; }
    sd=sqrt(variance/double(k));
}
GI_HD static double score(const double *x,const int64_t *ptr,const int64_t *ix,
    int64_t i,int64_t k,double mean,double sd) {
    double degree=double(ptr[i+1]-ptr[i]);
    double denominator=sqrt((double(k)*degree-degree*degree)/double(k-1))*sd;
    if(denominator<=1e-14) return 0.;
    double total=0;
    for(int64_t j=ptr[i];j<ptr[i+1];++j) total+=x[ix[j]];
    return (total-degree*mean)/denominator;
}
#ifndef GI_CSR_HOST_ONLY
static void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Device {
    void *p=nullptr;
    size_t capacity=0;
    ~Device() { if(p) cudaFree(p); }
    void reserve(size_t bytes) {
        if(bytes<=capacity) return;
        if(p) { check(cudaFree(p)); p=nullptr; capacity=0; }
        check(cudaMalloc(&p,bytes)); capacity=bytes;
    }
    template<class T> T *as() { return static_cast<T*>(p); }
    template<class T> void put(const T *src,size_t n) {
        reserve(n*sizeof(T)); check(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));
    }
    template<class T> void get(T *dst,size_t n) { check(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost)); }
};
__global__ void global_moments(const double *x,int64_t samples,int64_t k,double *means,double *sds) {
    int64_t s=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(s<samples) moments_of(x+s*k,k,means[s],sds[s]);
}
__global__ void scores(const double *x,const int64_t *ptr,const int64_t *ix,
    int64_t samples,int64_t k,int64_t rows,const double *means,const double *sds,double *z) {
    int64_t t=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(t>=samples*rows) return;
    int64_t s=t/rows,i=t%rows;
    z[t]=score(x+s*k,ptr,ix,i,k,means[s],sds[s]);
}
__global__ void accumulate(const double *z,const double *observed,int64_t samples,int64_t rows,
    int64_t *ge,int64_t *le,double *sum,double *sq,int moments) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=rows) return;
    int64_t g=ge[i],l=le[i]; double a=sum[i],b=sq[i];
    for(int64_t s=0;s<samples;++s) {
        double value=z[s*rows+i];
        g+=(value>=observed[i]-1e-12); l+=(value<=observed[i]+1e-12);
        if(moments) { a+=value; b+=value*value; }
    }
    ge[i]=g; le[i]=l; sum[i]=a; sq[i]=b;
}
static unsigned blocks(int64_t n) {
    require(n>0 && n<=int64_t(2147483647)*128,"Batch exceeds CUDA grid limits");
    return unsigned((n+127)/128);
}
#endif
struct GiCsr {
    int64_t k,m;
    std::vector<int64_t> ptr,ix;
#ifndef GI_CSR_HOST_ONLY
    int device=0;
    Device dptr,dix,x,means,sds,z,observed,ge,le,sum,sq;
    ~GiCsr() { cudaSetDevice(device); }
#endif
};
extern "C" int gi_csr_abi() { return 1; }
extern "C" const char *gi_csr_error() { return message; }
extern "C" const char *gi_csr_backend() {
#ifdef GI_CSR_HOST_ONLY
    return "host-fp64";
#else
    return "cuda-fp64";
#endif
}
extern "C" const char *gi_csr_runtime_info() {
    static thread_local char info[1024];
#ifdef GI_CSR_HOST_ONLY
    return "{\"backend\":\"host-fp64\"}";
#else
    try {
        int device,driver,runtime;
        check(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,device));
        check(cudaDriverGetVersion(&driver)); check(cudaRuntimeGetVersion(&runtime));
        char uuid[33];
        for(int j=0;j<16;++j) std::snprintf(uuid+2*j,3,"%02x",static_cast<unsigned char>(prop.uuid.bytes[j]));
        std::snprintf(info,sizeof info,
            "{\"backend\":\"cuda-fp64\",\"device\":%d,\"compute_major\":%d,\"compute_minor\":%d,"
            "\"driver\":%d,\"runtime\":%d,\"compiler_major\":%d,\"compiler_minor\":%d,\"uuid\":\"%s\"}",
            device,prop.major,prop.minor,driver,runtime,__CUDACC_VER_MAJOR__,__CUDACC_VER_MINOR__,uuid);
        return info;
    } catch(const std::exception &e) { std::snprintf(message,sizeof message,"%s",e.what()); return nullptr; }
#endif
}
extern "C" void gi_csr_free(GiCsr *c) { delete c; }
extern "C" GiCsr *gi_csr_create(int64_t k,int64_t m,const int64_t *ptr,const int64_t *ix) {
    try {
        require(k>=2 && m>=1 && ptr && ix,"Missing CSR arrays or invalid dimensions");
        product(k,m);
        require(ptr[0]==0,"CSR must start at zero");
        for(int64_t i=0;i<m;++i) {
            require(ptr[i+1]>ptr[i] && ptr[i+1]-ptr[i]<=k,"Empty or invalid binary CSR row");
            for(int64_t j=ptr[i];j<ptr[i+1];++j)
                require(ix[j]>=0 && ix[j]<k && (j==ptr[i] || ix[j]>ix[j-1]),"CSR indices must be sorted, unique, and in range");
        }
        auto c=std::make_unique<GiCsr>(); c->k=k; c->m=m;
        c->ptr.assign(ptr,ptr+m+1); c->ix.assign(ix,ix+ptr[m]);
#ifndef GI_CSR_HOST_ONLY
        check(cudaGetDevice(&c->device));
        c->dptr.put(ptr,size_t(m)+1); c->dix.put(ix,size_t(ptr[m]));
#endif
        return c.release();
    } catch(const std::exception &e) { std::snprintf(message,sizeof message,"%s",e.what()); return nullptr; }
}
extern "C" int gi_csr_accumulate(GiCsr *c,int64_t samples,const double *x,const double *observed,
    int64_t *ge,int64_t *le,double *sum,double *sq,int moments) {
    try {
        require(c && x && observed && ge && le && sum && sq && samples>0,"Invalid accumulation arguments");
        size_t cells=product(samples,c->k),zs=product(samples,c->m);
        for(size_t j=0;j<cells;++j) require(std::isfinite(x[j]),"Nonfinite field");
        for(int64_t i=0;i<c->m;++i) {
            require(std::isfinite(observed[i]) && std::isfinite(sum[i]) && std::isfinite(sq[i]),"Nonfinite threshold or moments");
            require(ge[i]>=0 && le[i]>=0 && ge[i]<=INT64_MAX-samples && le[i]<=INT64_MAX-samples,"Tail count overflow");
        }
#ifdef GI_CSR_HOST_ONLY
        for(int64_t s=0;s<samples;++s) {
            double mean,sd; moments_of(x+s*c->k,c->k,mean,sd);
            for(int64_t i=0;i<c->m;++i) {
                double z=score(x+s*c->k,c->ptr.data(),c->ix.data(),i,c->k,mean,sd);
                ge[i]+=(z>=observed[i]-1e-12); le[i]+=(z<=observed[i]+1e-12);
                if(moments) { sum[i]+=z; sq[i]+=z*z; }
            }
        }
#else
        check(cudaSetDevice(c->device));
        c->x.put(x,cells); c->observed.put(observed,size_t(c->m));
        c->ge.put(ge,size_t(c->m)); c->le.put(le,size_t(c->m));
        c->sum.put(sum,size_t(c->m)); c->sq.put(sq,size_t(c->m));
        c->means.reserve(size_t(samples)*sizeof(double)); c->sds.reserve(size_t(samples)*sizeof(double));
        c->z.reserve(zs*sizeof(double));
        global_moments<<<blocks(samples),128>>>(c->x.as<double>(),samples,c->k,c->means.as<double>(),c->sds.as<double>());
        check(cudaGetLastError());
        scores<<<blocks(int64_t(zs)),128>>>(c->x.as<double>(),c->dptr.as<int64_t>(),c->dix.as<int64_t>(),
            samples,c->k,c->m,c->means.as<double>(),c->sds.as<double>(),c->z.as<double>());
        check(cudaGetLastError());
        accumulate<<<blocks(c->m),128>>>(c->z.as<double>(),c->observed.as<double>(),samples,c->m,
            c->ge.as<int64_t>(),c->le.as<int64_t>(),c->sum.as<double>(),c->sq.as<double>(),moments);
        check(cudaGetLastError()); check(cudaDeviceSynchronize());
        c->ge.get(ge,size_t(c->m)); c->le.get(le,size_t(c->m));
        c->sum.get(sum,size_t(c->m)); c->sq.get(sq,size_t(c->m));
#endif
        return 1;
    } catch(const std::exception &e) { std::snprintf(message,sizeof message,"%s",e.what()); return 0; }
}
