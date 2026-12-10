// Included after the shared CSR types/kernels. No approximate distribution
// samplers: integer rejection + Fisher-Yates (classic) / Floyd (count slots).
extern "C" const char *gi_csr_null_rng_version() {
#ifdef GI_COUNT_STALE_ALIAS
    return "philox4x32-10-stale-alias-v1";
#else
    return "philox4x32-10-floyd-slots-v2";
#endif
}
#ifndef GI_CSR_HOST_ONLY
// Lemire multiply-high rejection. Discard the incomplete residue interval;
// modulo alone would bias non-power-of-two bounds.
__device__ static uint32_t uniform_below(curandStatePhilox4_32_10_t &rng,uint32_t bound) {
    uint32_t threshold=uint32_t(-bound)%bound;
    for(;;) {
        uint64_t wide=uint64_t(curand(&rng))*uint64_t(bound);
        if(uint32_t(wide)>=threshold) return uint32_t(wide>>32);
    }
}
__global__ void generate_classic(double *out,const double *rates,int64_t k,
    int64_t samples,uint64_t seed,uint64_t first) {
    int64_t s=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(s>=samples) return;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed,2*(first+uint64_t(s)),0,&rng);
    double *v=out+s*k;
    for(int64_t i=0;i<k;++i) v[i]=rates[i];
    for(int64_t i=k-1;i>0;--i) {
        uint32_t j=uniform_below(rng,uint32_t(i+1));
        double t=v[i]; v[i]=v[j]; v[j]=t;
    }
}
__device__ static uint32_t slot_hash(uint32_t x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
__device__ static uint32_t slot_position(int32_t *set,int64_t stride,int64_t sample,
                                        uint32_t mask,int32_t value) {
    uint32_t pos=slot_hash(uint32_t(value))&mask;
    while(set[int64_t(pos)*stride+sample]!=-1 && set[int64_t(pos)*stride+sample]!=value)
        pos=(pos+1)&mask;
    return pos;
}
__global__ void generate_count(double *out,int32_t *selected,const int64_t *counts,
    const int32_t *populations,const int32_t *resistant,const int32_t *cumulative,
    const double *denominators,int64_t years,int64_t k,
    int64_t samples,uint64_t seed,uint64_t first,int64_t *raw) {
    int64_t s=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(s>=samples) return;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed,2*(first+uint64_t(s))+1,0,&rng);
    double *v=out+s*k;
    for(int64_t i=0;i<k;++i) v[i]=0;
    for(int64_t y=0;y<years;++y) {
        int32_t n=populations[y],r=resistant[y];
        bool complement=r>n/2;
        int32_t draws=complement ? n-r : r;
        for(int64_t i=0;i<k;++i) {
            int64_t base=complement ? counts[y*k+i] : 0;
            v[i]+=double(base);
            if(raw) raw[(s*years+y)*k+i]=base;
        }
        if(!draws) continue;
        uint32_t capacity=1;
        while(capacity<2*uint32_t(draws)) capacity<<=1;
        // Floyd's exact uniform subset: keep selected slot IDs, not a copy of
        // all N population labels. Open-addressing load is <=1/2. Each thread
        // owns its column; no atomics or cross-permutation communication.
        for(uint32_t j=0;j<capacity;++j) selected[int64_t(j)*samples+s]=-1;
        int delta=complement ? -1 : 1;
        for(int32_t j=n-draws;j<n;++j) {
            int32_t chosen=int32_t(uniform_below(rng,uint32_t(j)+1));
            uint32_t pos=slot_position(selected,samples,s,capacity-1,chosen);
            if(selected[int64_t(pos)*samples+s]==chosen) {
                chosen=j; // j is greater than every previously inserted slot.
                pos=slot_position(selected,samples,s,capacity-1,chosen);
            }
            selected[int64_t(pos)*samples+s]=chosen;
            // upper_bound over cumulative capacities handles zero-area cells.
            int64_t lo=0,hi=k;
            while(lo<hi) { int64_t mid=lo+(hi-lo)/2;
                if(cumulative[y*k+mid]<=chosen) lo=mid+1; else hi=mid; }
            v[lo]+=delta;
            if(raw) raw[(s*years+y)*k+lo]+=delta;
        }
    }
    for(int64_t i=0;i<k;++i) v[i]/=denominators[i];
}
#ifdef GI_COUNT_STALE_ALIAS
#include "count_alias.inc"
#endif
static void null_range(GiCsr *c,uint64_t first,int64_t samples) {
    require(c && c->nulls,"Null model not configured");
    require(samples>0 && first<(uint64_t(1)<<63) &&
        uint64_t(samples)<=(uint64_t(1)<<63)-first,"Invalid/overflowing absolute permutation range");
    require(samples<=int64_t(2147483647)*64,"Batch exceeds CUDA grid limits");
    c->profile_valid=false;
    check(cudaSetDevice(c->device));
}
static void null_reserve(GiCsr *c,int64_t samples) {
    auto &n=*c->nulls;
    c->x.reserve(product(samples,c->k)*sizeof(double));
    c->means.reserve(size_t(samples)*sizeof(double)); c->sds.reserve(size_t(samples)*sizeof(double));
    c->z.reserve(product(samples,c->m)*sizeof(double));
    if(n.scratch_slots) n.pool.reserve(product(samples,n.scratch_slots*int64_t(sizeof(int32_t))));
}
static void null_generate(GiCsr *c,uint64_t seed,uint64_t first,int64_t samples,int method,int64_t *raw=nullptr) {
    auto &n=*c->nulls;
    unsigned grid=unsigned((samples+n.threads-1)/n.threads);
    if(method==0)
        generate_classic<<<grid,n.threads>>>(c->x.as<double>(),n.rates.as<double>(),c->k,samples,seed,first);
    else {
#ifdef GI_COUNT_STALE_ALIAS
        generate_count_alias<<<grid,n.threads>>>(c->x.as<double>(),n.pool.as<int32_t>(),n.counts.as<int64_t>(),
            n.populations.as<int32_t>(),n.resistant.as<int32_t>(),n.alias_thresholds.as<uint32_t>(),
            n.alias_indices.as<int32_t>(),n.denominators.as<double>(),n.years,c->k,samples,seed,first,raw);
#else
        generate_count<<<grid,n.threads>>>(c->x.as<double>(),n.pool.as<int32_t>(),n.counts.as<int64_t>(),
            n.populations.as<int32_t>(),n.resistant.as<int32_t>(),n.cumulative.as<int32_t>(),
            n.denominators.as<double>(),n.years,c->k,samples,seed,first,raw);
#endif
    }
    check(cudaGetLastError());
}
static void null_score(GiCsr *c,int64_t samples,int method) {
    auto &n=*c->nulls;
    global_moments<<<blocks(samples),128>>>(c->x.as<double>(),samples,c->k,c->means.as<double>(),c->sds.as<double>());
    check(cudaGetLastError());
    scores<<<blocks(int64_t(product(samples,c->m))),128>>>(c->x.as<double>(),c->dptr.as<int64_t>(),c->dix.as<int64_t>(),
        samples,c->k,c->m,c->means.as<double>(),c->sds.as<double>(),c->z.as<double>());
    check(cudaGetLastError());
    accumulate<<<blocks(c->m),128>>>(c->z.as<double>(),c->observed.as<double>(),samples,c->m,
        n.ge.as<int64_t>()+method*c->m,n.le.as<int64_t>()+method*c->m,
        c->sum.as<double>(),c->sq.as<double>(),method==1);
    check(cudaGetLastError());
}
struct NullEvents {
    cudaEvent_t start=nullptr,middle=nullptr,stop=nullptr;
    ~NullEvents() {
        if(start) cudaEventDestroy(start);
        if(middle) cudaEventDestroy(middle);
        if(stop) cudaEventDestroy(stop);
    }
    void create() { check(cudaEventCreate(&start)); check(cudaEventCreate(&middle)); check(cudaEventCreate(&stop)); }
};
#endif
extern "C" int gi_csr_null_model(GiCsr *c,int64_t years,const int64_t *counts,
    const int64_t *year_resistant,const double *rates) {
    try {
#ifdef GI_CSR_HOST_ONLY
        throw std::runtime_error("Null generation requires a CUDA build");
#else
        require(c && years>0 && years<=INT32_MAX && c->k<=INT32_MAX && counts && year_resistant && rates,
            "Invalid null model arguments");
        product(years,c->k);
        auto model=std::make_unique<NullModel>(); model->years=years;
        std::vector<int32_t> populations(years),resistant(years),cumulative(size_t(years*c->k));
        std::vector<int64_t> denominator(c->k);
#ifdef GI_COUNT_STALE_ALIAS
        std::vector<uint32_t> thresholds(size_t(years*c->k));
        std::vector<int32_t> aliases(size_t(years*c->k));
#endif
        int64_t total=0;
        for(int64_t y=0;y<years;++y) {
            int64_t population=0;
            for(int64_t i=0;i<c->k;++i) {
                int64_t value=counts[y*c->k+i];
                require(value>=0 && value<=INT32_MAX-population,"Year population exceeds int32 or negative count");
                population+=value; denominator[i]+=value;
                cumulative[size_t(y*c->k+i)]=int32_t(population);
            }
            require(total<=(int64_t(1)<<53)-population,"Total population exceeds exact FP64 integer range");
            require(year_resistant[y]>=0 && year_resistant[y]<=population,"Resistance total outside population");
            total+=population;
            populations[y]=int32_t(population); resistant[y]=int32_t(year_resistant[y]);
            model->max_population=std::max(model->max_population,population);
            int64_t draws=std::min(year_resistant[y],population-year_resistant[y]);
#ifdef GI_COUNT_STALE_ALIAS
            if(draws) {
                require(count_alias_build(counts+y*c->k,int32_t(c->k),thresholds.data()+y*c->k,
                                          aliases.data()+y*c->k)==0,"Invalid count alias table");
                model->scratch_slots=c->k;
            }
#else
            int64_t capacity=draws ? 1 : 0;
            while(capacity<2*draws) capacity*=2;
            model->scratch_slots=std::max(model->scratch_slots,capacity);
#endif
        }
        std::vector<double> denominators(c->k);
        for(int64_t i=0;i<c->k;++i) {
            require(denominator[i]>0 && std::isfinite(rates[i]) && rates[i]>=0 && rates[i]<=1,
                "Need positive site denominators and finite rates in [0,1]");
            denominators[i]=double(denominator[i]);
        }
        check(cudaSetDevice(c->device));
        model->counts.put(counts,size_t(years*c->k));
        model->populations.put(populations.data(),populations.size());
        model->resistant.put(resistant.data(),resistant.size());
#ifdef GI_COUNT_STALE_ALIAS
        model->alias_thresholds.put(thresholds.data(),thresholds.size());
        model->alias_indices.put(aliases.data(),aliases.size());
#else
        model->cumulative.put(cumulative.data(),cumulative.size());
#endif
        model->denominators.put(denominators.data(),denominators.size()); model->rates.put(rates,size_t(c->k));
        c->nulls=std::move(model); c->profile_valid=false;
#endif
        return 1;
    } catch(const std::exception &e) { std::snprintf(message,sizeof message,"%s",e.what()); return 0; }
}

extern "C" int64_t gi_csr_null_scratch_slots(GiCsr *c) {
    return c && c->nulls ? c->nulls->scratch_slots : -1;
}
extern "C" int gi_csr_null_threads(GiCsr *c,int threads) {
    try {
        require(c && c->nulls && (threads==64 || threads==128 || threads==256),"Need null model and 64/128/256 threads");
        c->nulls->threads=threads; c->nulls->profile_valid=false; return 1;
    } catch(const std::exception &e) { std::snprintf(message,sizeof message,"%s",e.what()); return 0; }
}
extern "C" int gi_csr_null_fields(GiCsr *c,uint64_t seed,uint64_t first,int64_t samples,
    int method,double *fields,int64_t *year_counts) {
    try {
#ifdef GI_CSR_HOST_ONLY
        throw std::runtime_error("Null generation requires a CUDA build");
#else
        null_range(c,first,samples);
        c->nulls->profile_valid=false;
        require(fields && (method==0 || method==1) && !(method==0 && year_counts),"Invalid field export arguments");
        null_reserve(c,samples);
        int64_t *raw=nullptr;
        if(year_counts) {
            c->nulls->year_counts.reserve(product(samples,c->nulls->years*c->k)*sizeof(int64_t));
            raw=c->nulls->year_counts.as<int64_t>();
        }
        null_generate(c,seed,first,samples,method,raw);
        check(cudaDeviceSynchronize());
        c->x.get(fields,size_t(samples*c->k));
        if(raw) c->nulls->year_counts.get(year_counts,size_t(samples*c->nulls->years*c->k));
        c->profile_valid=false;
#endif
        return 1;
    } catch(const std::exception &e) { std::snprintf(message,sizeof message,"%s",e.what()); return 0; }
}
extern "C" int gi_csr_null_simulate(GiCsr *c,uint64_t seed,uint64_t first,int64_t samples,int64_t batch,
    const double *observed,int64_t *ge,int64_t *le,double *sum,double *sq,double *timings) {
    try {
        if(c && c->nulls) c->nulls->profile_valid=false;
#ifdef GI_CSR_HOST_ONLY
        throw std::runtime_error("Null generation requires a CUDA build");
#else
        null_range(c,first,samples);
        require(batch>0 && observed && ge && le && sum && sq,"Invalid resident simulation arguments");
        batch=std::min(batch,samples);
        for(int64_t i=0;i<c->m;++i) {
            require(std::isfinite(observed[i]) && std::isfinite(sum[i]) && std::isfinite(sq[i]),"Nonfinite thresholds or moments");
            for(int method=0;method<2;++method) {
                int64_t j=method*c->m+i;
                require(ge[j]>=0 && le[j]>=0 && ge[j]<=INT64_MAX-samples && le[j]<=INT64_MAX-samples,"Tail count overflow");
            }
        }
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        auto &n=*c->nulls;
        std::fill(n.profile,n.profile+4,0.);
        null_reserve(c,batch);
        c->observed.put(observed,size_t(c->m)); n.ge.put(ge,size_t(2*c->m)); n.le.put(le,size_t(2*c->m));
        c->sum.put(sum,size_t(c->m)); c->sq.put(sq,size_t(c->m));
        auto uploaded=Clock::now();
        double generation=0,scoring=0;
        NullEvents events;
        if(timings) events.create();
        for(int64_t done=0;done<samples;) {
            int64_t count=std::min(batch,samples-done);
            for(int method=0;method<2;++method) {
                if(timings) check(cudaEventRecord(events.start));
                null_generate(c,seed,first+uint64_t(done),count,method);
                if(timings) check(cudaEventRecord(events.middle));
                null_score(c,count,method);
                if(timings) {
                    check(cudaEventRecord(events.stop)); check(cudaEventSynchronize(events.stop));
                    float milliseconds=0;
                    check(cudaEventElapsedTime(&milliseconds,events.start,events.middle));
                    generation+=milliseconds/1000.; n.profile[method]+=milliseconds/1000.;
                    check(cudaEventElapsedTime(&milliseconds,events.middle,events.stop));
                    scoring+=milliseconds/1000.; n.profile[2+method]+=milliseconds/1000.;
                }
            }
            done+=count;
        }
        check(cudaDeviceSynchronize()); auto completed=Clock::now();
        n.ge.get(ge,size_t(2*c->m)); n.le.get(le,size_t(2*c->m));
        c->sum.get(sum,size_t(c->m)); c->sq.get(sq,size_t(c->m));
        auto end=Clock::now();
        if(timings) {
            timings[0]=std::chrono::duration<double>(uploaded-start).count(); timings[1]=generation; timings[2]=scoring;
            timings[3]=std::chrono::duration<double>(end-completed).count(); timings[4]=std::chrono::duration<double>(end-start).count();
            n.profile_valid=true;
        }
        c->profile_valid=false;
#endif
        return 1;
    } catch(const std::exception &e) { std::snprintf(message,sizeof message,"%s",e.what()); return 0; }
}

extern "C" int gi_csr_null_last_profile(GiCsr *c,double *seconds4) {
    if(!c || !c->nulls || !seconds4 || !c->nulls->profile_valid) {
        std::snprintf(message,sizeof message,"No successful profiled null simulation"); return 0;
    }
    std::copy(c->nulls->profile,c->nulls->profile+4,seconds4); return 1;
}
