// Immutable batch construction for the padded, planar Gi* benchmark.
// Each chunk owns its dictionary and writes point arrays at input-index slots.
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

using Key = std::pair<int32_t,int32_t>;
struct Chain { int first=-1,last=-1,count=0,bucket=-1; };
struct Chunk {
    std::map<Key,int> lookup;
    std::vector<Chain> chains;
};
extern "C" int bulk_insert(const double *xy,int n,int workers,float *dx,float *dy,
                           int *bucket,int *next,int *keys,int *count,int *head) {
    const int chunks=std::min(workers,n);
    const double sy=std::sqrt(3.0)/2;
    std::vector<Chunk> storage(chunks);
    Chunk *local=storage.data();
    auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
    auto encode=^(size_t j) {
        auto &chunk=local[j];
        const int stop=int((j+1)*n/chunks);
        for (int i=int(j*n/chunks);i<stop;++i) {
            const double x=xy[2*i], y=xy[2*i+1], bf=y/sy;
            int ar=int(std::nearbyint(x+0.5*bf)),br=int(std::nearbyint(bf));
            double best=INFINITY;
            Key key;
            for (int a=ar-1;a<=ar+1;++a) for (int b=br-1;b<=br+1;++b) {
                double rx=x-(a-0.5*b),ry=y-sy*b;
                double distance=std::hypot(rx,ry);
                if (distance<best) { best=distance; key={a,b}; }
            }
            dx[i]=float(x-(key.first-0.5*key.second)); dy[i]=float(y-sy*key.second);
            auto it=chunk.lookup.try_emplace(key,int(chunk.chains.size()));
            if (it.second) chunk.chains.emplace_back();
            int rank=it.first->second;
            Chain &c=chunk.chains[rank];
            if (c.first<0) c.first=i;
            bucket[i]=rank; next[i]=c.last; c.last=i; ++c.count;
        }
    };
    if (chunks==1) encode(0); else dispatch_apply(chunks,queue,encode);
    // Join only chunk/cell boundaries. Within a cell the chain is identical
    // to sequential insertion, even if every worker chose the same key.
    std::map<Key,int> global;
    for (auto &chunk:storage) for (const auto &[key,rank]:chunk.lookup) {
        auto it=global.try_emplace(key,int(global.size()));
        int b=it.first->second;
        if (it.second) {
            keys[2*b]=key.first; keys[2*b+1]=key.second; count[b]=0; head[b]=-1;
        }
        Chain &c=chunk.chains[rank]; c.bucket=b;
        next[c.first]=head[b]; head[b]=c.last; count[b]+=c.count;
    }
    auto remap=^(size_t j) {
        for (int i=int(j*n/chunks);i<int((j+1)*n/chunks);++i)
            bucket[i]=local[j].chains[bucket[i]].bucket;
    };
    if (chunks==1) remap(0); else dispatch_apply(chunks,queue,remap);
    return int(global.size());
}
