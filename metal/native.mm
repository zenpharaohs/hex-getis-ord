#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "gistar.h"
#include "shader_source.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <tuple>
using std::fabs;
using std::fmax;
#define ADDR
#define LOCAL
#include "traverse.h"
#include "export.inc"
static_assert(sizeof(Node)==36 && sizeof(PackedSite)==20 && sizeof(Answer)==8);
extern "C" int bulk_insert(const double *,int,int,float *,float *,int *,int *,int *,int *,int *);

static thread_local char last_error[512];
extern "C" const char *gi_error() { return last_error; }
static void fail(const char *message) { throw std::runtime_error(message); }
using Clock=std::chrono::steady_clock;
struct GiContext {
    id<MTLDevice> dev=nil;
    id<MTLCommandQueue> queue=nil;
    id<MTLComputePipelineState> pipeline=nil, precise=nil;
};
struct GiIndex {
    GiContext context;
    std::mutex lock;
    std::vector<int> ids,active;
    std::vector<double> xy;
    std::vector<PackedSite> points;
    std::vector<Node> nodes;
    std::vector<Answer> answers;
    std::vector<CutoffPage> pages;
    std::vector<Answer> corrections;
    id<MTLBuffer> buffers[5]={};
    int mode=0;
    double spacing,sd,mean;
    std::vector<ValuePart> parts;
    std::vector<SumState> states;
    std::vector<double> correction_value;
    id<MTLBuffer> partBuffer=nil,stateBuffer=nil;
};
extern "C" GiContext *gi_context(int host) {
    @autoreleasepool { try {
        auto c=std::make_unique<GiContext>();
        if (!host) {
            c->dev=MTLCreateSystemDefaultDevice();
            if (!c->dev) fail("No Metal device");
            NSError *error=nil;
            MTLCompileOptions *opts=[MTLCompileOptions new]; opts.mathMode=MTLMathModeSafe;
            auto lib=[c->dev newLibraryWithSource:[NSString stringWithUTF8String:shader_source] options:opts error:&error];
            if (!lib) fail(error.localizedDescription.UTF8String ?: "Metal shader compilation failed");
            c->pipeline=[c->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"score_pages"] error:&error];
            c->precise=[c->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"score_precision"] error:&error];
            c->queue=[c->dev newCommandQueue];
            if (!c->pipeline || !c->precise || !c->queue) fail(error.localizedDescription.UTF8String ?: "Metal initialization failed");
        }
        return c.release();
    } catch(const std::exception &e) { snprintf(last_error,sizeof last_error,"%s",e.what()); return nullptr; } }
}
extern "C" void gi_close_context(GiContext *c) { delete c; }
extern "C" void gi_free(GiIndex *g) { delete g; }

// BASE7=(3,1). Its seven digits have unique (2*a+b) residues modulo seven.
struct Cell { int64_t a,b; uint32_t node; };
struct Edge { int64_t a,b; int digit; uint32_t node; };
static Edge parent(Cell c) {
    static constexpr int da[]={0,1,1,0,-1,-1,0}, db[]={0,0,1,1,0,-1,-1};
    static constexpr int ordinal[]={0,3,1,2,5,4,6};
    int digit=ordinal[((2*c.a+c.b)%7+7)%7];
    int64_t a=c.a-da[digit],b=c.b-db[digit];
    return {(2*a+b)/7,(-a+3*b)/7,digit,c.node};
}

static void make_index(GiIndex &g,const double *xy,const double *v,int n,int workers,double *phases) {
    auto last=Clock::now();
    auto phase=[&](int i) {
        auto now=Clock::now();
        if(phases) phases[i]=std::chrono::duration<double>(now-last).count();
        last=now;
    };
    long double sx=0,sy=0,sv=0;
    int64_t totalUnits=0;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(xy[2*i]) || !std::isfinite(xy[2*i+1]) || !std::isfinite(v[i]))
            fail("Expected finite coordinates and values");
        if(g.mode==2) {
            if(v[i]<0 || v[i]>INT_MAX || std::floor(v[i])!=v[i]) fail("Expected exact nonnegative integer counts");
            totalUnits+=int64_t(v[i]);
            if(totalUnits>INT_MAX) fail("Integer node sum exceeds int32");
        }
        sx+=xy[2*i]/n; sy+=xy[2*i+1]/n;
        sv+=(static_cast<long double>(v[i])-v[0])/n;
    }
    double mx=sx,my=sy,mean=v[0]+sv;
    if(g.mode==2) mean=double(totalUnits)/n;
    g.mean=mean;
    if(!std::isfinite(mean)) fail("Mean exceeds the supported numeric range");
    std::vector<double> coords(2*n);
    std::vector<float> dx(n),dy(n);
    std::vector<int> bucket(n),next(n),keys(2*n),count(n),head(n);
    double sumsq=0;
    for(int i=0;i<n;++i) {
        coords[2*i]=(xy[2*i]-mx)/g.spacing;
        coords[2*i+1]=(xy[2*i+1]-my)/g.spacing;
        if(!(fabs(coords[2*i])<=1e8 && fabs(coords[2*i+1])<=1e8))
            fail("Choose a larger cell spacing for this coordinate extent");
        double centered=v[i]-mean;
        if(fabs(centered)>FLT_MAX/n || (centered!=0 && float(centered)==0))
            fail("Value range exceeds the packed FP32 representation");
        sumsq+=centered*centered;
    }
    g.sd=std::sqrt(sumsq/n);
    int leaves=bulk_insert(coords.data(),n,workers,dx.data(),dy.data(),bucket.data(),next.data(),
                           keys.data(),count.data(),head.data());
    phase(0);
    std::vector<uint32_t> first,length,children;
    std::vector<int64_t> a(leaves),b(leaves);
    std::vector<Cell> cells;
    std::vector<int> cursor(leaves);
    g.ids.resize(n);
    int pos=0;
    for(int j=0;j<leaves;++j) {
        first.push_back(pos); length.push_back(count[j]); cursor[j]=pos; pos+=count[j];
        a[j]=keys[2*j]; b[j]=keys[2*j+1]; cells.push_back({a[j],b[j],uint32_t(j)});
    }
    for(int i=0;i<n;++i) g.ids[cursor[bucket[i]]++]=i;
    // Group by parent, then by the original Hexcore digit order. The
    // exported preorder is deterministic regardless of insertion scheduling.
    while(cells.size()>1) {
        std::vector<Edge> edges;
        edges.reserve(cells.size());
        for(auto c:cells) edges.push_back(parent(c));
        std::sort(edges.begin(),edges.end(),[](auto &l,auto &r) {
            return std::tie(l.a,l.b,l.digit)<std::tie(r.a,r.b,r.digit);
        });
        cells.clear();
        for(size_t i=0;i<edges.size();) {
            size_t start=i;
            cells.push_back({edges[i].a,edges[i].b,uint32_t(first.size())});
            first.push_back(children.size());
            do { children.push_back(edges[i++].node); }
            while(i<edges.size() && edges[i].a==edges[start].a && edges[i].b==edges[start].b);
            length.push_back(i-start);
        }
    }
    phase(1);
    g.points.resize(n); g.xy.resize(2*n);
    for(int i=0;i<n;++i) {
        int id=g.ids[i];
        g.points[i]={0,0,dx[id],dy[id],float(v[id]-mean)};
        g.xy[2*i]=xy[2*id]; g.xy[2*i+1]=xy[2*id+1];
    }
    g.nodes.resize(first.size());
    export_nodes(first.data(),length.data(),children.data(),a.data(),b.data(),g.points.data(),
                 g.nodes.data(),leaves,cells.front().node,int(first.size()));
    if(g.mode) {
        const size_t nodes=g.nodes.size();
        g.parts.resize(nodes+n);
        std::vector<double> totals(nodes);
        for(int i=0;i<n;++i) {
            double value=v[g.ids[i]];
            ValuePart &p=g.parts[nodes+i];
            if(g.mode==2) p.units=int(value);
            else p.low=float((value-mean)-double(g.points[i].v));
        }
        // Children follow their parent in preorder; propagate unrounded totals.
        for(int i=int(nodes)-1;i>=0;--i) {
            Node &node=g.nodes[i];
            double sum=0;
            if(node.length) {
                for(int j=node.first;j<node.first+node.length;++j)
                    sum+=g.mode==2 ? v[g.ids[j]] : v[g.ids[j]]-mean;
            } else {
                for(int j=i+1;j<node.after;j=g.nodes[j].after) sum+=totals[j];
            }
            totals[i]=sum;
            if(g.mode==2) g.parts[i].units=int(sum);
            else { node.total=float(sum); g.parts[i].low=float(sum-double(node.total)); }
        }
        g.correction_value.resize(n);
    }
    phase(2);
    g.corrections.resize(n);
    if(auto dev=g.context.dev) {
        auto mode=MTLResourceStorageModeShared;
        g.buffers[0]=[dev newBufferWithBytes:g.nodes.data() length:g.nodes.size()*sizeof(Node) options:mode];
        g.buffers[1]=[dev newBufferWithBytes:g.points.data() length:n*sizeof(PackedSite) options:mode];
        g.buffers[2]=[dev newBufferWithLength:n*sizeof(Answer) options:mode];
        g.buffers[3]=[dev newBufferWithLength:n*sizeof(CutoffPage) options:mode];
        g.buffers[4]=[dev newBufferWithLength:n*sizeof(int) options:mode];
        if(g.mode) {
            g.partBuffer=[dev newBufferWithBytes:g.parts.data() length:g.parts.size()*sizeof(ValuePart) options:mode];
            g.stateBuffer=[dev newBufferWithLength:n*sizeof(SumState) options:mode];
            if(!g.partBuffer || !g.stateBuffer) fail("Precision buffer allocation failed");
        }
        for(auto buf:g.buffers) if(!buf) fail("Metal buffer allocation failed");
    } else {
        if(g.mode) g.states.resize(n);
        g.answers.resize(n); g.pages.resize(n); g.active.resize(n);
    }
    phase(3);
}

extern "C" GiIndex *gi_build_sum(GiContext *ctx,const double *xy,const double *v,int n,
                             double spacing,int workers,int mode,double *phases) {
    @autoreleasepool { try {
        if(mode<0 || mode>2 || !ctx || !xy || !v || n<2 || n>INT_MAX/32 || workers<1 ||
           !std::isfinite(spacing) || spacing<=0) fail("Invalid Gi* build arguments");
        auto g=std::make_unique<GiIndex>();
        g->mode=mode; g->context=*ctx; g->spacing=spacing;
        make_index(*g,xy,v,n,workers,phases);
        return g.release();
    } catch(const std::exception &e) { snprintf(last_error,sizeof last_error,"%s",e.what()); return nullptr; } }
}

extern "C" GiIndex *gi_build(GiContext *ctx,const double *xy,const double *v,int n,
                             double spacing,int workers,double *phases) {
    return gi_build_sum(ctx,xy,v,n,spacing,workers,0,phases);
}
extern "C" int gi_score_profile(GiIndex *g,double radius,int *counts,double *z,GiScoreStats *stats) {
    @autoreleasepool { try {
        if(!g || !counts || !z || !(radius>=0) || !std::isfinite(radius))
            fail("Invalid Gi* score arguments");
        std::lock_guard<std::mutex> guard(g->lock);
        int n=int(g->points.size()),size=int(g->nodes.size());
        if(stats) *stats={};
        double scaled=radius/g->spacing;
        // All supported points lie within a 2e8 by 2e8 square in lattice units.
        if(scaled>3e8) { std::fill_n(counts,n,n); std::fill_n(z,n,NAN); return 1; }
        float r=float(scaled);
        bool metal=g->context.dev!=nil;
        Answer *answers=metal ? (Answer *)g->buffers[2].contents : g->answers.data();
        CutoffPage *pages=metal ? (CutoffPage *)g->buffers[3].contents : g->pages.data();
        int *active=metal ? (int *)g->buffers[4].contents : g->active.data();
        double rr=radius*radius;
        std::fill(g->corrections.begin(),g->corrections.end(),Answer{0,0});
        SumState *states=g->mode && metal ? (SumState *)g->stateBuffer.contents : g->states.data();
        std::fill(g->correction_value.begin(),g->correction_value.end(),0.);
        int rows=n, firstPass=1;
        while(rows) {
            auto passStart=Clock::now();
            if(metal) {
                @autoreleasepool {
                    auto cmd=[g->context.queue commandBuffer];
                    auto e=[cmd computeCommandEncoder];
                    auto pipeline=g->mode ? g->context.precise : g->context.pipeline;
                    [e setComputePipelineState:pipeline];
                    if(g->mode) {
                        [e setBuffer:g->partBuffer offset:0 atIndex:8];
                        [e setBuffer:g->stateBuffer offset:0 atIndex:9];
                        [e setBytes:&g->mode length:sizeof(g->mode) atIndex:10];
                    }
                    for(int i=0;i<3;++i) [e setBuffer:g->buffers[i] offset:0 atIndex:i];
                    [e setBuffer:g->buffers[3] offset:0 atIndex:5];
                    [e setBuffer:g->buffers[4] offset:0 atIndex:6];
                    [e setBytes:&firstPass length:sizeof(firstPass) atIndex:7];
                    [e setBytes:&size length:sizeof(size) atIndex:3];
                    [e setBytes:&r length:sizeof(r) atIndex:4];
                    [e dispatchThreads:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(128u,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
                    [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
                    if(cmd.status!=MTLCommandBufferStatusCompleted) fail(cmd.error.localizedDescription.UTF8String ?: "Metal scoring failed");
                }
            } else {
                for(int k=0;k<rows;++k) {
                    int i=firstPass ? k : active[k];
                    CutoffPage &page=pages[i];
                    if(firstPass) { page.node=0; page.slot=-1; answers[i]={0,0}; }
                    page.used=0;
                    int unused=0;
                    if(!g->mode) {
                        answers[i]=traverse_part<true,true>(g->nodes.data(),size,g->points.data(),
                                         g->points[i],r,unused,page,answers[i]);
                    } else {
                        auto accumulate=[&](auto &sum) {
                            answers[i]=traverse_sum<true,true>(g->nodes.data(),size,g->points.data(),
                                         g->points[i],r,unused,page,answers[i],sum);
                            states[i]=sum.state;
                        };
                        SumState state=firstPass ? SumState{} : states[i];
                        if(g->mode==2) { PrecisionSum<true> sum{g->parts.data(),state}; accumulate(sum); }
                        else { PrecisionSum<false> sum{g->parts.data(),state}; accumulate(sum); }
                    }
                }
            }
            auto checkedStart=Clock::now();
            uint64_t pairs=0;
            int pending=0;
            for(int k=0;k<rows;++k) {
                int i=firstPass ? k : active[k];
                const CutoffPage &page=pages[i];
                pairs+=page.used;
                for(int slot=0;slot<page.used;++slot) {
                    int j=page.id[slot];
                    double x=g->xy[2*i]-g->xy[2*j],y=g->xy[2*i+1]-g->xy[2*j+1];
                    bool inside=rr==0 || !std::isfinite(rr) ? std::hypot(x,y)<=radius : x*x+y*y<=rr;
                    if(inside) {
                        ++g->corrections[i].count;
                        if(g->mode==2) g->correction_value[i]+=g->parts[size+j].units;
                        else if(g->mode==1) g->correction_value[i]+=double(g->points[j].v)+g->parts[size+j].low;
                        else g->corrections[i].total+=g->points[j].v;
                    }
                }
                if(page.node>=0) active[pending++]=i;
            }
            if(stats) {
                ++stats->passes; stats->pair_checks+=pairs; stats->resumed_rows+=pending;
                stats->traversal_seconds+=std::chrono::duration<double>(checkedStart-passStart).count();
                stats->correction_seconds+=std::chrono::duration<double>(Clock::now()-checkedStart).count();
            }
            rows=pending; firstPass=0;
        }
        for(int i=0;i<n;++i) {
            int m=answers[i].count+g->corrections[i].count;
            double sum=answers[i].total+g->corrections[i].total;
            if(g->mode==2) sum=double(states[i].units)+g->correction_value[i]-m*g->mean;
            if(g->mode==1) sum=double(states[i].high)+states[i].low+g->correction_value[i];
            counts[g->ids[i]]=m;
            double denom=g->sd*std::sqrt(double(m)*(n-m)/(n-1));
            z[g->ids[i]]=denom>0 ? sum/denom : std::numeric_limits<double>::quiet_NaN();
        }
        return 1;
    } catch(const std::exception &e) { snprintf(last_error,sizeof last_error,"%s",e.what()); return 0; } }
}

extern "C" int gi_score(GiIndex *g,double radius,int *counts,double *z) {
    return gi_score_profile(g,radius,counts,z,nullptr);
}
