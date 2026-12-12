#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>

namespace hex_getis_ord {
struct StreamTime {
    double mean=0;
    uint64_t count=0;
    void add(double t) { mean=count ? .75*mean+.25*t : t; ++count; }
};
struct StreamCell {
    StreamTime cpu,gpu;
    uint64_t cpu_at_gpu=0;
    double baseline_at_gpu=0;
};
struct StreamBuild { StreamTime cpu,gpu; };

// Pure planning state; no RNG, device calls or mathematical score changes.
// Timing learning is intentionally context-local and reset on CPU allocation changes.
struct StreamPolicy {
    bool enabled=false,known=false;
    int64_t remaining=0;
    double startup_estimate=.25,baseline_work=0,exploration_spent=0;
    double initialization_seconds=0;
    StreamTime cpu_average;
    uint64_t queries=0,serial_queries=0,parallel_queries=0,gpu_queries=0;
    uint64_t exploration_queries=0,indexes=0,initializations=0,allocation_resets=0;
    uint64_t persistence_queries=0;
    std::map<std::pair<int,int>,StreamCell> cells;
    std::map<int,StreamBuild> builds;

    static int bin(double x) { return int(std::floor(std::log2(std::max(1.,x)))); }
    StreamCell& cell(double n,double k) {
        auto key=std::make_pair(bin(n),bin(k));
        if(cells.size()>=64 && !cells.count(key)) cells.erase(cells.begin());
        return cells[key];
    }
    StreamBuild& build(double n) {
        int key=bin(n);
        if(builds.size()>=32 && !builds.count(key)) builds.erase(builds.begin());
        return builds[key];
    }
    void set_remaining(int64_t n) {
        bool next_known=n>0;
        if(next_known!=known) persistence_queries=0;
        known=next_known; remaining=n;
    }
    bool continuation_checkpoint() const {
        // Evaluate inferred continuation only at doubling milestones. Past CPU
        // expenditure crossing a threshold between milestones is not evidence
        // that another costly device startup can repay itself.
        return persistence_queries>=128 &&
               (persistence_queries & (persistence_queries-1))==0;
    }
    void reset_allocation() {
        cells.clear(); builds.clear(); cpu_average={}; baseline_work=0; persistence_queries=0;
        ++allocation_resets;
        // Initialization was paid on the retained device. Keep diagnostics,
        // but start a fresh exploration credit account for the new allocation.
        exploration_spent=0;
    }
    double setup(double n,bool gpu,bool resident) {
        if(resident) return 0;
        auto& b=build(n);
        if(!gpu) return b.cpu.mean;
        return b.gpu.count ? b.gpu.mean : 1.5*b.cpu.mean;
    }
    bool explore(double n,double k,bool gpu_ready,bool host_resident,bool gpu_resident,int64_t index_remaining=1) {
        auto& c=cell(n,k);
        if(c.cpu.count<2) return false;
        double extra=std::max(0.,setup(n,true,gpu_resident)-setup(n,false,host_resident));
        // Finish a clearly promising pair using incremental costs. An expensive
        // first device startup is paid, not a reason to strand a useful GPU.
        if(gpu_ready && c.gpu.count==1 && c.cpu.mean-1.1*c.gpu.mean>3*extra) return true;
        if(known && remaining<3) return false;
        // Reconsider a losing GPU only after substantial new CPU evidence or drift.
        if(c.gpu.count>=2 && c.cpu.count-c.cpu_at_gpu<32 &&
           c.cpu.mean<1.5*c.baseline_at_gpu) return false;
        double estimate=(gpu_ready ? 0 : startup_estimate)+2*(extra+c.cpu.mean);
        // An explicit current-index horizon is a real lower bound on context
        // continuation, even when the overall stream lifetime is unknown.
        double future=known ? remaining*cpu_average.mean :
                      (index_remaining>1 ? index_remaining*cpu_average.mean : 0);
        if(!known && !gpu_ready && future<3*estimate) {
            if(!continuation_checkpoint()) return false;
            // Persistence is a heuristic forecast, not a known future horizon.
            future=std::max(future,double(persistence_queries)*cpu_average.mean);
        }
        if((known || !gpu_ready) && future<3*estimate) return false;
        return baseline_work+future>=3*(exploration_spent+estimate);
    }
    bool prefer_gpu(double n,double k,int64_t index_remaining,bool host_resident,bool gpu_resident) {
        auto& c=cell(n,k);
        if(c.cpu.count<2 || c.gpu.count<2) return false;
        // Ten percent timing headroom avoids chasing nearly equal estimates.
        double saving=c.cpu.mean-1.1*c.gpu.mean;
        double extra=std::max(0.,setup(n,true,gpu_resident)-setup(n,false,host_resident));
        return saving>0 && std::max<int64_t>(1,index_remaining)*saving>=3*extra;
    }
    void observe(double n,double k,int backend,double seconds,bool exploring) {
        auto& c=cell(n,k);
        if(backend==2) {
            baseline_work+=c.cpu.mean;
            c.gpu.add(seconds); c.cpu_at_gpu=c.cpu.count; c.baseline_at_gpu=c.cpu.mean;
            ++gpu_queries;
            if(exploring) { ++exploration_queries; exploration_spent+=std::max(0.,seconds-c.cpu.mean); }
        } else {
            c.cpu.add(seconds); cpu_average.add(seconds); baseline_work+=seconds;
            if(backend==0) ++serial_queries; else ++parallel_queries;
        }
        ++queries;
        if(!known) ++persistence_queries;
        if(known && remaining>0) --remaining;
    }
};
}
