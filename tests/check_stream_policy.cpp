#include "stream_policy.hpp"
#include <cassert>
#include <cmath>
using hex_getis_ord::StreamPolicy;
int main() {
    StreamPolicy small; small.enabled=true; small.set_remaining(64);
    small.observe(2000,64,1,.001,false); small.observe(2000,64,1,.001,false);
    small.build(2000).cpu.add(.001);
    assert(!small.explore(2000,64,false,true,false));

    StreamPolicy p; p.enabled=true; p.set_remaining(128);
    p.observe(20000,64,1,.02,false); p.observe(20000,64,1,.02,false);
    p.build(20000).cpu.add(.002);
    assert(p.remaining==126 && p.explore(20000,64,false,true,false));
    p.build(20000).gpu.add(.03);
    p.observe(20000,64,2,.001,true);
    p.exploration_spent=100; // underestimated first startup cannot strand the fast resident device
    assert(p.explore(20000,64,true,true,true));
    p.exploration_spent=0;
    p.observe(20000,64,2,.001,true);
    assert(p.prefer_gpu(20000,64,1,true,true)); // resident setup already paid
    assert(!p.prefer_gpu(20000,64,1,false,false)); // new geometry: charge its build
    assert(p.prefer_gpu(20000,64,100,false,false));
    assert(p.exploration_queries==2 && p.gpu_queries==2 && p.parallel_queries==2);
    // A slower GPU never becomes a good normal choice just by extending lifetime.
    p.cell(20000,64).gpu.mean=.03;
    assert(!p.prefer_gpu(20000,64,1000000,true,true));
    assert(!p.explore(20000,64,true,true,true));
    for(int i=0;i<32;++i) p.observe(20000,64,1,.02,false);
    assert(p.explore(20000,64,true,true,true));
    p.set_remaining(1);
    assert(!p.explore(20000,64,true,true,true)); // no late exploration

    StreamPolicy unknown; unknown.enabled=true; unknown.set_remaining(0);
    // Arbitrarily costly past work must not start a cold GPU in a short stream.
    for(int i=0;i<128;++i) {
        assert(!unknown.explore(20000,64,false,true,false));
        unknown.observe(20000,64,1,.1,false);
    }
    assert(!unknown.known && unknown.continuation_checkpoint());
    assert(unknown.explore(20000,64,false,true,false));
    unknown.exploration_spent=10;
    assert(!unknown.explore(20000,64,false,true,false));
    unknown.reset_allocation();
    assert(unknown.cells.empty() && unknown.builds.empty() && unknown.baseline_work==0 && unknown.persistence_queries==0);
    assert(unknown.allocation_resets==1 && !unknown.explore(20000,64,true,true,false));
    for(int i=0;i<200;++i) unknown.cell(std::ldexp(1.,i/32),std::ldexp(1.,i%32));
    assert(unknown.cells.size()<=64);
    // An actual index-lifetime declaration permits an early, repayable trial.
    StreamPolicy hinted; hinted.set_remaining(0);
    hinted.observe(20000,64,1,.02,false); hinted.observe(20000,64,1,.02,false);
    assert(!hinted.explore(20000,64,false,true,false,1));
    assert(hinted.explore(20000,64,false,true,false,128));
    assert(!hinted.explore(20000,64,false,true,false,2));

    // A skipped checkpoint cannot slide later as CPU time accumulates.
    StreamPolicy window;
    for(int i=0;i<128;++i) window.observe(20000,64,1,.001,false);
    assert(window.continuation_checkpoint() && !window.explore(20000,64,false,true,false));
    for(int i=128;i<256;++i) {
        window.observe(20000,64,1,.02,false);
        if(i<255) assert(!window.explore(20000,64,false,true,false));
    }
    assert(window.continuation_checkpoint() && window.explore(20000,64,false,true,false));
    window.set_remaining(50); window.set_remaining(0);
    assert(window.persistence_queries==0 && !window.continuation_checkpoint());

}
