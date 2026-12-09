#include <metal_stdlib>
using namespace metal;
#define ADDR device
#define LOCAL thread
#include "traverse.h"
kernel void score(device const Node *nodes [[buffer(0)]],
                  device const PackedSite *points [[buffer(1)]],
                  device Answer *output [[buffer(2)]],
                  constant int &size [[buffer(3)]],
                  constant float &radius [[buffer(4)]],
                  uint site [[thread_position_in_grid]]) {
    int unused=0;
    output[site]=traverse<false>(nodes,size,points,points[site],radius,unused);
}
kernel void score_checked(device const Node *nodes [[buffer(0)]],
                  device const PackedSite *points [[buffer(1)]],
                  device Answer *output [[buffer(2)]],
                  constant int &size [[buffer(3)]],
                  constant float &radius [[buffer(4)]],
                  device int *candidates [[buffer(5)]],
                  uint site [[thread_position_in_grid]]) {
    int candidate=0;
    output[site]=traverse<true>(nodes,size,points,points[site],radius,candidate);
    candidates[site]=candidate;
}

kernel void score_pages(device const Node *nodes [[buffer(0)]],
                        device const PackedSite *points [[buffer(1)]],
                        device Answer *answers [[buffer(2)]],
                        constant int &size [[buffer(3)]],
                        constant float &radius [[buffer(4)]],
                        device CutoffPage *pages [[buffer(5)]],
                        device const int *active [[buffer(6)]],
                        constant int &firstPass [[buffer(7)]],
                        uint lane [[thread_position_in_grid]]) {
    int i=firstPass ? int(lane) : active[lane];
    CutoffPage page={};
    page.node=firstPass ? 0 : pages[i].node;
    page.slot=firstPass ? -1 : pages[i].slot;
    Answer answer=firstPass ? Answer{0,0} : answers[i];
    int unused=0;
    answers[i]=traverse_part<true,true>(nodes,size,points,points[i],radius,unused,page,answer);
    pages[i]=page;
}

kernel void score_precision(device const Node *nodes [[buffer(0)]],
                        device const PackedSite *points [[buffer(1)]],
                        device Answer *answers [[buffer(2)]],
                        constant int &size [[buffer(3)]],
                        constant float &radius [[buffer(4)]],
                        device CutoffPage *pages [[buffer(5)]],
                        device const int *active [[buffer(6)]],
                        constant int &firstPass [[buffer(7)]],
                        device const ValuePart *parts [[buffer(8)]],
                        device SumState *states [[buffer(9)]],
                        constant int &mode [[buffer(10)]],
                        uint lane [[thread_position_in_grid]]) {
    int i=firstPass ? int(lane) : active[lane];
    CutoffPage page={};
    page.node=firstPass ? 0 : pages[i].node;
    page.slot=firstPass ? -1 : pages[i].slot;
    Answer answer=firstPass ? Answer{0,0} : answers[i];
    int unused=0;
    SumState state=firstPass ? SumState{0,0,0} : states[i];
    if(mode==2) {
        PrecisionSum<true> sum={parts,state};
        answers[i]=traverse_sum<true,true>(nodes,size,points,points[i],radius,unused,page,answer,sum);
        states[i]=sum.state;
    } else {
        PrecisionSum<false> sum={parts,state};
        answers[i]=traverse_sum<true,true>(nodes,size,points,points[i],radius,unused,page,answer,sum);
        states[i]=sum.state;
    }
    pages[i]=page;
}
