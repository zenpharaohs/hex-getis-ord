// Shared by the Metal kernel and a single-threaded CPU validation driver.
struct PackedSite { int a,b; float dx,dy,v; };
struct Node {
    float xmin,xmax,ymin,ymax,total;
    int after,first,length,count;
};
struct Answer { int count; float total; };

// Eight slots bound the candidate buffer. An overflow resumes at exactly the
// first unprocessed point; definite contributions stay in the saved Answer.
struct CutoffPage { int node,slot,used,id[8]; };

// Extra fields are used only by the precision variants. The ordinary kernel
// retains its existing ABI and performs a single FP32 add per contribution.
struct ValuePart { int units; float low; };
struct SumState { int units; float high, low; };
struct PlainSum {
    inline void add(int, float v, LOCAL Answer &a) { a.total+=v; }
};
template<bool integer>
struct PrecisionSum {
    ADDR const ValuePart *parts;
    SumState state;
    inline void add(int index,float v,LOCAL Answer &) {
        if (integer) {
            state.units+=parts[index].units;
        } else {
            // Neumaier compensation, including the low part lost on export.
            float next=state.high+v;
            float residual=fabs(state.high)>=fabs(v) ? (state.high-next)+v : (v-next)+state.high;
            state.low+=residual+parts[index].low;
            state.high=next;
        }
    }
};

template<bool check, bool paged, typename Sum>
inline Answer traverse_sum(ADDR const Node *nodes, int size, ADDR const PackedSite *points,
                       PackedSite q, float radius, LOCAL int &candidate, LOCAL CutoffPage &page, Answer answer, LOCAL Sum &sum) {
    const float sy = 0.8660254037844386f;
    float x = (q.a - 0.5f*q.b) + q.dx, y = sy*q.b + q.dy;
    float rr = radius*radius;
    int resumeNode = paged ? page.node : 0;
    for (int i=resumeNode; i<size;) {
        Node n = nodes[i];
        // Conservative box tests in local lattice units. The leaf test below
        // subtracts integer cell keys before evaluating the FP32 distance.
        float pad = 32.f*1.1920929e-7f*(1.f+fabs(x)+fabs(y)+fabs(radius)
                    + fabs(n.xmin)+fabs(n.xmax)+fabs(n.ymin)+fabs(n.ymax));
        float dx = fmax(0.f,fmax(n.xmin-x,x-n.xmax)-pad);
        float dy = fmax(0.f,fmax(n.ymin-y,y-n.ymax)-pad);
        if (dx*dx+dy*dy > rr) { i=n.after; continue; }
        dx=fmax(fabs(n.xmin-x),fabs(n.xmax-x))+pad;
        dy=fmax(fabs(n.ymin-y),fabs(n.ymax-y))+pad;
        if (dx*dx+dy*dy <= rr) {
            answer.count+=n.count; sum.add(i,n.total,answer); i=n.after; continue;
        }
        for (int k=(paged && i==resumeNode && page.slot>=0 ? page.slot : n.first); k<n.first+n.length; ++k) {
            PackedSite p=points[k];
            int a=p.a-q.a, b=p.b-q.b;
            dx=(a-0.5f*b)+(p.dx-q.dx); dy=sy*b+(p.dy-q.dy);
            float distance2 = dx*dx+dy*dy;
            // Residuals are bounded by one lattice unit. FP32 evaluation
            // error near r scales with (1+r)^2, including radius conversion.
            if (check && fabs(distance2-rr) <= 32.f*1.1920929e-7f*(1.f+radius)*(1.f+radius)) {
                if (paged) {
                    if (page.used==8) {
                        page.node=i; page.slot=k;
                        return answer;
                    }
                    page.id[page.used++]=k;
                } else {
                    candidate = candidate==0 ? k+1 : -1;
                }
                continue;
            }
            if (distance2<=rr) { ++answer.count; sum.add(size+k,p.v,answer); }
        }
        ++i;
    }
    if (paged) page.node=-1;
    return answer;
}

template<bool check, bool paged>
inline Answer traverse_part(ADDR const Node *nodes,int size,ADDR const PackedSite *points,
                       PackedSite q,float radius,LOCAL int &candidate,LOCAL CutoffPage &page,Answer answer) {
    PlainSum sum;
    return traverse_sum<check,paged>(nodes,size,points,q,radius,candidate,page,answer,sum);
}

template<bool check>
inline Answer traverse(ADDR const Node *nodes, int size, ADDR const PackedSite *points,
                       PackedSite q, float radius, LOCAL int &candidate) {
    CutoffPage unused={};
    return traverse_part<check,false>(nodes,size,points,q,radius,candidate,unused,Answer{0,0});
}
