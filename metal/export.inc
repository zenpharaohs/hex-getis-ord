// Emit nodes in traversal order. Carry bounds and totals in double until
// each node's Metal payload is written, including for internal nodes.
struct ExportAggregate {
    double xmin=INFINITY, xmax=-INFINITY, ymin=INFINITY, ymax=-INFINITY, total=0;
    int count=0;

    void include(double xlo,double xhi,double ylo,double yhi,double sum,int n) {
        xmin=fmin(xmin,xlo); xmax=fmax(xmax,xhi);
        ymin=fmin(ymin,ylo); ymax=fmax(ymax,yhi);
        total+=sum; count+=n;
    }
};

struct Exporter {
    const uint32_t *first,*length,*children;
    const int64_t *a,*b;
    PackedSite *points;
    Node *nodes;
    int leaves, cursor=0;

    ExportAggregate visit(int index) {
        Node &node=nodes[cursor++];
        ExportAggregate aggregate;
        uint32_t start=first[index], stop=start+length[index];
        if (index<leaves) {
            double cx=a[index]-.5*b[index], cy=(std::sqrt(3.)/2.)*b[index];
            node.first=start; node.length=length[index];
            for (uint32_t k=start;k<stop;++k) {
                PackedSite &p=points[k];
                p.a=a[index]; p.b=b[index];
                double x=cx+p.dx,y=cy+p.dy;
                aggregate.include(x,x,y,y,p.v,1);
            }
        } else {
            node.first=0; node.length=0;
            for (uint32_t k=start;k<stop;++k) {
                auto child=visit(children[k]);
                aggregate.include(child.xmin,child.xmax,child.ymin,child.ymax,child.total,child.count);
            }
        }
        node.xmin=aggregate.xmin; node.xmax=aggregate.xmax;
        node.ymin=aggregate.ymin; node.ymax=aggregate.ymax;
        node.total=aggregate.total; node.count=aggregate.count; node.after=cursor;
        return aggregate;
    }
};

extern "C" int export_nodes(const uint32_t *first,const uint32_t *length,
                            const uint32_t *children,const int64_t *a,const int64_t *b,
                            PackedSite *points,Node *nodes,int leaves,int root,int size) {
    Exporter exporter{first,length,children,a,b,points,nodes,leaves};
    for (int i=root;i<size;++i) exporter.visit(i);
    return exporter.cursor;
}
