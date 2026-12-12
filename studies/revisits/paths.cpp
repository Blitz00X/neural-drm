// Four-neighbor shortest paths on the synthetic 64x64 board.
// This small CPU kernel keeps the full paired experiment inexpensive.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
using Cell = std::uint8_t;
constexpr int L = 64;
constexpr int N = L * L;
struct Board {
    int adj[N][4]{};
    int degree[N]{};
    Board() {
        for (int v=0; v<N; ++v) {
            if (v>=L) adj[v][degree[v]++]=v-L;
            if (v%L>0) adj[v][degree[v]++]=v-1;
            if (v%L<L-1) adj[v][degree[v]++]=v+1;
            if (v<N-L) adj[v][degree[v]++]=v+L;
        }
    }
};
static const Board board;
struct Search {
    int queue[N], prev[N], path[N];
    // The stored path runs backwards, ending one move from the start.
    int find(const Cell* open, int start, int goal) {
        if (!open[start] || !open[goal]) return -1;
        std::fill_n(prev,N,-1);
        queue[0]=start;
        prev[start]=start;
        int end=1;
        for (int head=0; head<end; ++head) {
            int u=queue[head];
            if (u==goal) {
                int n=0;
                for (int p=u; p!=start; p=prev[p]) path[n++]=p;
                return n;
            }
            for (int j=0; j<board.degree[u]; ++j) {
                int v=board.adj[u][j];
                if (open[v] && prev[v]<0) {
                    prev[v]=u;
                    queue[end++]=v;
                }
            }
        }
        return -1;
    }
};
extern "C" void route_features(const Cell* clean,int start,int goal,int* result) {
    Search s,other;
    Cell test[N];
    std::copy_n(clean,N,test);
    int length=s.find(test,start,goal);
    assert(length>0);
    int mandatory=0;
    for (int k=1; k<length; ++k) {
        int vertex=s.path[k];
        test[vertex]=0;
        if (other.find(test,start,goal)<0) ++mandatory;
        test[vertex]=1;
    }
    result[0]=length;
    result[1]=mandatory;
}
extern "C" void play(const Cell* clean,const Cell* display,int start,int goal,int* result) {
    Search s;
    Cell view[N],common[N];
    for (int i=0; i<N; ++i) {
        view[i]=display[i];
        common[i]=view[i] && clean[i];
    }
    int oracle=s.find(common,start,goal);
    int current=start, collisions=0, traveled=0;
    int first=s.find(view,start,goal), dist=first;
    while (dist>=0 && current!=goal) {
        for (int k=dist-1; k>=0; --k) {
            int v=s.path[k];
            if (!clean[v]) {
                view[v]=0;
                ++collisions;
                break;
            }
            current=v;
            ++traveled;
        }
        if (current!=goal) dist=s.find(view,current,goal);
        assert(collisions<=N);
    }
    assert((current==goal)==(oracle>=0));
    assert(oracle<0 || traveled>=oracle);
    result[0]=first;
    result[1]=oracle;
    result[2]=collisions;
    result[3]=traveled;
}
