// CL2027. Offline finite optimization of separated periodic integer rates.
// q is a *rate* in counts. Preserve the incoming rate and sum for each prefix.
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

namespace {
struct Node {
    int first, last, total, depth;
    std::array<int,9> previous{};
    int edges = 0;
};
struct Graph {
    std::vector<Node> nodes;
    std::vector<int> ends;
    explicit Graph(int n) {
        for (int u=-8; u<=8; ++u) nodes.push_back({u,u,u,0});
        int begin=0;
        for (int k=1; k<n; ++k) {
            std::map<std::tuple<int,int,int>,int> seen;
            int end=nodes.size();
            for (int i=begin; i<end; ++i) {
                const Node a=nodes[i];
                for (int u=std::max(-8,a.last-4); u<=std::min(8,a.last+4); ++u) {
                    const int remaining=n-1-k, total=a.total+u;
                    if (std::abs(a.first-u)>4*(remaining+1)) continue;
                    // Necessary bounds on each remaining rate, from both ends.
                    int low=total, high=total;
                    for (int r=1; r<=remaining; ++r) {
                        int back=remaining+1-r;
                        low+=std::max({-8,u-4*r,a.first-4*back});
                        high+=std::min({8,u+4*r,a.first+4*back});
                    }
                    if (low>0 || high<0) continue;
                    auto match=seen.emplace(std::make_tuple(a.first,u,total),nodes.size());
                    if (match.second) nodes.push_back({a.first,u,total,k});
                    auto& b=nodes[match.first->second];
                    b.previous[b.edges++]=i;
                }
            }
            begin=end;
        }
        for (int i=begin; i<int(nodes.size()); ++i) ends.push_back(i);
    }
};
}
extern "C" int maximize(int n,int count,const double* costs,double* maxima,int* rates) {
    if (n<2 || n>12 || count<1) return -1;
    const Graph graph(n);
    std::vector<double> values(graph.nodes.size());
    std::vector<int> path(graph.nodes.size());
    for (int b=0; b<count; ++b) {
        const double* table=costs+b*n*17;
        int i=0;
        for (const auto& a:graph.nodes) {
            int best=-1;
            if (a.edges) {
                best=a.previous[0];
                for (int s=1; s<a.edges; ++s) {
                    int j=a.previous[s];
                    if (values[j]>values[best]) best=j;
                }
            }
            path[i]=best;
            values[i++]=(best<0 ? 0. : values[best])+table[17*a.depth+a.last+8];
        }
        int best=graph.ends.front();
        for (int j:graph.ends) if (values[j]>values[best]) best=j;
        maxima[b]=values[best];
        for (int j=best; j>=0; j=path[j]) {
            const auto& a=graph.nodes[j];
            rates[b*n+a.depth]=a.last;
        }
    }
    return graph.nodes.size();
}
