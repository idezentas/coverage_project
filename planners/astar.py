"""A* (Manhattan sezgiseli), 4 yönlü grid."""
from __future__ import annotations

import heapq


def astar(gm, start: tuple, goal: tuple):
    """start'tan goal'a en kısa yol (başlangıç dahil hücre listesi) ya da None."""
    n, adj = gm.n, gm.adj
    s, g = start[0] * n + start[1], goal[0] * n + goal[1]
    if s == g:
        return [start]
    gr, gc = goal

    def h(i):
        r, c = divmod(i, n)
        return abs(r - gr) + abs(c - gc)

    h0 = h(s)
    heap = [(h0, h0, 0, s)]            # (f, h, g, düğüm); eşitlikte hedefe yakın olan önce
    best = {s: 0}
    parent = {}
    while heap:
        _, _, gcost, u = heapq.heappop(heap)
        if u == g:
            path = [u]
            while u in parent:
                u = parent[u]
                path.append(u)
            return [divmod(i, n) for i in reversed(path)]
        if gcost > best[u]:
            continue
        for v in adj[u]:
            ng = gcost + 1
            if ng < best.get(v, 1 << 30):
                best[v] = ng
                parent[v] = u
                hv = h(v)
                heapq.heappush(heap, (ng + hv, hv, ng, v))
    return None
