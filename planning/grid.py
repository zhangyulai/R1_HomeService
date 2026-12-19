"""Known-map A* with line-of-sight pruning and foot-centre clearance."""

import heapq, math
import numpy as np
from simulation.interior import BOXES


def route(start, end, fridge=False):
    rects = np.array(
        [
            *BOXES,
            (-2.58, 0.15, 0.36, 0.62),
            (2.63, 0.06, 0.35, 0.42) if fridge else (2.66, 0, 0.35, 0.6),
        ]
    )
    cell = 0.04

    def blocked(p):
        return np.any(np.all(abs(np.asarray(p) - rects[:, :2]) < rects[:, 2:] + 0.19, axis=1))

    def clear(a, b):
        pts = np.linspace(a, b, max(2, math.ceil(np.linalg.norm(np.subtract(a, b)) / 0.015) + 1))
        return not np.any(np.all(abs(pts[:, None] - rects[:, :2]) < rects[:, 2:] + 0.19, axis=2))

    src = tuple(np.rint(start[:2] / cell).astype(int))
    dst = tuple(np.rint(end[:2] / cell).astype(int))
    parent = {src: None}
    cost = {src: 0.0}
    queue = [(0, src)]
    while queue:
        _, u = heapq.heappop(queue)
        if u == dst:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            v = (u[0] + dx, u[1] + dy)
            c = cost[u] + math.hypot(dx, dy)
            if c >= cost.get(v, 1e9) or blocked(np.multiply(v, cell)):
                continue
            cost[v] = c
            parent[v] = u
            heapq.heappush(queue, (c + math.dist(v, dst), v))
    if dst not in parent:
        raise ValueError("unreachable dock")
    path = [np.array(end[:2])]
    v = parent[dst]
    while v is not None and v != src:
        path.append(np.multiply(v, cell))
        v = parent[v]
    points = [np.array(start[:2])]
    while path:
        j = next((k for k, p in enumerate(path) if clear(points[-1], p)), None)
        if j is None:
            raise ValueError("no collision-free line segment")
        points.append(path[j])
        path = path[:j]
    return points
