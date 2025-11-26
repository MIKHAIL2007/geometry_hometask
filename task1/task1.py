import numpy as np
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt


def delaunay(points: np.ndarray) -> np.ndarray:
    pts2d = np.asarray(points, dtype=float)
    lift = np.column_stack([pts2d, np.sum(pts2d**2, axis=1)])
    hull = ConvexHull(lift)
    simplices = []
    for simplex, eq in zip(hull.simplices, hull.equations):
        if eq[2] < 0:
            simplices.append(simplex)
    return np.array(simplices, dtype=int)


def circlecenter(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return np.array([np.nan, np.nan])
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return np.array([ux, uy])


def crust(points: np.ndarray):
    n = len(points)
    tris_P = delaunay(points)
    centers = []
    for i, j, k in tris_P:
        cc = circlecenter(points[i], points[j], points[k])
        if not np.any(np.isnan(cc)):
            centers.append(cc)
    centers = np.array(centers, dtype=float)
    all_points = np.vstack([points, centers])
    tris_all = delaunay(all_points)
    edges = set()
    for t in tris_all:
        for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if n > u != v < n:
                if u > v:
                    u, v = v, u
                edges.add((u, v))
    return sorted(edges)


points = np.loadtxt("points.txt", dtype=float)
edges = crust(points)

for i, j in edges:
    print(i, j)

#visualisation
x = points[:, 0]
y = points[:, 1]

plt.figure()
plt.scatter(x, y, s=5)

for i, j in edges:
    xi, yi = points[i]
    xj, yj = points[j]
    plt.plot([xi, xj], [yi, yj])

plt.gca().set_aspect("equal", adjustable="box")
plt.show()