import numpy as np
from collections import defaultdict


def read(filename):
    with open(filename, "r") as f:
        line = f.readline()
        if line.strip() != "OFF":
            raise ValueError("Not an OFF file")
        line = f.readline().strip()
        while not line or line.startswith("#"):
            line = f.readline().strip()
        parts = line.split()
        n_verts = int(parts[0])
        n_faces = int(parts[1])
        verts = []
        for _ in range(n_verts):
            line = f.readline().strip()
            while not line or line.startswith("#"):
                line = f.readline().strip()
            x, y, z = map(float, line.split()[:3])
            verts.append([x, y, z])
        faces = []
        for _ in range(n_faces):
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if int(parts[0]) != 3:
                continue
            i, j, k = map(int, parts[1:4])
            faces.append([i, j, k])
    return np.array(verts, dtype=float), np.array(faces, dtype=int)


def write(filename, verts, faces):
    with open(filename, "w") as f:
        f.write("OFF\n")
        f.write(f"{len(verts)} {len(faces)} 0\n")
        for v in verts:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def find_neighbour(faces):
    edge2faces = defaultdict(list)
    for fi, (i, j, k) in enumerate(faces):
        edges = [(i, j), (j, k), (k, i)]
        for a, b in edges:
            key = (min(a, b), max(a, b))
            edge2faces[key].append(fi)
    neighbors = [[] for _ in range(len(faces))]
    for edge, flist in edge2faces.items():
        if len(flist) < 2:
            continue
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                f0 = flist[i]
                f1 = flist[j]
                neighbors[f0].append((f1, edge))
                neighbors[f1].append((f0, edge))
    return neighbors


def if_correct_normal(face, a, b):
    for k in range(3):
        u = face[k]
        v = face[(k + 1) % 3]
        if u == a and v == b:
            return 1
        if u == b and v == a:
            return -1
    return 0


def fix(faces):
    neighbors = find_neighbour(faces)
    n_faces = len(faces)
    visited = [False] * n_faces
    for start in range(n_faces):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        while stack:
            f_idx = stack.pop()
            f = faces[f_idx]
            for g_idx, edge in neighbors[f_idx]:
                if visited[g_idx]:
                    continue
                a, b = edge
                dir_f = if_correct_normal(f, a, b)
                dir_g = if_correct_normal(faces[g_idx], a, b)
                if dir_f != 0 and dir_g != 0 and dir_f == dir_g:
                    faces[g_idx][1], faces[g_idx][2] = faces[g_idx][2], faces[g_idx][1]
                visited[g_idx] = True
                stack.append(g_idx)


def outward(verts, faces):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    volume6 = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))
    if volume6 < 0:
        faces[:, [1, 2]] = faces[:, [2, 1]]


input_file = "test.off"
output_file = "test_fixed.off"

verts, faces = read(input_file)
fix(faces)
outward(verts, faces)
write(output_file, verts, faces)