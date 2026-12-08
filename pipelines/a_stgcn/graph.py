"""Pipeline A: skeleton graphs for the tsl.keypoints joint sets.

Edges are written in 553-point cache indices (tsl.mediapipe_holistic layout) and mapped
to the columns of a joint set; edges with an endpoint outside the set are dropped.
MediaPipe's "left" hand/arm is the signer's left: pose wrist 15 joins LEFT_HAND's wrist.

Graph.parents is a BFS spanning tree from a midline root (nose), used for the bone
streams; it is mirror-symmetric, so a hflip()-ed clip has mirrored bones.
Graph.A is the ST-GCN spatial partition (self / inward / outward), shape (3, J, J).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cache

import numpy as np

from tsl import keypoints as kp
from tsl import mediapipe_holistic as mph

_HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]

# MediaPipe pose connections, plus nose-mouth and nose-shoulder links so the face
# points attach to the body (a virtual neck).
_POSE = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
         (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14),
         (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24),
         (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32),
         (27, 31), (28, 32), (0, 9), (0, 10), (0, 11), (0, 12)]

# Face mesh points used by upper68 (see tsl.keypoints): nose tip 1 is the hub.
_FACE = [(1, 133), (133, 33), (1, 362), (362, 263),            # eyes
         (1, 107), (107, 105), (105, 70),                      # left-image eyebrow
         (1, 336), (336, 334), (334, 300),                     # other eyebrow
         (1, 0), (0, 13), (13, 14), (14, 17), (17, 152),       # lips centre line, chin
         (0, 37), (37, 61), (0, 267), (267, 291)]              # upper lip, corners

_LINKS = [(15, mph.LEFT_HAND.start), (16, mph.RIGHT_HAND.start),   # wrists
          (11, mph.FACE.start + 1), (12, mph.FACE.start + 1)]      # shoulders - nose tip


def _cache_edges() -> list[tuple[int, int]]:
    edges = list(_POSE)
    for hand in (mph.LEFT_HAND, mph.RIGHT_HAND):
        edges += [(hand.start + a, hand.start + b) for a, b in _HAND]
    edges += [(mph.FACE.start + a, mph.FACE.start + b) for a, b in _FACE]
    return edges + _LINKS


@dataclass(frozen=True)
class Graph:
    joints: str
    num_nodes: int
    edges: tuple[tuple[int, int], ...]  # column indices, undirected
    root: int
    parents: np.ndarray  # (J,), parents[root] == root
    hops: np.ndarray  # (J,) BFS distance to root
    A: np.ndarray  # (3, J, J) float32


@cache
def build(joints: str) -> Graph:
    idx = kp.JOINT_SETS[joints]
    col = {int(c): j for j, c in enumerate(idx)}
    edges = sorted({tuple(sorted((col[a], col[b])))
                    for a, b in _cache_edges() if a in col and b in col})
    n = idx.size
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)

    root_cache = mph.FACE.start + 1 if mph.FACE.start + 1 in col else 0  # nose tip / pose nose
    root = col[root_cache]
    parents = np.full(n, -1)
    hops = np.full(n, -1)
    parents[root], hops[root] = root, 0
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in sorted(nbrs[u]):
            if hops[v] < 0:
                parents[v], hops[v] = u, hops[u] + 1
                queue.append(v)
    if (hops < 0).any():
        raise ValueError(f"{joints}: joints {np.flatnonzero(hops < 0)} are not connected")

    A = np.zeros((3, n, n), np.float32)
    A[0] = np.eye(n)
    for a, b in edges:
        for i, j in ((a, b), (b, a)):  # message from j to i
            if hops[j] < hops[i]:
                A[1, i, j] = 1  # inward (towards root)
            elif hops[j] > hops[i]:
                A[2, i, j] = 1  # outward
            else:
                A[0, i, j] = 1
    deg = A.sum(axis=(0, 2))
    A = A / deg[None, :, None]  # each node averages over its whole neighbourhood
    return Graph(joints, n, tuple(edges), root, parents, hops, A.astype(np.float32))
