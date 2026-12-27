"""Skeleton topology used by the SGLVF module."""

from __future__ import annotations

import torch

# 17-joint Human3.6M skeleton (also used for MPI-INF-3DHP).
# Joint order: 0 pelvis, 1 right hip, 2 right knee, 3 right ankle,
# 4 left hip, 5 left knee, 6 left ankle, 7 spine, 8 thorax, 9 neck,
# 10 head, 11 left shoulder, 12 left elbow, 13 left wrist,
# 14 right shoulder, 15 right elbow, 16 right wrist.
H36M_EDGES = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]


def build_adjacency(num_joints: int = 17, edges=None):
    """Build the padded neighbour table of a skeleton graph.

    Args:
        num_joints: number of joints ``J``.
        edges: list of undirected bone ``(i, j)`` pairs. Defaults to the
            Human3.6M 17-joint skeleton.

    Returns:
        ``neighbor_index`` ``[J, K]`` and ``neighbor_mask`` ``[J, K]``, where
        ``K`` is the maximum degree of the graph; padded entries are masked out.
    """
    edges = H36M_EDGES if edges is None else edges
    neighbors = [[] for _ in range(num_joints)]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    max_degree = max(len(item) for item in neighbors)
    neighbor_index = torch.zeros(num_joints, max_degree, dtype=torch.long)
    neighbor_mask = torch.zeros(num_joints, max_degree, dtype=torch.bool)
    for joint, joint_neighbors in enumerate(neighbors):
        neighbor_index[joint, :len(joint_neighbors)] = torch.tensor(
            joint_neighbors, dtype=torch.long
        )
        neighbor_mask[joint, :len(joint_neighbors)] = True
    return neighbor_index, neighbor_mask
