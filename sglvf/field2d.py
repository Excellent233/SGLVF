"""Skeleton-aware 2D local field (Sec. 3.3 of the paper)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .skeleton import build_adjacency


class SkeletonAware2DLocalField(nn.Module):
    r"""Joint-level Gaussian field built from the bones of a 2D skeleton.

    For every joint :math:`j` and every adjacent joint :math:`k`, a five-point
    stencil is placed on the bone :math:`p_j \rightarrow p_k`:

    * the joint centre,
    * a sample along the bone towards the neighbour,
    * a reversed sample away from the neighbour,
    * two lateral samples perpendicular to the bone.

    The sampling radius is proportional to the length of the bone relative to
    the mean bone length of the same joint, so that the stencil follows the
    orientation and the scale of the local skeleton.  Every sample is encoded
    together with its offset, its direction back to the joint and its Gaussian
    weight; the encoded samples are averaged with the Gaussian weights, which
    yields one feature per joint.  The field is the only input of the field
    branch.

    Args:
        embed_dim: feature width ``C``.
        num_joints: number of joints ``J`` (17 for Human3.6M / MPI-INF-3DHP).
        sigma: base radius ``eta`` of the stencil (0.08 in the paper).
        edges: optional list of undirected ``(i, j)`` bone pairs; defaults to
            the Human3.6M 17-joint skeleton.
    """

    def __init__(self, embed_dim, num_joints=17, sigma=0.08, edges=None):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_joints = int(num_joints)
        self.sigma = float(sigma)

        neighbor_index, neighbor_mask = build_adjacency(self.num_joints, edges)
        self.register_buffer("neighbor_index", neighbor_index, persistent=False)
        self.register_buffer("neighbor_mask", neighbor_mask, persistent=False)

        self.field_mlp = nn.Sequential(
            nn.Linear(5, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        # Zero initialization: the field starts from zero and does not disturb
        # a pretrained denoiser.
        nn.init.zeros_(self.field_mlp[-1].weight)
        nn.init.zeros_(self.field_mlp[-1].bias)

    def forward(self, pose_2d):
        """Encode a 2D pose sequence as a joint-level local field.

        Args:
            pose_2d: 2D coordinates of shape ``[..., J, 2]``.

        Returns:
            Field features of shape ``[..., J, C]``.
        """
        lead = pose_2d.shape[:-2]
        x = pose_2d.reshape(-1, self.num_joints, 2)
        b, n, _ = x.shape
        neighbor_index = self.neighbor_index.to(device=x.device)
        neighbor_mask = self.neighbor_mask.to(device=x.device)

        # Bones of every joint: p_k - p_j, their lengths and unit directions.
        neighbor_pose = x[:, neighbor_index.clamp(min=0)]
        bone_delta = neighbor_pose - x[:, :, None, :]
        bone_length = bone_delta.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        bone_direction = bone_delta / bone_length
        bone_perpendicular = torch.stack(
            (-bone_direction[..., 1], bone_direction[..., 0]), dim=-1
        )

        # Sampling radius proportional to the relative bone length.
        valid = neighbor_mask.view(1, n, -1, 1).to(dtype=x.dtype).expand(b, -1, -1, -1)
        mean_length = (bone_length * valid).sum(dim=2, keepdim=True) / valid.sum(
            dim=2, keepdim=True
        ).clamp(min=1.0)
        relative_length = (bone_length / mean_length.clamp(min=1e-4)).clamp(0.5, 2.0)
        radius = self.sigma * relative_length

        # Five samples per bone: centre, towards, reversed and two lateral.
        center = torch.zeros(b, n, 1, 2, device=x.device, dtype=x.dtype)
        toward = radius * bone_direction
        outward = -0.75 * radius * bone_direction
        lateral = 0.75 * radius * bone_perpendicular
        sample_offsets = torch.cat(
            [center, toward, outward, lateral, -lateral], dim=2
        )

        # Padded neighbours are masked out of the weights.
        center_valid = torch.ones(b, n, 1, 1, device=x.device, dtype=x.dtype)
        sample_valid = torch.cat(
            [center_valid, valid, valid, valid, valid], dim=2
        )
        to_center = -sample_offsets
        dist2 = to_center.pow(2).sum(dim=-1, keepdim=True)

        # Gaussian widths: eta for the centre sample and the local radius for
        # the four auxiliary samples.
        center_sigma = torch.full(
            (b, n, 1, 1), self.sigma, device=x.device, dtype=x.dtype
        )
        sigma_local = torch.cat(
            [center_sigma, radius, radius, radius, radius], dim=2
        ).clamp(min=1e-4)
        gaussian = torch.exp(-dist2 / (2.0 * sigma_local.pow(2))) * sample_valid

        direction = torch.nn.functional.normalize(to_center, dim=-1, eps=1e-6)
        feat = torch.cat([sample_offsets, direction, gaussian], dim=-1)

        sample_count = sample_offsets.shape[2]
        messages = self.field_mlp(feat.view(b * n * sample_count, -1))
        messages = messages.view(b, n, sample_count, -1)
        weights = gaussian / gaussian.sum(dim=2, keepdim=True).clamp(min=1e-6)
        field = (messages * weights).sum(dim=2)
        return field.reshape(*lead, self.num_joints, self.embed_dim)
