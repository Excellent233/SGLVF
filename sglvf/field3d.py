"""Local 3D vector field (Sec. 3.4 of the paper)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .skeleton import build_adjacency


class Local3DVectorField(nn.Module):
    r"""Local 3D vector field anchored at the noisy joint.

    Each joint owns an independent :math:`L \times L \times L` lattice of
    anchors (``grid_size`` = 5 gives :math:`M = 125` anchors per joint).  The
    lattice is centred at the noisy joint :math:`x_t^j` and scaled per joint
    by the local 2D bone length, while the features that predict the
    corrections are the field features of the joint.  For every anchor the
    head predicts a correction vector :math:`v_{jm}` and a confidence logit
    :math:`s_{jm}`; the corrected positions are aggregated with softmax
    weights into the field estimate :math:`\hat{x}_F^j`.

    Args:
        embed_dim: feature width ``C``.
        num_joints: number of joints ``J``.
        grid_size: side length ``L`` of the local lattice (5 in the paper).
        grid_radius: base radius ``varrho`` of the lattice (0.04 in the paper).
        edges: optional list of undirected ``(i, j)`` bone pairs; defaults to
            the Human3.6M 17-joint skeleton.
    """

    def __init__(self, embed_dim, num_joints=17, grid_size=5, grid_radius=0.04, edges=None):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_joints = int(num_joints)
        self.grid_size = int(grid_size)
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive")
        self.num_anchors = self.grid_size ** 3
        self.grid_radius = float(grid_radius)

        axis = torch.linspace(-1.0, 1.0, self.grid_size, dtype=torch.float32)
        grid = torch.stack(
            torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
        ).reshape(-1, 3)
        self.register_buffer(
            "grid_offsets", grid * self.grid_radius, persistent=False
        )

        neighbor_index, neighbor_mask = build_adjacency(self.num_joints, edges)
        self.register_buffer("neighbor_index", neighbor_index, persistent=False)
        self.register_buffer("neighbor_mask", neighbor_mask, persistent=False)

        self.context = nn.Sequential(
            nn.Linear(self.embed_dim + 3, self.embed_dim),
            nn.GELU(),
            nn.LayerNorm(self.embed_dim),
        )
        # Three correction values and one confidence logit per anchor.
        self.query_head = nn.Linear(self.embed_dim, self.num_anchors * 4)
        # Start from the noisy joint with uniform anchor weights.
        nn.init.zeros_(self.query_head.weight)
        nn.init.zeros_(self.query_head.bias)

    def _joint_radius_from_2d(self, pose_2d):
        """Per-joint lattice radius derived from the 2D bone lengths."""
        if pose_2d.shape[-2] != self.num_joints:
            shape = (*pose_2d.shape[:-1], 1)
            return torch.full(
                shape,
                self.grid_radius,
                device=pose_2d.device,
                dtype=pose_2d.dtype,
            )
        flat_pose = pose_2d.reshape(-1, self.num_joints, 2)
        index = self.neighbor_index.to(device=pose_2d.device)
        mask = self.neighbor_mask.to(device=pose_2d.device)
        neighbor_pose = flat_pose[:, index]
        delta = neighbor_pose - flat_pose[:, :, None, :]
        lengths = delta.norm(dim=-1, keepdim=True)
        valid = mask.view(1, self.num_joints, -1, 1).to(dtype=pose_2d.dtype)
        local_length = (lengths * valid).sum(dim=2) / valid.sum(dim=2).clamp(min=1.0)
        joint_valid = (valid.sum(dim=2) > 0).to(dtype=pose_2d.dtype)
        body_length = (local_length * joint_valid).sum(dim=1, keepdim=True)
        body_length = body_length / joint_valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        relative = (local_length / body_length.clamp(min=1e-4)).clamp(0.5, 2.0)
        radius = self.grid_radius * relative
        return radius.reshape(*pose_2d.shape[:-1], 1)

    def forward(self, field_feat, noisy_pose, pose_2d=None):
        """Predict the local field estimate of every joint.

        Args:
            field_feat: field-branch features ``[..., J, C]``.
            noisy_pose: noisy 3D pose ``X_t`` of shape ``[..., J, 3]``.
            pose_2d: optional 2D pose ``[..., J, 2]`` used to scale the lattice
                per joint; without it the base radius is used for all joints.

        Returns:
            A dictionary with

            * ``points``: anchor positions ``z_jm`` ``[..., J, M, 3]``;
            * ``offsets``: anchor offsets ``Delta_jm`` ``[..., J, M, 3]``;
            * ``corrections``: predicted corrections ``v_jm`` ``[..., J, M, 3]``;
            * ``confidences``: confidence logits ``s_jm`` ``[..., J, M]``;
            * ``weights``: normalized anchor weights ``w_jm`` ``[..., J, M]``;
            * ``field_pose``: field estimate ``x_F`` ``[..., J, 3]``;
            * ``field_delta``: residual ``x_F - X_t`` ``[..., J, 3]``.
        """
        lead = field_feat.shape[:-2]
        j = self.num_joints
        c = self.embed_dim
        f = field_feat.reshape(-1, j, c)
        x = noisy_pose.reshape(-1, j, 3)
        p2d = None if pose_2d is None else pose_2d.reshape(-1, j, 2)

        context = self.context(torch.cat([f, x], dim=-1))
        raw = self.query_head(context).view(-1, j, self.num_anchors, 4)

        anchors = self.grid_offsets.to(device=x.device, dtype=x.dtype)
        if p2d is None:
            offsets = anchors.unsqueeze(0).unsqueeze(0).expand(x.shape[0], j, -1, -1)
        else:
            joint_radius = self._joint_radius_from_2d(p2d)
            radius_scale = (joint_radius / self.grid_radius).unsqueeze(-2)
            offsets = anchors.unsqueeze(0).unsqueeze(0) * radius_scale

        points = x.unsqueeze(-2) + offsets
        corrections = raw[..., 0:3]
        confidences = raw[..., 3]
        weights = torch.softmax(confidences, dim=-1)
        candidates = points + corrections
        field_pose = (weights.unsqueeze(-1) * candidates).sum(dim=-2)

        return {
            "points": points.reshape(*lead, j, self.num_anchors, 3),
            "offsets": offsets.reshape(*lead, j, self.num_anchors, 3),
            "corrections": corrections.reshape(*lead, j, self.num_anchors, 3),
            "confidences": confidences.reshape(*lead, j, self.num_anchors),
            "weights": weights.reshape(*lead, j, self.num_anchors),
            "field_pose": field_pose.reshape(*lead, j, 3),
            "field_delta": (field_pose - x).reshape(*lead, j, 3),
        }
