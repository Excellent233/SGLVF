"""Adaptive fusion head and fusion rule (Sec. 3.5 of the paper)."""

from __future__ import annotations

import torch
import torch.nn as nn


class AdaptiveFusionHead(nn.Module):
    r"""Predicts a per-frame and per-joint fusion weight.

    The head maps the concatenated pose-branch and field-branch features to a
    scalar logit, which is squashed into :math:`G \in (0, 1)` and broadcast over
    the three coordinates.  The two estimates of the same joint are combined as

    .. math::

        \hat{X} = (1 - G)\,\hat{X}_P + G\,\hat{X}_F,

    so the weight decides how much the field branch contributes at every frame
    and joint.  The head is initialized with a bias of ``-2.0``, so at the
    beginning of training :math:`G \approx 0.12` and the pose branch dominates.

    Args:
        embed_dim: feature width ``C``.
        init_bias: initial bias of the linear layer.
    """

    def __init__(self, embed_dim, init_bias=-2.0):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.norm = nn.LayerNorm(2 * self.embed_dim)
        self.head = nn.Linear(2 * self.embed_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, float(init_bias))

    def forward(self, pose_feat, field_feat):
        """Predict the fusion weight.

        Args:
            pose_feat: pose-branch features ``[..., C]``.
            field_feat: field-branch features ``[..., C]``.

        Returns:
            Fusion weight ``G`` of shape ``[..., 1]``.
        """
        fusion_input = torch.cat([pose_feat, field_feat], dim=-1)
        return torch.sigmoid(self.head(self.norm(fusion_input)))


def fuse_estimates(pose_pose, field_pose, gate):
    r"""Combine the two pose estimates with the fusion weight.

    Implements :math:`\hat{X} = (1 - G)\,\hat{X}_P + G\,\hat{X}_F`.

    Args:
        pose_pose: pose-branch estimate ``[..., J, 3]``.
        field_pose: field-branch estimate ``[..., J, 3]``.
        gate: fusion weight ``[..., J]`` or ``[..., J, 1]``.

    Returns:
        The fused pose estimate of shape ``[..., J, 3]``.
    """
    if gate.dim() == pose_pose.dim() - 1:
        gate = gate.unsqueeze(-1)
    return pose_pose + gate * (field_pose - pose_pose)
