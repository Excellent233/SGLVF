"""Bidirectional attention between the pose branch and the field branch (Sec. 3.5)."""

from __future__ import annotations

import torch
import torch.nn as nn


class BidirectionalAttention(nn.Module):
    r"""Bidirectional attention between the pose branch and the field branch.

    The two branches receive different inputs and carry complementary
    information, so their features are exchanged through attention in both
    directions instead of being concatenated:

    .. math::

        F_P' = F_P + \mathrm{Attn}(F_P, F_F, F_F), \qquad
        F_F' = F_F + \mathrm{Attn}(F_F, F_P, F_P)

    where ``pose -> field`` denotes the attention direction from the pose
    branch to the field branch: the pose branch queries the field branch, and
    ``field -> pose`` the reverse.  The attention is cross-attention between
    the two branches with a residual connection, layer normalization and
    dropout.

    Args:
        embed_dim: feature width ``C``.
        num_heads: number of attention heads.
        dropout: dropout of the attention and of the residual branch.
        directions: attention directions to use, one of ``"both"`` (default),
            ``"pose_to_field"``, ``"field_to_pose"`` or ``"none"``.  The last
            three correspond to the ablation variants of the paper.
    """

    _CHOICES = ("both", "pose_to_field", "field_to_pose", "none")

    def __init__(self, embed_dim, num_heads=8, dropout=0.0, directions="both"):
        super().__init__()
        if directions not in self._CHOICES:
            raise ValueError(
                f"directions must be one of {self._CHOICES}, got {directions!r}"
            )
        self.embed_dim = int(embed_dim)
        self.directions = directions
        self.pose_norm = nn.LayerNorm(self.embed_dim)
        self.field_norm = nn.LayerNorm(self.embed_dim)
        self.pose_to_field = (
            nn.MultiheadAttention(
                self.embed_dim, num_heads, dropout=dropout, batch_first=True
            )
            if directions in ("both", "pose_to_field")
            else None
        )
        self.field_to_pose = (
            nn.MultiheadAttention(
                self.embed_dim, num_heads, dropout=dropout, batch_first=True
            )
            if directions in ("both", "field_to_pose")
            else None
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, pose_feat, field_feat):
        """Exchange information between the pose and field features.

        Args:
            pose_feat: pose-branch features ``[..., J, C]``.
            field_feat: field-branch features ``[..., J, C]``.

        Returns:
            Updated ``(pose_feat, field_feat)`` with the same shapes.
        """
        lead = pose_feat.shape[:-2]
        pose = pose_feat.reshape(-1, *pose_feat.shape[-2:])
        field = field_feat.reshape(-1, *field_feat.shape[-2:])

        if self.directions != "none":
            pose_query = self.pose_norm(pose)
            field_query = self.field_norm(field)
            if self.pose_to_field is not None:
                from_field, _ = self.pose_to_field(
                    pose_query, field_query, field_query
                )
                pose = pose + self.dropout(from_field)
            if self.field_to_pose is not None:
                from_pose, _ = self.field_to_pose(
                    field_query, pose_query, pose_query
                )
                field = field + self.dropout(from_pose)

        return (
            pose.reshape(*lead, *pose.shape[-2:]),
            field.reshape(*lead, *field.shape[-2:]),
        )
