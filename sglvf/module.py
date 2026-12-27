"""Skeleton-Guided Local Vector Field (SGLVF) module."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import BidirectionalAttention
from .field2d import SkeletonAware2DLocalField
from .field3d import Local3DVectorField
from .fusion import AdaptiveFusionHead, fuse_estimates


class SGLVF(nn.Module):
    r"""Skeleton-Guided Local Vector Field module.

    The module is inserted into the denoising network of a diffusion-based
    3D human pose estimator.  It is composed of four parts:

    1. a **skeleton-aware 2D local field** that encodes the bones around every
       2D joint as a joint-level Gaussian heat map (:class:`SkeletonAware2DLocalField`);
    2. a **local 3D vector field** anchored at each noisy joint that predicts
       correction vectors and confidences on a local lattice (:class:`Local3DVectorField`);
    3. a **bidirectional attention** that exchanges information between the
       pose branch and the field branch (:class:`BidirectionalAttention`);
    4. an **adaptive fusion head** that predicts a per-frame and per-joint
       weight and combines the two estimates (:class:`AdaptiveFusionHead`).

    The pose branch and the field branch receive different inputs: the pose
    branch receives the 2D pose together with the noisy 3D pose, while the
    field branch receives the Gaussian field only.  The module leaves the
    diffusion sampler unchanged.

    Args:
        embed_dim: feature width ``C`` of the pose branch.
        num_joints: number of joints ``J`` (17 for Human3.6M / MPI-INF-3DHP).
        num_heads: number of attention heads.
        sigma: base radius ``eta`` of the 2D stencil (0.08 in the paper).
        grid_size: side length ``L`` of the local 3D lattice (5 in the paper,
            i.e. 125 anchors per joint).
        grid_radius: base radius ``varrho`` of the 3D lattice (0.04 in the paper).
        dropout: dropout used by the attention.
        directions: attention directions, one of ``"both"`` (default),
            ``"pose_to_field"``, ``"field_to_pose"`` or ``"none"``.
        edges: optional list of undirected bone ``(i, j)`` pairs; defaults to
            the Human3.6M 17-joint skeleton.
    """

    def __init__(
        self,
        embed_dim,
        num_joints=17,
        num_heads=8,
        sigma=0.08,
        grid_size=5,
        grid_radius=0.04,
        dropout=0.0,
        directions="both",
        edges=None,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_joints = int(num_joints)

        self.field_2d = SkeletonAware2DLocalField(
            self.embed_dim,
            num_joints=self.num_joints,
            sigma=sigma,
            edges=edges,
        )
        self.field_3d = Local3DVectorField(
            self.embed_dim,
            num_joints=self.num_joints,
            grid_size=grid_size,
            grid_radius=grid_radius,
            edges=edges,
        )
        self.field_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_joints, self.embed_dim)
        )
        self.field_norm = nn.LayerNorm(self.embed_dim)
        self.attention = BidirectionalAttention(
            self.embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            directions=directions,
        )
        self.fusion = AdaptiveFusionHead(self.embed_dim)

    def encode_2d_field(self, pose_2d, time_embed=None):
        """Compute the field-branch features from a 2D pose sequence.

        Args:
            pose_2d: 2D pose coordinates of shape ``[..., J, 2]``.
            time_embed: optional timestep embedding of the diffusion model,
                broadcastable to ``[..., J, C]``.

        Returns:
            Field-branch features of shape ``[..., J, C]``.
        """
        field_feat = self.field_2d(pose_2d) + self.field_pos_embed
        if time_embed is not None:
            field_feat = field_feat + time_embed
        return self.field_norm(field_feat)

    def forward(
        self,
        pose_feat,
        pose_2d=None,
        noisy_pose=None,
        time_embed=None,
        pose_head=None,
        field_feat=None,
    ):
        """Apply the module to the pose-branch features of a denoiser.

        Args:
            pose_feat: pose-branch features ``F_P`` of shape ``[..., J, C]``,
                e.g. the output of the spatio-temporal trunk of the backbone.
            pose_2d: 2D pose sequence ``[..., J, 2]``.  Required unless
                ``field_feat`` is given; it is also used to scale the local 3D
                lattice of every joint.
            noisy_pose: noisy 3D pose ``X_t`` of shape ``[..., J, 3]``.
            time_embed: optional timestep embedding for the field branch.  It
                is used only when the field features are computed inside
                ``forward``; when ``field_feat`` is given, pass it to
                :meth:`encode_2d_field` instead.
            pose_head: optional callable that maps the updated pose-branch
                features to a 3D pose ``[..., J, 3]``.  When it is given, the
                pose estimate and the fused pose are returned as well.
            field_feat: optional precomputed field features, e.g. the output of
                :meth:`encode_2d_field` for the 2D pose.  It is useful to avoid
                recomputing the field for every candidate in multi-hypothesis
                inference.

        Returns:
            A dictionary with

            * ``pose_feat``: updated pose-branch features ``[..., J, C]``;
            * ``field_feat``: updated field-branch features ``[..., J, C]``;
            * ``field_pose``: field estimate ``X_F`` ``[..., J, 3]``;
            * ``field_delta``: field residual ``X_F - X_t`` ``[..., J, 3]``;
            * ``gate``: fusion weight ``G`` ``[..., J]``;
            * ``field_aux``: per-anchor outputs of the local 3D vector field;
            * ``pose_pose`` and ``fused_pose``: present only when ``pose_head``
              is given.
        """
        if field_feat is None:
            if pose_2d is None:
                raise ValueError("either field_feat or pose_2d must be provided")
            field_feat = self.encode_2d_field(pose_2d, time_embed=time_embed)
        if noisy_pose is None:
            raise ValueError("noisy_pose is required")

        pose_feat, field_feat = self.attention(pose_feat, field_feat)
        field_aux = self.field_3d(field_feat, noisy_pose, pose_2d)
        gate = self.fusion(pose_feat, field_feat).squeeze(-1)

        out = {
            "pose_feat": pose_feat,
            "field_feat": field_feat,
            "field_pose": field_aux["field_pose"],
            "field_delta": field_aux["field_delta"],
            "gate": gate,
            "field_aux": field_aux,
        }
        if pose_head is not None:
            pose_pose = pose_head(pose_feat)
            out["pose_pose"] = pose_pose
            out["fused_pose"] = fuse_estimates(
                pose_pose, field_aux["field_pose"], gate
            )
        return out
