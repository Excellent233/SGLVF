"""Auxiliary training losses of the SGLVF module (Sec. 3.6 of the paper)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mpjpe_loss(predicted, target):
    """Mean per-joint Euclidean distance between two 3D poses.

    This is the training objective used for the fused pose (``L_pose``) and for
    the pose branch (``L_branch``): the mean Euclidean distance between the
    predicted and the ground-truth joint positions.

    Args:
        predicted: predicted pose ``[..., J, 3]``.
        target: ground-truth pose ``[..., J, 3]``.

    Returns:
        Scalar loss.
    """
    if predicted.shape != target.shape:
        raise ValueError(
            f"expected predicted and target to have the same shape, "
            f"got {tuple(predicted.shape)} and {tuple(target.shape)}"
        )
    return torch.mean(torch.norm(predicted - target, dim=-1))


def vector_field_loss(field_aux, target_pose):
    """Supervise the correction vectors at every anchor (``L_vf``).

    The target correction of anchor ``m`` of joint ``j`` is the vector from the
    anchor position ``z_jm`` to the ground-truth joint position ``x0_j``.  The
    predicted corrections are compared with these targets for every anchor, so
    the vector field stays meaningful even where its aggregation weight is
    small.

    Args:
        field_aux: dictionary returned by
            :class:`sglvf.field3d.Local3DVectorField` (uses ``"points"`` and
            ``"corrections"``).
        target_pose: ground-truth 3D pose ``[..., J, 3]``.

    Returns:
        Scalar loss.
    """
    target = target_pose.unsqueeze(-2) - field_aux["points"]
    return F.smooth_l1_loss(field_aux["corrections"], target)
