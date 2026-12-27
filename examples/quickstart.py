"""Minimal example of inserting SGLVF into a denoising network.

The script only uses random tensors, so it does not need the Human3.6M or
MPI-INF-3DHP datasets.  It shows three things:

1. how the module is called from a denoising network (training path);
2. how the auxiliary losses of the module are computed;
3. how several candidates can share the 2D field during multi-hypothesis
   inference.

Run from the repository root with ``python examples/quickstart.py``.
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sglvf import SGLVF, mpjpe_loss, vector_field_loss  # noqa: E402


class ToyDenoiser(nn.Module):
    """Stand-in for the denoising network of a diffusion-based pose estimator.

    It only contains a point-wise feature trunk and a pose head; the real
    backbones (D3DP, DDHPose, FinePOSE) use their own spatio-temporal trunks.
    The SGLVF module is inserted after the trunk.
    """

    def __init__(self, embed_dim=512, num_joints=17):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(5, embed_dim),  # 2D pose (2) + noisy 3D pose (3)
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.pose_head = nn.Linear(embed_dim, 3)
        self.sglvf = SGLVF(embed_dim=embed_dim, num_joints=num_joints)

    def forward(self, pose_2d, noisy_pose):
        pose_feat = self.trunk(torch.cat([pose_2d, noisy_pose], dim=-1))
        return self.sglvf(
            pose_feat, pose_2d, noisy_pose, pose_head=self.pose_head
        )


def main():
    torch.manual_seed(0)
    batch, frames, joints, dim = 2, 9, 17, 512

    model = ToyDenoiser(embed_dim=dim, num_joints=joints)
    pose_2d = torch.rand(batch, frames, joints, 2)
    noisy_pose = torch.randn(batch, frames, joints, 3)
    gt_pose = torch.randn(batch, frames, joints, 3)

    # 1. Forward pass (training path).
    out = model(pose_2d, noisy_pose)
    print("field pose :", tuple(out["field_pose"].shape))
    print("field delta:", tuple(out["field_delta"].shape))
    print("fusion gate:", tuple(out["gate"].shape))
    print("fused pose :", tuple(out["fused_pose"].shape))

    # 2. Losses: main pose loss + lambda_vf * L_vf + lambda_branch * L_branch.
    lambda_vf, lambda_branch = 0.05, 0.2
    loss = (
        mpjpe_loss(out["fused_pose"], gt_pose)
        + lambda_vf * vector_field_loss(out["field_aux"], gt_pose)
        + lambda_branch * mpjpe_loss(out["pose_pose"], gt_pose)
    )
    loss.backward()
    print("loss       :", float(loss.detach()))

    # 3. Multi-hypothesis inference: H candidates share the same 2D observation,
    #    so the field features are computed once and expanded over candidates.
    h = 4
    with torch.no_grad():
        noisy_pose_h = torch.randn(batch, h, frames, joints, 3)
        pose_2d_h = pose_2d.unsqueeze(1).expand(batch, h, frames, joints, 2)
        pose_feat_h = model.trunk(torch.cat([pose_2d_h, noisy_pose_h], dim=-1))
        field_feat = model.sglvf.encode_2d_field(pose_2d)
        field_feat_h = field_feat.unsqueeze(1).expand(
            batch, h, frames, joints, dim
        )
        out_h = model.sglvf(
            pose_feat_h,
            pose_2d_h,
            noisy_pose_h,
            pose_head=model.pose_head,
            field_feat=field_feat_h,
        )
    print("fused pose (H candidates):", tuple(out_h["fused_pose"].shape))


if __name__ == "__main__":
    main()
