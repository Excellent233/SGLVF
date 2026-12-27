"""Smoke tests for the SGLVF module (plain asserts, no test framework needed)."""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sglvf import SGLVF, fuse_estimates, mpjpe_loss, vector_field_loss  # noqa: E402


def test_output_shapes():
    torch.manual_seed(0)
    b, f, j, c = 2, 3, 17, 32
    module = SGLVF(embed_dim=c, num_joints=j)
    pose_feat = torch.randn(b, f, j, c)
    pose_2d = torch.rand(b, f, j, 2)
    noisy_pose = torch.randn(b, f, j, 3)

    out = module(pose_feat, pose_2d, noisy_pose)
    assert out["pose_feat"].shape == (b, f, j, c)
    assert out["field_feat"].shape == (b, f, j, c)
    assert out["field_pose"].shape == (b, f, j, 3)
    assert out["field_delta"].shape == (b, f, j, 3)
    assert out["gate"].shape == (b, f, j)
    aux = out["field_aux"]
    assert aux["points"].shape == (b, f, j, 125, 3)
    assert aux["corrections"].shape == (b, f, j, 125, 3)
    assert aux["weights"].shape == (b, f, j, 125)
    assert torch.allclose(aux["weights"].sum(dim=-1), torch.ones(b, f, j))


def test_initialization():
    """At initialization the module starts from the noisy pose and a small gate."""
    torch.manual_seed(0)
    b, f, j, c = 2, 3, 17, 32
    module = SGLVF(embed_dim=c, num_joints=j).eval()
    pose_feat = torch.randn(b, f, j, c)
    pose_2d = torch.rand(b, f, j, 2)
    noisy_pose = torch.randn(b, f, j, 3)

    with torch.no_grad():
        out = module(pose_feat, pose_2d, noisy_pose)
    assert torch.allclose(out["field_pose"], noisy_pose, atol=1e-5)
    expected_gate = 1.0 / (1.0 + math.exp(2.0))
    assert torch.allclose(
        out["gate"], torch.full_like(out["gate"], expected_gate), atol=1e-6
    )


def test_fusion_rule_and_shape():
    pose = torch.zeros(2, 3, 17, 3)
    field = torch.ones(2, 3, 17, 3)
    gate = torch.full((2, 3, 17), 0.25)
    fused = fuse_estimates(pose, field, gate)
    assert fused.shape == (2, 3, 17, 3)
    assert torch.allclose(fused, torch.full_like(fused, 0.25))


def test_losses():
    torch.manual_seed(0)
    b, f, j = 2, 3, 17
    target = torch.randn(b, f, j, 3)
    pred = target + 0.1
    assert torch.isclose(mpjpe_loss(pred, target), torch.tensor(0.1 * math.sqrt(3.0)), atol=1e-5)

    module = SGLVF(embed_dim=32, num_joints=j)
    out = module(
        torch.randn(b, f, j, 32), torch.rand(b, f, j, 2), torch.randn(b, f, j, 3)
    )
    loss = vector_field_loss(out["field_aux"], target)
    assert loss.dim() == 0 and torch.isfinite(loss)


def test_candidate_axis_and_ablations():
    """The module accepts an extra candidate axis and the ablation variants."""
    torch.manual_seed(0)
    b, h, f, j, c = 2, 4, 3, 17, 32
    pose_2d = torch.rand(b, f, j, 2)
    noisy_pose = torch.randn(b, h, f, j, 3)
    pose_feat = torch.randn(b, h, f, j, c)

    for directions in ("both", "pose_to_field", "field_to_pose", "none"):
        module = SGLVF(embed_dim=c, num_joints=j, directions=directions)
        field_feat = module.encode_2d_field(pose_2d)
        field_feat = field_feat.unsqueeze(1).expand(b, h, f, j, c)
        out = module(
            pose_feat, pose_2d.unsqueeze(1).expand(b, h, f, j, 2), noisy_pose,
            field_feat=field_feat,
        )
        assert out["field_pose"].shape == (b, h, f, j, 3)
        assert out["gate"].shape == (b, h, f, j)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed:", name)
    print("all tests passed")
