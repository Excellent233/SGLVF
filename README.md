# SGLVF: Skeleton-Guided Local Vector Field for Diffusion-Based 3D Human Pose Estimation

Official PyTorch implementation of the **Skeleton-Guided Local Vector Field (SGLVF)** module.

> **Scope of this repository.** Only the proposed module is released here. The
> diffusion backbones used in the experiments (D3DP, DDHPose and FinePOSE), the
> datasets and the training/evaluation pipelines are **not** included; they are
> released by their respective authors. SGLVF is a plug-in component for the
> denoising network of a diffusion-based 3D human pose estimator.

## Overview

Diffusion-based 3D human pose estimators generate several plausible poses for a
single 2D observation, but they condition the denoising network on discrete 2D
joint coordinates, so the local geometry of the skeleton remains implicit.
SGLVF makes this geometry explicit and carries it into the 3D denoising
process. The module is composed of four parts:

1. **Skeleton-aware 2D local field** (`sglvf/field2d.py`). For every bone
   adjacent to a joint, a five-point stencil (the joint centre, a sample along
   the bone, a reversed sample and two lateral samples) is placed with a radius
   proportional to the length of the bone. The samples are encoded together
   with their offsets, directions and Gaussian weights, and are averaged with
   the Gaussian weights into one feature per joint. The field is the only
   input of the field branch.
2. **Local 3D vector field** (`sglvf/field3d.py`). A lattice of anchors
   (5×5×5 by default) is placed at every noisy joint. For each anchor the head
   predicts a correction vector and a confidence; the corrected anchors are
   aggregated with softmax weights into the field estimate `X_F`.
3. **Bidirectional attention** (`sglvf/attention.py`). The pose branch and the
   field branch exchange information through attention in both directions
   instead of being concatenated.
4. **Adaptive fusion head** (`sglvf/fusion.py`). A lightweight head predicts a
   per-frame and per-joint weight `G`, and the pose estimate `X_P` and the
   field estimate `X_F` are combined as `X = (1 - G) X_P + G X_F`.

The module leaves the diffusion sampler unchanged. In the experiments it adds
2.9M trainable parameters on top of the official backbones.

## Repository structure

```
.
├── sglvf/
│   ├── __init__.py        # public API
│   ├── skeleton.py        # Human3.6M 17-joint topology
│   ├── field2d.py         # skeleton-aware 2D local field (Sec. 3.3)
│   ├── field3d.py         # local 3D vector field (Sec. 3.4)
│   ├── attention.py       # bidirectional attention (Sec. 3.5)
│   ├── fusion.py          # adaptive fusion head (Sec. 3.5)
│   ├── losses.py          # auxiliary losses (Sec. 3.6)
│   └── module.py          # SGLVF wrapper
├── examples/
│   └── quickstart.py      # runnable toy integration
├── tests/
│   └── test_smoke.py      # shape and consistency checks
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
pip install -r requirements.txt
# or, for an editable install of the package
pip install -e .
```

The module requires only PyTorch (tested with PyTorch 1.13 and 2.x).

## Quick start

`examples/quickstart.py` builds a small stand-in denoiser, inserts SGLVF after
its feature trunk and runs one forward/backward pass on random tensors:

```bash
python examples/quickstart.py
```

Minimal usage:

```python
import torch
from sglvf import SGLVF, fuse_estimates

module = SGLVF(embed_dim=512, num_joints=17, num_heads=8)

pose_feat  = torch.randn(B, F, 17, 512)   # pose-branch features from the backbone
pose_2d    = torch.rand(B, F, 17, 2)      # 2D pose sequence
noisy_pose = torch.randn(B, F, 17, 3)     # noisy 3D pose X_t

out = module(pose_feat, pose_2d, noisy_pose)
# out["pose_feat"]  : updated pose-branch features
# out["field_feat"] : updated field-branch features
# out["field_pose"] : field estimate X_F
# out["gate"]       : fusion weight G, one scalar per frame and joint

pose_pose = pose_head(out["pose_feat"])   # the backbone's own pose head
fused_pose = fuse_estimates(pose_pose, out["field_pose"], out["gate"])
```

When a callable `pose_head` is passed to `module(...)`, the pose estimate
`pose_pose` and the fused pose `fused_pose` are returned directly:

```python
out = module(pose_feat, pose_2d, noisy_pose, pose_head=pose_head)
fused_pose = out["fused_pose"]
```

## Integration into a denoising network

The module is inserted into the denoising network of a diffusion-based pose
estimator, after the spatio-temporal trunk of the pose branch:

1. the trunk processes the 2D pose and the noisy 3D pose and produces the
   pose-branch features `F_P` (`[..., J, C]`);
2. the field branch encodes the 2D pose as the skeleton-aware 2D local field
   (`module.encode_2d_field(pose_2d)`, optionally adding the timestep embedding
   of the diffusion model);
3. the two branches exchange information through bidirectional attention;
4. the local 3D vector field predicts the field estimate `X_F` from the updated
   field features and the noisy pose `X_t`;
5. the pose head predicts `X_P` from the updated pose-branch features, and the
   adaptive fusion head combines `X_P` and `X_F`.

Inputs and outputs of `SGLVF.forward`:

| Argument | Shape | Description |
| --- | --- | --- |
| `pose_feat` | `[..., J, C]` | pose-branch features from the backbone trunk |
| `pose_2d` | `[..., J, 2]` | 2D pose sequence; also sets the per-joint grid radius |
| `noisy_pose` | `[..., J, 3]` | noisy 3D pose `X_t` at the current diffusion step |
| `time_embed` | `[..., J, C]`, optional | timestep embedding added to the field |
| `pose_head` | callable, optional | maps updated pose features to `[..., J, 3]` |
| `field_feat` | `[..., J, C]`, optional | precomputed field features (see below) |

The returned dictionary contains `pose_feat`, `field_feat`, `field_pose`,
`field_delta` (`X_F - X_t`), `gate` (`[..., J]`), `field_aux` (per-anchor grid
points, corrections, confidences and weights), and, when `pose_head` is given,
`pose_pose` and `fused_pose`.

**Multi-hypothesis inference.** The 2D local field does not depend on the
candidate, so it can be computed once and shared by all `H` candidates. Expand
the 2D pose and the precomputed field features along the candidate axis:

```python
field_feat = module.encode_2d_field(pose_2d, time_embed)        # [B, F, J, C]
field_feat = field_feat.unsqueeze(1).expand(B, H, F, J, C)
pose_2d_h = pose_2d.unsqueeze(1).expand(B, H, F, J, 2)
out = module(pose_feat_h, pose_2d_h, noisy_pose_h,
             pose_head=pose_head, field_feat=field_feat)
```

Pass the timestep embedding to `encode_2d_field` when the field features are
precomputed; `time_embed` is ignored by `forward` when `field_feat` is given.

**Initialization.** The last layer of the 2D field encoder and the 3D prediction
head are zero-initialized, and the fusion head is initialized with a bias of
-2.0 (`G ≈ 0.12`), so the module starts from the noisy joint and does not
disturb the pre-trained denoiser.

## Training losses

The module is trained with the main pose loss and two auxiliary terms:

```
L = L_pose + lambda_vf * L_vf + lambda_branch * L_branch
```

* `L_pose`: the mean per-joint Euclidean distance between the fused pose and
  the ground truth (`mpjpe_loss` in `sglvf/losses.py`);
* `L_vf`: smooth-L1 between the predicted corrections and the corrections
  towards the ground truth at every anchor (`vector_field_loss`);
* `L_branch`: the mean per-joint Euclidean distance of the pose branch.

We use `lambda_vf = 0.05` and `lambda_branch = 0.2`. `L_branch` is omitted when
the field branch is disabled.

```python
from sglvf import mpjpe_loss, vector_field_loss

loss = (
    mpjpe_loss(out["fused_pose"], gt_pose)
    + 0.05 * vector_field_loss(out["field_aux"], gt_pose)
    + 0.2 * mpjpe_loss(out["pose_pose"], gt_pose)
)
```

The module can be trained jointly with the backbone or on top of a frozen
backbone. On FinePOSE, keeping the official trunk frozen and training only the
2.9M parameters of the module already gives the reported gain.

## Default hyper-parameters

| Symbol | Meaning | Value |
| --- | --- | --- |
| `C` | feature width (`embed_dim`) | 512 |
| `J` | number of joints (`num_joints`) | 17 |
| — | attention heads (`num_heads`) | 8 |
| `eta` | base radius of the 2D stencil (`sigma`) | 0.08 |
| `L` | side length of the 3D lattice (`grid_size`) | 5 (125 anchors) |
| `varrho` | base radius of the 3D lattice (`grid_radius`) | 0.04 |
| `lambda_vf` | weight of the vector-field loss | 0.05 |
| `lambda_branch` | weight of the branch loss | 0.2 |
| — | attention dropout (`dropout`) | 0.0 |

## Results

On Human3.6M Protocol #1 (detected 2D input), the module reduces the MPJPE of
three released diffusion backbones, from 35.4 to 34.0 mm on D3DP, from 33.6 to
30.4 mm on DDHPose and from 31.9 to 31.0 mm on FinePOSE, and improves all
fifteen actions on the three backbones. On MPI-INF-3DHP it improves the AUC and
the MPJPE. See the paper for the full results.

## Citation

If you find this code useful, please cite the paper:

```bibtex
@article{zhou2026sglvf,
  title   = {Skeleton-Guided Local Vector Field for Diffusion-Based 3D Human Pose Estimation},
  author  = {Zhou, Yan},
  journal = {Preprint},
  year    = {2026}
}
```

## License

This repository is released under the MIT License; see [LICENSE](LICENSE).

## Acknowledgements

We thank the authors of D3DP, DDHPose and FinePOSE for releasing their code and
checkpoints, which made the experiments in the paper possible.
