"""SGLVF: Skeleton-Guided Local Vector Field module.

This package contains the SGLVF module proposed in "Skeleton-Guided Local
Vector Field for Diffusion-Based 3D Human Pose Estimation".  The module is a
plug-in component for the denoising network of diffusion-based 3D human pose
estimators; the diffusion backbones themselves are not included.

Public objects:

* :class:`SGLVF` -- the complete module;
* :class:`SkeletonAware2DLocalField` -- the 2D local field;
* :class:`Local3DVectorField` -- the local 3D vector field;
* :class:`BidirectionalAttention` -- attention between the two branches;
* :class:`AdaptiveFusionHead` and :func:`fuse_estimates` -- the fusion stage;
* :func:`mpjpe_loss` and :func:`vector_field_loss` -- auxiliary losses.
"""

from .attention import BidirectionalAttention
from .field2d import SkeletonAware2DLocalField
from .field3d import Local3DVectorField
from .fusion import AdaptiveFusionHead, fuse_estimates
from .losses import mpjpe_loss, vector_field_loss
from .module import SGLVF
from .skeleton import H36M_EDGES, build_adjacency

__all__ = [
    "SGLVF",
    "SkeletonAware2DLocalField",
    "Local3DVectorField",
    "BidirectionalAttention",
    "AdaptiveFusionHead",
    "fuse_estimates",
    "mpjpe_loss",
    "vector_field_loss",
    "H36M_EDGES",
    "build_adjacency",
]

__version__ = "0.1.0"
