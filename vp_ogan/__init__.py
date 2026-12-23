"""VP-OGAN: Volume-Preserving Optical Generative Adversarial Networks (Route A NumPy/BLAS)."""

from .butterfly import ButterflyUnitaryLayer
from .hardware import (
    apply_thermal_crosstalk,
    compute_ppa_table,
    physical_forward_full_link,
    quantize_array,
)
from .layers import (
    AdamOptimizer,
    RealImagBiasLayer,
    RealImagTanhLayer,
    RealImagVPScalingLayer,
)
from .metrics import (
    MNISTEvalClassifier,
    compute_knn_precision_recall,
    evaluate_generated_mnist,
    evaluate_mog_samples,
)
from .models import (
    Discriminator,
    MLPGenerator,
    VPOGANGenerator,
    bce_with_logits_forward_backward,
    compute_io_jacobian_svd,
    wasserstein_linear_forward_backward,
)
from .neurophox_rm import NeurophoxRMTorch

__all__ = [
    "AdamOptimizer",
    "ButterflyUnitaryLayer",
    "Discriminator",
    "MLPGenerator",
    "MNISTEvalClassifier",
    "NeurophoxRMTorch",
    "RealImagBiasLayer",
    "RealImagTanhLayer",
    "RealImagVPScalingLayer",
    "VPOGANGenerator",
    "apply_thermal_crosstalk",
    "bce_with_logits_forward_backward",
    "compute_io_jacobian_svd",
    "compute_knn_precision_recall",
    "compute_ppa_table",
    "evaluate_generated_mnist",
    "evaluate_mog_samples",
    "physical_forward_full_link",
    "quantize_array",
    "wasserstein_linear_forward_backward",
]
