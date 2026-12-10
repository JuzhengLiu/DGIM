"""Use the same numeric kernels in each DGIM training and scoring process."""

import os
import hashlib


def pair_order_digest(indices):
    """Hash a complete sequence of manifest indices, including the last partial batch."""
    return hashlib.sha256(indices.detach().cpu().numpy().astype('<i8', copy=False).tobytes()).hexdigest()


def configure_determinism():
    # cuBLAS reads this when its first CUDA workspace is constructed.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def runtime_signature(device):
    """Record the numerical environment alongside checkpoints for repeat runs."""
    import torch

    return {
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
    }
