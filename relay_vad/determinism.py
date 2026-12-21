import os
import random

import numpy as np
import torch


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    # PyTorch 2.9 exposes the precision policy through fp32_precision.  The
    # legacy runner explicitly selected IEEE for both matmul and cuDNN; only
    # toggling allow_tf32 leaves the new policy at "none" and can change the
    # CUDA matmul algorithm after otherwise identical updates.
    cuda_matmul = getattr(torch.backends.cuda, "matmul", None)
    if cuda_matmul is not None and hasattr(cuda_matmul, "fp32_precision"):
        cuda_matmul.fp32_precision = "ieee"
    elif cuda_matmul is not None and hasattr(cuda_matmul, "allow_tf32"):
        cuda_matmul.allow_tf32 = False
    cudnn_backend = getattr(torch.backends, "cudnn", None)
    cudnn_conv = getattr(cudnn_backend, "conv", None) if cudnn_backend is not None else None
    if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
        cudnn_conv.fp32_precision = "ieee"
    elif cudnn_backend is not None and hasattr(cudnn_backend, "allow_tf32"):
        cudnn_backend.allow_tf32 = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)
