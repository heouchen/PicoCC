import random

import cv2
import numpy as np
import torch


def configure_cuda(device):
    torch.cuda.set_device(torch.device(device))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Official HybridCC uses CUDA adaptive_avg_pool2d backward, for which this
    # Torch build has no deterministic kernel. Preserve its native arithmetic;
    # keep fixed RNG streams and deterministic kernels where supported.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)


def seed42():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
