"""Deterministic numerical environment for an explicitly requested export."""
import os
from pathlib import Path


def child_environment(environ):
    result = dict(environ)
    directory = str(Path(__file__).resolve().parent)
    paths = [p for p in result.get('PYTHONPATH', '').split(os.pathsep) if p and p != directory]
    result.update(EGO_DETERMINISTIC_CONTOUR='1', EGO_DETERMINISTIC_SITE=directory,
                  CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='0',
                  NVIDIA_TF32_OVERRIDE='0', PYTHONPATH=os.pathsep.join([directory, *paths]))
    return result


def configure_torch():
    import random
    import numpy as np
    import torch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
