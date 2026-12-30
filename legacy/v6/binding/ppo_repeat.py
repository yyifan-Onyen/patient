"""Request deterministic kernels, before initiating the official trainer."""
import os
from pathlib import Path
import runpy

if __name__=='__main__':
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    assert os.environ.get('PYTHONHASHSEED')=='27'
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    print('deterministic kernels',torch.are_deterministic_algorithms_enabled())
    runpy.run_module('binding.ppo_response',run_name='__main__')
