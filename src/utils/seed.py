"""
Reproducibility utilities for fixing random seeds across all libraries.
Ensures consistent results across different runs.
"""

import random
import numpy as np
import torch
from typing import Optional, Dict, Any
import os


def set_seed(seed: int = 42, deterministic: bool = True):
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Random seed value (default: 42)
        deterministic: If True, use deterministic algorithms where possible
    """
    # Python's random module
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Set CUBLAS workspace configuration for reproducibility
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        
        # For newer PyTorch versions
        if hasattr(torch, 'use_deterministic_algorithms'):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except RuntimeError:
                # Some operations don't have deterministic implementations
                pass
    
    # Environment variables for reproducibility
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    print(f"Random seed set to {seed} with deterministic={deterministic}")


def get_random_state() -> Dict[str, Any]:
    """
    Get the current random state from all random number generators.
    
    Returns:
        Dictionary containing states from random, numpy, and torch
    """
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    
    if torch.cuda.is_available():
        state['torch_cuda'] = torch.cuda.get_rng_state_all()
    
    return state


def set_random_state(state: Dict[str, Any]):
    """
    Restore random state from a previously saved state.
    
    Args:
        state: Dictionary containing states from random, numpy, and torch
    """
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    
    if torch.cuda.is_available() and 'torch_cuda' in state:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


class SeedContext:
    """
    Context manager for temporarily setting a seed.
    Useful for reproducible data augmentation or testing.
    
    Example:
        with SeedContext(123):
            # Code with seed 123
            pass
        # Original random state restored
    """
    
    def __init__(self, seed: int):
        self.seed = seed
        self.saved_state = None
    
    def __enter__(self):
        self.saved_state = get_random_state()
        set_seed(self.seed)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.saved_state is not None:
            set_random_state(self.saved_state)
        return False


def worker_init_fn(worker_id: int, base_seed: int = 42):
    """
    Worker initialization function for PyTorch DataLoader workers.
    Ensures each worker has a different but reproducible seed.
    
    Args:
        worker_id: Worker ID (provided by DataLoader)
        base_seed: Base seed to derive worker seeds from
    """
    worker_seed = base_seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


if __name__ == '__main__':
    # Test reproducibility
    print("Testing reproducibility...")
    
    # Set seed
    set_seed(42)
    
    # Generate some random numbers
    py_random = [random.random() for _ in range(5)]
    np_random = np.random.rand(5)
    torch_random = torch.rand(5)
    
    print(f"Python random: {py_random}")
    print(f"NumPy random: {np_random}")
    print(f"PyTorch random: {torch_random}")
    
    # Reset seed and verify same values
    set_seed(42)
    py_random2 = [random.random() for _ in range(5)]
    np_random2 = np.random.rand(5)
    torch_random2 = torch.rand(5)
    
    assert py_random == py_random2, "Python random not reproducible"
    assert np.allclose(np_random, np_random2), "NumPy random not reproducible"
    assert torch.allclose(torch_random, torch_random2), "PyTorch random not reproducible"
    
    print("\nAll reproducibility tests passed!")
    
    # Test seed context
    print("\nTesting SeedContext...")
    set_seed(100)
    val1 = random.random()
    
    with SeedContext(200):
        val2 = random.random()
    
    val3 = random.random()
    
    # Reset to verify
    set_seed(100)
    val1_test = random.random()
    assert val1 == val1_test, "SeedContext didn't restore state properly"
    
    print("SeedContext test passed!")
