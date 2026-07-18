#!/usr/bin/env python3
"""
Test script for Task 1: Environment Configuration and Validation
Verifies all dependencies are installed and CUDA is available.
"""

import sys
import subprocess
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """Test that all required packages can be imported."""
    print("=" * 60)
    print("Testing Package Imports")
    print("=" * 60)
    
    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'timm': 'TIMM (PyTorch Image Models)',
        'mne': 'MNE (EEG Processing)',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'scipy': 'SciPy',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'PIL': 'Pillow',
        'tqdm': 'TQDM',
        'streamlit': 'Streamlit',
        'yaml': 'PyYAML',
    }
    
    failed = []
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"  [OK] {name}")
        except ImportError as e:
            print(f"  [FAIL] {name}: {e}")
            failed.append(name)
    
    if failed:
        print(f"\nFailed to import: {', '.join(failed)}")
        return False
    return True


def test_cuda():
    """Test CUDA availability and GPU info."""
    print("\n" + "=" * 60)
    print("Testing CUDA/GPU")
    print("=" * 60)
    
    import torch
    
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  cuDNN version: {torch.backends.cudnn.version()}")
        print(f"  GPU count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\n  GPU {i}: {props.name}")
            print(f"    Total memory: {props.total_memory / 1e9:.2f} GB")
            print(f"    Multi-processors: {props.multi_processor_count}")
            print(f"    Compute capability: {props.major}.{props.minor}")
        
        # Test GPU computation
        print("\n  Testing GPU computation...")
        x = torch.randn(1000, 1000, device='cuda')
        y = torch.randn(1000, 1000, device='cuda')
        z = torch.matmul(x, y)
        del x, y, z
        torch.cuda.empty_cache()
        print("  [OK] GPU computation successful")
        
        return True
    else:
        print("  [WARNING] CUDA not available, will use CPU")
        return False


def test_config():
    """Test configuration module."""
    print("\n" + "=" * 60)
    print("Testing Configuration")
    print("=" * 60)
    
    try:
        from src.config import (
            eeg_config, model_config, training_config,
            ensure_directories, get_device, print_config
        )
        
        print(f"  EEG channels: {eeg_config.n_channels}")
        print(f"  EEG sampling freq: {eeg_config.sfreq} Hz")
        print(f"  Model backbone: {model_config.backbone_name}")
        print(f"  Training batch size: {training_config.batch_size}")
        print(f"  AMP enabled: {training_config.use_amp}")
        
        ensure_directories()
        print("  [OK] Directories created/verified")
        
        device = get_device()
        print(f"  [OK] Device: {device}")
        
        return True
    except Exception as e:
        print(f"  [FAIL] Configuration error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reproducibility():
    """Test reproducibility utilities."""
    print("\n" + "=" * 60)
    print("Testing Reproducibility")
    print("=" * 60)
    
    try:
        import torch
        import numpy as np
        import random
        from src.utils.seed import set_seed, get_random_state, set_random_state, SeedContext
        
        # Test set_seed
        set_seed(42)
        torch_val1 = torch.rand(5)
        np_val1 = np.random.rand(5)
        py_val1 = random.random()
        
        # Reset and verify same values
        set_seed(42)
        torch_val2 = torch.rand(5)
        np_val2 = np.random.rand(5)
        py_val2 = random.random()
        
        assert torch.allclose(torch_val1, torch_val2), "PyTorch not reproducible"
        assert np.allclose(np_val1, np_val2), "NumPy not reproducible"
        assert py_val1 == py_val2, "Python random not reproducible"
        
        print("  [OK] Reproducibility verified")
        
        # Test SeedContext
        set_seed(100)
        with SeedContext(200):
            ctx_val = random.random()
        
        post_ctx_val = random.random()
        set_seed(100)
        post_ctx_val2 = random.random()
        
        assert post_ctx_val == post_ctx_val2, "SeedContext didn't restore state"
        print("  [OK] SeedContext verified")
        
        return True
    except Exception as e:
        print(f"  [FAIL] Reproducibility error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_logging():
    """Test logging utilities."""
    print("\n" + "=" * 60)
    print("Testing Logging")
    print("=" * 60)
    
    try:
        from src.utils.logging import setup_logger, get_logger, MetricTracker, ProgressLogger
        
        logger = setup_logger('test_env', level='INFO')
        logger.info("Test log message")
        
        tracker = MetricTracker(['loss', 'acc'])
        tracker.update({'loss': 0.5, 'acc': 0.9})
        tracker.update({'loss': 0.4, 'acc': 0.92})
        
        assert abs(tracker.get_average('loss') - 0.45) < 1e-6
        assert abs(tracker.get_average('acc') - 0.91) < 1e-6
        
        print("  [OK] Logging utilities verified")
        
        return True
    except Exception as e:
        print(f"  [FAIL] Logging error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_memory():
    """Test GPU memory usage with typical model input."""
    print("\n" + "=" * 60)
    print("Testing GPU Memory with Sample Batch")
    print("=" * 60)
    
    try:
        import torch
        if not torch.cuda.is_available():
            print("  [SKIP] No GPU available")
            return True
        
        # Clear cache
        torch.cuda.empty_cache()
        
        # Get initial memory
        torch.cuda.reset_peak_memory_stats()
        initial_memory = torch.cuda.memory_allocated() / 1e6  # MB
        
        print(f"  Initial memory: {initial_memory:.2f} MB")
        
        # Create sample batch (batch_size=16, 224x224x3 images)
        batch_size = 16
        sample_batch = torch.randn(batch_size, 3, 224, 224, device='cuda')
        
        # Test forward pass through typical CNN feature extractor
        # Simulate EfficientNet-B3 style operations
        from torch import nn
        conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3).cuda()
        bn1 = nn.BatchNorm2d(64).cuda()
        relu = nn.ReLU(inplace=True)
        pool = nn.MaxPool2d(3, stride=2, padding=1)
        
        x = conv1(sample_batch)
        x = bn1(x)
        x = relu(x)
        x = pool(x)
        
        peak_memory = torch.cuda.max_memory_allocated() / 1e6  # MB
        current_memory = torch.cuda.memory_allocated() / 1e6  # MB
        
        print(f"  Current memory: {current_memory:.2f} MB")
        print(f"  Peak memory: {peak_memory:.2f} MB")
        print(f"  Batch size: {batch_size}")
        
        # Cleanup
        del sample_batch, x, conv1, bn1, relu, pool
        torch.cuda.empty_cache()
        
        # Check if we have enough memory for full model
        total_gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n  Total GPU memory: {total_gpu_memory:.2f} GB")
        
        if total_gpu_memory < 8:
            print("  [INFO] RTX 3050 6GB detected - using batch_size=16 with AMP")
        else:
            print("  [INFO] Sufficient memory for batch_size=32")
        
        return True
    except Exception as e:
        print(f"  [FAIL] Memory test error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_amp():
    """Test Automatic Mixed Precision."""
    print("\n" + "=" * 60)
    print("Testing Automatic Mixed Precision (AMP)")
    print("=" * 60)
    
    try:
        import torch
        if not torch.cuda.is_available():
            print("  [SKIP] No GPU available")
            return True
        
        # Test AMP autocast
        with torch.amp.autocast('cuda'):
            x = torch.randn(32, 3, 224, 224, device='cuda')
            conv = torch.nn.Conv2d(3, 64, 3, padding=1).cuda()
            y = conv(x)
            print(f"  Output dtype with AMP: {y.dtype}")
            assert y.dtype == torch.float16, "AMP should produce float16"
        
        # Test GradScaler
        scaler = torch.amp.GradScaler('cuda')
        print(f"  GradScaler enabled: {scaler.is_enabled()}")
        
        print("  [OK] AMP verified")
        
        # Cleanup
        del x, y, conv
        torch.cuda.empty_cache()
        
        return True
    except Exception as e:
        print(f"  [FAIL] AMP test error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("TASK 1: Environment Configuration Test Suite")
    print("=" * 60 + "\n")
    
    results = {
        'imports': test_imports(),
        'cuda': test_cuda(),
        'config': test_config(),
        'reproducibility': test_reproducibility(),
        'logging': test_logging(),
        'memory': test_memory(),
        'amp': test_amp(),
    }
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status} {test_name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("All tests passed! Environment is ready.")
        print("Task 1 completed successfully!")
    else:
        print("Some tests failed. Please check the output above.")
    print("=" * 60 + "\n")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
