import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import sys
import os

# Prevent Anaconda OpenMP / oneDNN conflicts
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

print("=" * 50)
print("ENVIRONMENT DIAGNOSTIC CHECK")
print("=" * 50)
print(f"Python Executable: {sys.executable}\n")

# 1. Check NumPy
try:
    import numpy as np
    print(f"[OK] NumPy version: {np.__version__}")
except ImportError as e:
    print(f"[FAIL] NumPy import failed: {e}")

# 2. Check Pandas
try:
    import pandas as pd
    print(f"[OK] Pandas version: {pd.__version__}")
except ImportError as e:
    print(f"[FAIL] Pandas import failed: {e}")

# 3. Check Scikit-Learn
try:
    import sklearn
    print(f"[OK] Scikit-Learn version: {sklearn.__version__}")
except ImportError as e:
    print(f"[FAIL] Scikit-Learn import failed: {e}")

# 4. Check TensorFlow / Keras
try:
    import tensorflow as tf
    print(f"[OK] TensorFlow version: {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    print(f"     TensorFlow GPUs available: {len(gpus)}")
except Exception as e:
    print(f"[FAIL] TensorFlow error: {e}")

# 5. Check PyTorch
try:
    import torch
    print(f"[OK] PyTorch version: {torch.__version__}")
    print(f"     PyTorch CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"[FAIL] PyTorch error: {e}")

print("=" * 50)
print("If all 5 show [OK], your environment is ready to run your tasks!")

