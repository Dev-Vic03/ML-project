import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import tensorflow as tf
import torch

print("==================================================")
print("TASK 3: NUMPY, TENSORFLOW, KERAS & PYTORCH")
print("==================================================\n")

# -----------------------------------------------------------------------------
# QUESTION 1: Generate arrays uniformly distributed between 0 and 1
# (a) Vector of length 50
# (b) 2D array of shape (5, 4)
# -----------------------------------------------------------------------------
print("--- QUESTION 1 ---")

# (a) Vector of length 50
np_vec50 = np.random.uniform(0, 1, 50)
tf_vec50 = tf.random.uniform(shape=[50], minval=0, maxval=1)
pt_vec50 = torch.rand(50)

# (b) 2D array of shape 5x4
np_arr5x4 = np.random.uniform(0, 1, (5, 4))
tf_arr5x4 = tf.random.uniform(shape=[5, 4], minval=0, maxval=1)
pt_arr5x4 = torch.rand(5, 4)

print("NumPy 5x4 Array:\n", np_arr5x4)
print("\nTensorFlow 5x4 Tensor:\n", tf_arr5x4)
print("\nPyTorch 5x4 Tensor:\n", pt_arr5x4)


# -----------------------------------------------------------------------------
# QUESTION 2: Split the 2D array (5x4) into three arrays:
# - First 2 rows
# - Next 2 rows
# - Remaining 1 row
# -----------------------------------------------------------------------------
print("\n--- QUESTION 2 ---")

# NumPy
np_q2_part1 = np_arr5x4[:2, :]
np_q2_part2 = np_arr5x4[2:4, :]
np_q2_part3 = np_arr5x4[4:, :]

# TensorFlow
tf_q2_part1 = tf_arr5x4[:2, :]
tf_q2_part2 = tf_arr5x4[2:4, :]
tf_q2_part3 = tf_arr5x4[4:, :]

# PyTorch
pt_q2_part1 = pt_arr5x4[:2, :]
pt_q2_part2 = pt_arr5x4[2:4, :]
pt_q2_part3 = pt_arr5x4[4:, :]

print(f"NumPy splits shapes: {np_q2_part1.shape}, {np_q2_part2.shape}, {np_q2_part3.shape}")
print(f"TensorFlow splits shapes: {tf_q2_part1.shape}, {tf_q2_part2.shape}, {tf_q2_part3.shape}")
print(f"PyTorch splits shapes: {pt_q2_part1.shape}, {pt_q2_part2.shape}, {pt_q2_part3.shape}")


# -----------------------------------------------------------------------------
# QUESTION 3: Split the vector of length 50 into three arrays:
# - First 15 elements
# - Next 20 elements
# - Remaining 15 elements
# -----------------------------------------------------------------------------
print("\n--- QUESTION 3 ---")

# NumPy
np_q3_part1 = np_vec50[:15]
np_q3_part2 = np_vec50[15:35]
np_q3_part3 = np_vec50[35:]

# TensorFlow
tf_q3_part1 = tf_vec50[:15]
tf_q3_part2 = tf_vec50[15:35]
tf_q3_part3 = tf_vec50[35:]

# PyTorch
pt_q3_part1 = pt_vec50[:15]
pt_q3_part2 = pt_vec50[15:35]
pt_q3_part3 = pt_vec50[35:]

print(f"NumPy vector split lengths: {len(np_q3_part1)}, {len(np_q3_part2)}, {len(np_q3_part3)}")
print(f"TensorFlow vector split lengths: {tf_q3_part1.shape[0]}, {tf_q3_part2.shape[0]}, {tf_q3_part3.shape[0]}")
print(f"PyTorch vector split lengths: {len(pt_q3_part1)}, {len(pt_q3_part2)}, {len(pt_q3_part3)}")


# -----------------------------------------------------------------------------
# QUESTION 4: Create a 4x5 array/tensor using three methods
# (a) Manual method
# (b) Randomly generated values between 0 and 1
# (c) Array of ones
# -----------------------------------------------------------------------------
print("\n--- QUESTION 4 ---")

# (a) Manual method
np_4a = np.array([[1, 2, 3, 4, 5],
                  [6, 7, 8, 9, 10],
                  [11, 12, 13, 14, 15],
                  [16, 17, 18, 19, 20]])

tf_4a = tf.constant([[1, 2, 3, 4, 5],
                     [6, 7, 8, 9, 10],
                     [11, 12, 13, 14, 15],
                     [16, 17, 18, 19, 20]])

pt_4a = torch.tensor([[1, 2, 3, 4, 5],
                      [6, 7, 8, 9, 10],
                      [11, 12, 13, 14, 15],
                      [16, 17, 18, 19, 20]])

# (b) Random values between 0 and 1
np_4b = np.random.uniform(0, 1, (4, 5))
tf_4b = tf.random.uniform(shape=[4, 5], minval=0, maxval=1)
pt_4b = torch.rand(4, 5)

# (c) Array of ones
np_4c = np.ones((4, 5))
tf_4c = tf.ones((4, 5))
pt_4c = torch.ones(4, 5)

print("Manual Array (NumPy):\n", np_4a)
print("\nRandom 4x5 (TensorFlow):\n", tf_4b)
print("\nOnes 4x5 (PyTorch):\n", pt_4c)

print("\nTask 3 execution complete!")