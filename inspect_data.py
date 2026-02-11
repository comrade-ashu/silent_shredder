
import numpy as np

try:
    data = np.load('shredded_level_1.npy')
    print(f"File loaded successfully.")
    print(f"Shape: {data.shape}")
    print(f"Dtype: {data.dtype}")
except Exception as e:
    print(f"Error loading file: {e}")
