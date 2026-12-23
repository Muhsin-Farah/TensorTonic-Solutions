import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    arr = np.array(A)
    N, M = arr.shape
    

    output = np.empty((M, N), dtype=arr.dtype)
    
    for i in range(N):
        for j in range(M):
            output[j, i] = arr[i, j]
            
    return output