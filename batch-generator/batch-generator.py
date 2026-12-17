import numpy as np


def batch_generator(
    X: list, y: list, batch_size: int, seed: int = 42, drop_last: bool = False
):
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    n_samples = X_arr.shape[0]

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    X_shuffled = X_arr[indices]
    y_shuffled = y_arr[indices]

    for start in range(0, n_samples, batch_size):
        end = start + batch_size
        if drop_last and end > n_samples:
            break
        yield X_shuffled[start:end], y_shuffled[start:end]
