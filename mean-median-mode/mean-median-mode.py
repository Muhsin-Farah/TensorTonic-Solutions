from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    array_x = np.asarray(x, dtype=float)
    mean_x = np.sum(array_x) / array_x.size
    median_x = np.median(array_x)
    counts = Counter(array_x.tolist())
    mode = min(counts, key=lambda k: (-counts[k], k))

    return {
        "mean": float(array_x.mean()),
        "median": float(np.median(array_x)),
        "mode": float(mode),
    }
    return array_x
    pass