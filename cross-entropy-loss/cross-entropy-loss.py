import numpy as np


def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
   
    y = np.asarray(y_true)
    p = np.asarray(y_pred, dtype=float)

    n_samples = len(y)
    correct_probs = p[np.arange(n_samples), y]

    eps = 1e-15
    clipped_probs = np.clip(correct_probs, eps, 1.0)

    return float(-np.mean(np.log(clipped_probs)))
