import numpy as np


def one_hot(y: list, num_classes: int | None = None) -> np.ndarray:
  

    labels = np.asarray(y, dtype=int)
    if labels.ndim != 1:
        raise ValueError(f"Expected 1D labels array, got shape {labels.shape}")

    if labels.size == 0:
        k = 0 if num_classes is None else num_classes
        return np.zeros((0, k), dtype=np.float32)

    if np.any(labels < 0):
        raise ValueError("Class labels must be non-negative integers.")

    inferred_k = int(np.max(labels)) + 1
    if num_classes is None:
        k = inferred_k
    else:
        if num_classes < inferred_k:
            raise ValueError(
                f"num_classes ({num_classes}) must be greater than or equal to "
                f"max(y) + 1 ({inferred_k})."
            )
        k = num_classes

    encoded = np.zeros((labels.shape[0], k), dtype=np.float32)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded
