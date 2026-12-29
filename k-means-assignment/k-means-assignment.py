import numpy as np


def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    array_p = np.asarray(points, dtype=float)    
    array_c = np.asarray(centroids, dtype=float)

    #broadcasting to ensure matrix math works
    diff = array_p[:, None, :] - array_c[None, :, :]

    sq_distances = np.square(diff).sum(axis=-1)

    assignments = np.argmin(sq_distances, axis=1)

    return assignments.tolist()
