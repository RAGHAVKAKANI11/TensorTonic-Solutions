import numpy as np

def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """

    x = np.asarray(categories)
    y = np.asarray(targets, dtype=float)

    output = np.zeros(len(x))

    for category in np.unique(x):

        mask = x == category

        category_mean = np.mean(y[mask])

        output[mask] = category_mean

    return output.tolist()