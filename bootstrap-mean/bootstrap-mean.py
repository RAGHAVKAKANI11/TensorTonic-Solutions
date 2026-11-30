import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000,
                   ci: float = 0.95, seed: int = 0) -> dict:

    x = np.asarray(x, dtype=float)
    n = len(x)

    rng = np.random.default_rng(seed)

    # Generate bootstrap indices
    indices = rng.integers(
        0, n,
        size=(n_bootstrap, n)
    )

    # Generate bootstrap samples
    samples = x[indices]

    # Calculate mean of every bootstrap sample
    means = np.mean(samples, axis=1)

    # Calculate bootstrap mean
    boot_mean = np.mean(means)

    # Calculate confidence interval
    alpha = (1 - ci) / 2

    lower = np.quantile(means, alpha)
    upper = np.quantile(means, 1 - alpha)

    return {
        "bootstrap_mean": float(boot_mean),
        "lower": float(lower),
        "upper": float(upper)
    }