import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    # Write code here
    x=np.asarray(X,dtype=float)
    x_mean=np.mean(x,axis=axis, keepdims=True)
    N=len(x)
    variance= (np.sum ((x-x_mean)**2,axis=axis,keepdims=True) )/N
    standard_deviation=np.maximum(np.sqrt(variance),eps)
    z=(x-x_mean)/standard_deviation
    return z