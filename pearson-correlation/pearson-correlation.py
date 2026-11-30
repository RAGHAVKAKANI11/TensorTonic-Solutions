import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    x=np.asarray(X,dtype=float)
    N=len(x)
    x_mean=np.mean(x,axis=0)
    x_c=x-x_mean
    cov=(x_c .T @ x_c )/(N-1)
    variance = np.sum (x_c**2,axis=0)/(N-1)
    standard_deviation=np.sqrt(variance)
    denominator=np.outer(standard_deviation,standard_deviation)
    correlation = cov/denominator 
    return correlation