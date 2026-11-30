import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    # Write code here
    x=np.asarray(x,dtype=float)
    x_mean=np.mean(x)
    N=len(x)
    x_c=x-x_mean
    s=np.sqrt((np.sum(x_c**2))/(N-1))
    t=(x_mean-mu0)/(s/np.sqrt(N))
    return float(t)
    