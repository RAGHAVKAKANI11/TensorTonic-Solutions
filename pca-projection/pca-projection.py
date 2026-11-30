import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    # Write code here
    x=np.asarray(X,dtype=float)
    x_mean=np.mean(x,axis=0)
    N=len(x)
    x_c=x-x_mean
    cov=x_c.T @ x_c /(N-1)
    eigen_values, eigen_vectors = np.linalg.eigh(cov)
    z=np.argsort(eigen_values)[::-1]
    eigen_vectors = eigen_vectors[:,z]
    top_comments=eigen_vectors[: ,:k]
    projected = x_c @ top_comments
    return projected.tolist()