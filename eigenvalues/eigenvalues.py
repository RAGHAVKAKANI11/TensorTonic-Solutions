import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    A=np.asarray(matrix,dtype=float)
    eigen_values=np.linalg.eigvals(A)
    return np.sort(eigen_values)