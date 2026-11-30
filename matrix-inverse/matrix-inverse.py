import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    # Write code here
    A=np.asarray(A,dtype=float)
    n=A.shape[0]
    I=np.eye(n)
    aug=np.hstack((A,I))
    for i in range(n):
        pivot = i + np.argmax(np.abs(aug[i:,i]))
        if np.isclose(aug[pivot,i],0):
            return None
        aug[[i,pivot]]=aug[[pivot ,i]]
        aug[i]=aug[i]/aug[i,i]
        for j in range(n):
            if i !=j:
                aug[j]=aug[j]-aug[i]*aug[j,i]
    return aug[:,n:]