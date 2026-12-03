"""Cold SPD direct control. Include format conversion and ordering in setup time."""
import numpy as np
from cvxopt import cholmod, matrix, spmatrix
from scipy.sparse import tril


class SparseCholesky:
    backend = 'CVXOPT CHOLMOD'

    def __init__(self, operator):
        if operator.shape[0] != operator.shape[1] or operator.dtype != np.float64:
            raise ValueError('Expected a square FP64 operator')
        # The FV assembly is independently verified symmetric. CHOLMOD reads L only.
        lower = tril(operator, format='coo')
        sparse = spmatrix(matrix(lower.data), matrix(lower.row, tc='i'),
                          matrix(lower.col, tc='i'), operator.shape)
        self.factor = cholmod.symbolic(sparse, uplo='L')
        cholmod.numeric(sparse, self.factor, uplo='L')

    def solve(self, rhs):
        vector = matrix(np.asarray(rhs, dtype=np.float64))
        cholmod.solve(self.factor, vector)
        return np.asarray(vector).reshape(-1)


def factor_spd(operator):
    return SparseCholesky(operator)
