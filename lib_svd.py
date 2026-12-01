# `import *` may cause issues later
from lib_matrix import * 
from lib_random import *
from lib_jacobi import *
from lib_math import *

def svd_build_left_vectors(matrix, V, singular_values, tolerance=1e-12):
    rows = len(matrix)
    cols = len(matrix[0])
    count = len(singular_values)
    U = [[0.0] * count for _ in range(rows)]

    for j in range(count):
        if singular_values[j] > tolerance:
            column = [V[row][j] for row in range(cols)]
            product = matrix_matvec(matrix, column)
            for i in range(rows):
                U[i][j] = product[i] / singular_values[j]
            # renormalize — rounding leaves it slightly off unit length
            length = sum(U[i][j] * U[i][j] for i in range(rows)) ** 0.5
            if length > 0:
                for i in range(rows):
                    U[i][j] /= length
        else:
            # zero singular value: this column is arbitrary;
            # fill with a unit vector orthogonal to the ones already placed
            for i in range(rows):
                U[i][j] = 1.0 if i == 0 else 0.0
            for previous in range(j):
                dot = sum(U[i][previous] * U[i][j] for i in range(rows))
                for i in range(rows):
                    U[i][j] -= dot * U[i][previous]
            length = sum(U[i][j] * U[i][j] for i in range(rows)) ** 0.5
            if length > 0:
                for i in range(rows):
                    U[i][j] = U[i][j] / length
    return U
 
 
def svd(matrix):
   ata = matrix_multiply(matrix_transpose(matrix), matrix)
   eigenvalues, eigenvectors = jacobi(ata)
   eigenvalues, eigenvectors = jacobi_sort_descending(eigenvalues, eigenvectors)
   singular_values = [sqrt_safe(v) for v in eigenvalues]
   V = eigenvectors
   Vt = matrix_transpose(V)
   U = svd_build_left_vectors(matrix, V, singular_values)   # matvec + divide, zero-safe
   return U, singular_values, Vt
