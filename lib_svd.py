# `import *` may cause issues later
from lib_matrix import * 
#from lib_random import *
from lib_jacobi import *
from lib_math import *

# slop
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
 
# slop
def svd(matrix):
    # A^T * A = "ATA"
    ata = matrix_multiply(matrix_transpose(matrix), matrix)
    # eigenvalues = e
    # eigenvectors = E
    eigenvalues, eigenvectors = jacobi(ata)
    # ! Note 3: The eigenvalues are not necessarily in descending order.
    # ! This can be achieved by a simple sorting algorithm.
    # ! We sort both the eigenvalues and the corresponding columns of eigenvectors together.
    matrix_size = len(eigenvalues)
    for k in range(matrix_size - 1):
        max_index = k
        for l in range(k + 1, matrix_size):
            if eigenvalues[l] > eigenvalues[max_index]:
                max_index = l
        
        if k != max_index:
            # Swap eigenvalues
            eigenvalues[k], eigenvalues[max_index] = eigenvalues[max_index], eigenvalues[k]
            
            # Swap columns k and max_index of the eigenvector matrix
            for row_index in range(matrix_size):
                eigenvectors[row_index][k], eigenvectors[row_index][max_index] = \
                    eigenvectors[row_index][max_index], eigenvectors[row_index][k]

    # Calculate singular values (square root of the sorted eigenvalues)
    singular_values = [sqrt_safe(v) for v in eigenvalues]
    # V is the sorted eigenvectors matrix
    V = eigenvectors
    # Vt is the transpose of V
    Vt = matrix_transpose(V)
    # U is built from matrix * V / singular_values
    U = svd_build_left_vectors(matrix, V, singular_values)
    return U, singular_values, Vt




# slop
def svd_approx(U, singular_values, Vt, keep):
    keep = min(keep, len(singular_values))
    U_kept = [row[:keep] for row in U]                    # first keep columns
    S_kept = singular_values[:keep]                       # first keep values
    Vt_kept = Vt[:keep]                                   # first keep rows
    return matrix_multiply(matrix_multiply(U_kept, matrix_diagonal(S_kept)), Vt_kept)


# Channel count is used for bmp image compression, 3 for RGB.
# Compression is measured as number of values and not size in bytes.
# slop
def svd_report_compression(rows, cols, keep, channel_count=3):
    # SVD compresses each channel to keep * (rows + cols + 1) stored entries:
    #   U_kept  -> rows * keep
    #   S_kept  -> keep
    #   Vt_kept -> keep * cols
    # The values of the image do NOT affect this count — only the shape does.
    effective_keep = min(keep, rows, cols)
    if effective_keep != keep:
        print(f"note: keep={keep} clamped to {effective_keep} "
              f"(max singular values for {rows}x{cols})")

    original_per_channel   = rows * cols
    compressed_per_channel = effective_keep * (rows + cols + 1)

    original_total   = channel_count * original_per_channel
    compressed_total = channel_count * compressed_per_channel

    print(f"--- compression report (rows={rows}, cols={cols}, "
          f"channels={channel_count}, keep={effective_keep}) ---")
    print(f"per channel:  original={original_per_channel:>10d}  "
          f"compressed={compressed_per_channel:>10d}  "
          f"ratio={original_per_channel / compressed_per_channel:6.2f}x")
    print(f"all channels: original={original_total:>10d}  "
          f"compressed={compressed_total:>10d}  "
          f"ratio={original_total / compressed_total:6.2f}x")
    if compressed_total >= original_total:
        print("  WARNING: keep is too large — no compression benefit")
