from lib_jacobi import *
from lib_matrix import * 
from lib_math import *



# slop
# 'left vectors' correspond to the rotation of the initial vectors, their length is equal to 1
def svd_build_left_vectors(matrix:list[list[float]], V:list[list[float]], singular_values:list[float], tolerance:float=1e-12) -> list[list[float]]:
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
 
 
# A = U*SV*VT
# U - rotates the results?
# SV (singular values / sigma) - stretches each coordinate?
# VT - rotates the coordinates?
#
# 'eigenvalue decomposition' / 'diagonalizacja macierzy' - przedstawienie macierzy A w postaci diagonalnej A=PDP^-1
#
# slop
def svd(matrix:list[list[float]]) -> tuple[list[list[float]],list[float],list[list[float]]]:
    m = len(matrix)      # rows (e.g. 20)
    n = len(matrix[0])   # cols (e.g. 784)

    if m <= n:
        # NOTE: when m <= n, A^T * A would be n x n (huge, e.g. 784x784).
        # AA^T is m x m (small, e.g. 20x20) and its eigen-decomposition
        # gives U directly. Vt is then derived from U, S, A.
        # --- Use AA^T (m x m, small) ---
        print(f"svd: computing A A^T ({m}x{m}, instead of {n}x{n})...")
        # A * A^T = "AAT"
        aat = matrix_multiply(matrix, matrix_transpose(matrix))

        print(f"svd: jacobi decomposition ({m}x{m})...")
        # eigenvalues = e
        # eigenvectors = E
        eigenvalues, eigenvectors = jacobi(aat)

        print("svd: sorting eigenvalues descending...")
        # ! Note 3: The eigenvalues are not necessarily in descending order.
        # ! This can be achieved by a simple sorting algorithm.
        # ! We sort both the eigenvalues and the corresponding columns of eigenvectors together.
        for k in range(m - 1):
            max_index = k
            for l in range(k + 1, m):
                if eigenvalues[l] > eigenvalues[max_index]:
                    max_index = l
            if k != max_index:
                # Swap eigenvalues
                eigenvalues[k], eigenvalues[max_index] = eigenvalues[max_index], eigenvalues[k]
                # Swap columns k and max_index of the eigenvector matrix
                for row_index in range(m):
                    eigenvectors[row_index][k], eigenvectors[row_index][max_index] = \
                        eigenvectors[row_index][max_index], eigenvectors[row_index][k]

        print("svd: computing singular values...")
        # Calculate singular values (square root of the sorted eigenvalues)
        singular_values = [sqrt_safe(v) for v in eigenvalues]
        # In this branch, U is directly the sorted eigenvectors matrix.
        # (For the A^T A branch below, that role is taken by V instead.)
        U = eigenvectors  # m x m, columns are left singular vectors

        print(f"svd: deriving Vt ({m}x{n}) from U^T A / S...")
        # Vt is derived: Vt = diag(S)^-1 * U^T * A
        ut_a = matrix_multiply(matrix_transpose(U), matrix)  # m x n
        Vt = []
        for i in range(m):
            if singular_values[i] > 1e-12:
                Vt.append([ut_a[i][j] / singular_values[i] for j in range(n)])
            else:
                Vt.append([0.0] * n)  # zero singular value → row unused

        print("svd: done.")
        return U, singular_values, Vt

    else:
        # --- Use A^T A (n x n, small) — original code ---
        print(f"svd: computing A^T A ({n}x{n})...")
        # A^T * A = "ATA"
        ata = matrix_multiply(matrix_transpose(matrix), matrix)

        print(f"svd: jacobi decomposition ({n}x{n})...")
        # eigenvalues = e
        # eigenvectors = E
        eigenvalues, eigenvectors = jacobi(ata)

        print("svd: sorting eigenvalues descending...")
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

        print("svd: computing singular values...")
        # Calculate singular values (square root of the sorted eigenvalues)
        singular_values = [sqrt_safe(v) for v in eigenvalues]
        # V is the sorted eigenvectors matrix
        V = eigenvectors
        # Vt is the transpose of V
        Vt = matrix_transpose(V)

        print(f"svd: building U ({m}x{n})...")
        # U is built from matrix * V / singular_values
        U = svd_build_left_vectors(matrix, V, singular_values)

        print("svd: done.")
        return U, singular_values, Vt



# slop
def svd_approx(U:list[list[float]], singular_values:list[float], Vt:list[list[float]], keep:int) -> list[list[float]]:
    keep = min(keep, len(singular_values))
    U_kept = [row[:keep] for row in U]                    # first keep columns
    S_kept = singular_values[:keep]                       # first keep values
    Vt_kept = Vt[:keep]                                   # first keep rows
    return matrix_multiply(matrix_multiply(U_kept, matrix_diagonal(S_kept)), Vt_kept)



# Channel count is used for bmp image compression, 3 for RGB.
# Compression is measured as number of values and not size in bytes.
# slop
def svd_report_compression(rows:int, cols:int, keep:int, channel_count:int=3) -> None:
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
