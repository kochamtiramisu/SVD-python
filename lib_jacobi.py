from lib_math import *
from lib_matrix import *
# The jacobi algorythm only works for symetric matrices
# This is fine for SVD as its only used for symmetric matrices (A^TxA and AxA^T)
#
# Based on https://en.wikipedia.org/wiki/Jacobi_eigenvalue_algorithm



def jacobi(S:list[list[float]]) -> tuple[list[float],list[list[float]]]:
    # The dimension (size) of the square matrix
    n = len(S)
    # Default cap: ~3 sweeps worth of rotations, floored at 50000.
    # A "sweep" is n(n-1)/2 rotations; 3 sweeps is usually enough with
    # the pivot-based early exit firing first.
    max_iterations = max(50000, 3 * (n * (n - 1) // 2))
    print(f"jacobi: starting on {n}x{n} matrix...")

    # A working copy of the matrix so we don't destroy the original input
    A = []
    for row in S:
        A.append(row[:])

    # The array that will hold the eigenvalues
    e = []
    for i in range(n):
        e.append(A[i][i])

    # The matrix that will hold the eigenvectors (initialized as the identity matrix)
    E = matrix_identity(n)

    # Array holding the column index of the largest off-diagonal element for each row
    ind = [0] * n

    # Boolean array tracking whether each eigenvalue has changed recently
    changed = [True] * n

    # Integer tracking how many eigenvalues have changed recently
    state = n

    # Returns the index of the largest off-diagonal element in row k
    def maxind(k):
        if k == n - 1:
            return k
        m = k + 1
        for i in range(k + 2, n):
            if abs(A[k][i]) > abs(A[k][m]):
                m = i
        return m

    # Updates eigenvalue e[k] and returns the change in state (-1, 0, or 1)
    def update(k, t):
        old = e[k]
        e[k] = old + t
        # Scale-aware tolerance: if t is below ~8 digits of precision
        # relative to the eigenvalue, consider it "unchanged".
        # else pivot goes to 1e-300...
        tol = 1e-8 * max(1.0, abs(old))
        if changed[k] and abs(t) < tol:
            changed[k] = False
            return -1
        elif not changed[k] and abs(t) >= tol:
            changed[k] = True
            return 1
        return 0
        

    # Performs the rotation of A[i][j] and A[k][l] (only touches 2 cells)
    def rotate(k, l, i, j, c, s):
        a_kl = A[k][l]
        a_ij = A[i][j]
        A[k][l] = c * a_kl - s * a_ij
        A[i][j] = s * a_kl + c * a_ij

    # ! init e, E, and arrays ind, changed
    # E := I; state := n
    for k in range(n):
        ind[k] = maxind(k)
        e[k] = A[k][k]
        changed[k] = True

    # The loop counter for safety cap
    iteration = 0

    # Adaptive progress frequency: big matrices print rarely, small matrices
    # print almost nothing. Tuned so a 200x200 run yields ~10 progress lines
    # and a 784x784 run yields ~25.
    print_every = max(500, (n * n) // 50)

    # while state != 0 do ! next rotation
    while state != 0:
        # ! m := 1  ! find index (k,l) of pivot p
        m = 0
        for k in range(1, n - 1):
            if abs(A[k][ind[k]]) > abs(A[m][ind[m]]):
                m = k
        k = m
        l = ind[m]
        p = A[k][l]

        # fix (note 6): diagonal matrix / independent subspace -> terminate
        #if abs(p) < 1e-12 * max(1.0, abs(e[0])):
        #    break
        
        # fix: pivot may go up to 1e-320 and then get stopped by iteration limit.
        matrix_scale = max(abs(e[k]) for k in range(n)) or 1.0
        if abs(p) < 1e-8 * matrix_scale:
            print(f"jacobi: early exit at iter={iteration}, p={p:.3e}")
            break

        # safety
        iteration += 1
        if iteration > max_iterations:
            print(f"jacobi: ABORT at {iteration} iterations, state={state}, max={max_iterations}")
            break

        # Progress: state is how many eigenvalues are still unstable,
        # p is the current pivot (shrinking = converging)
        if iteration % print_every == 0:
            print(f"jacobi: iter={iteration} state={state} p={p:.3e}")

        # ! calculate c = cos phi, s = sin phi
        y = (e[l] - e[k]) / 2.0
        d = abs(y) + sqrt(p * p + y * y)
        r = sqrt(p * p + d * d)
        c = d / r
        s = p / r

        # BUG FIX: tangent_value is the EIGENVALUE correction.
        # Per the pseudocode, t := p²/d, NOT p/d.
        t = (p * p) / d

        if y < 0:
            s = -s
            t = -t

        A[k][l] = 0.0
        state += update(k, -t) + update(l, t)

        # ! rotate rows and columns k and l
        for i in range(0, k):
            rotate(i, k, i, l, c, s)
        for i in range(k + 1, l):
            rotate(k, i, i, l, c, s)
        for i in range(l + 1, n):
            rotate(k, i, l, i, c, s)

        # ! rotate eigenvectors
        for i in range(n):
            e_ik = E[i][k]
            e_il = E[i][l]
            E[i][k] = c * e_ik - s * e_il
            E[i][l] = s * e_ik + c * e_il

        # ! update all potentially changed ind_i
        # for i in range(n):
        #     ind[i] = maxind(i)
        # fix, faster: only rows k and l actually had their maxind entries disturbed
        ind[k] = maxind(k)
        ind[l] = maxind(l)

    print(f"jacobi: done at iter={iteration}, state={state}")
    return e, E
 
# slop
def jacobi_check(A: list[list[float]], eigenvalues: list[float], eigenvectors: list[list[float]], verbose: bool = True) -> bool:
    n = len(A)
    all_ok = True
    for col in range(n):
        eigenvalue = eigenvalues[col]
        eigenvector = [eigenvectors[row][col] for row in range(n)]
        Av = [sum(A[i][j] * eigenvector[j] for j in range(n)) for i in range(n)]
        lv = [eigenvalue * x for x in eigenvector]
        worst = max(abs(Av[i] - lv[i]) for i in range(n))
        if verbose:
            print(f"col={col}  lambda={eigenvalue:.6f}  worst_error={worst:.3e}")
            
        if worst >= 1e-9:
            all_ok = False
            
    return all_ok





