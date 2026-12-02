from lib_math import *
# The jacobi algorythm only works for symetric matrices
# This is fine for SVD as its only used for symmetric matrices (A^TxA and AxA^T)
#
# Based on https://en.wikipedia.org/wiki/Jacobi_eigenvalue_algorithm

# slop
def jacobi_maxind(working_matrix, row_index, matrix_size):
    # ! index of largest off-diagonal element in row k
    # fix (note 6): last row has no off-diagonal entries to the right
    if row_index == matrix_size - 1:
       return row_index
   
    best_column_index = row_index + 1
    for candidate_column_index in range(row_index + 2, matrix_size):
       if abs(working_matrix[row_index][candidate_column_index]) > abs(working_matrix[row_index][best_column_index]):
          best_column_index = candidate_column_index
          
    return best_column_index

# slop
#def jacobi_update(eigenvalues, changed_flags, k_index, t_value):
#    # ! update ek and its status
#    old_eigenvalue = eigenvalues[k_index]
#    eigenvalues[k_index] = old_eigenvalue + t_value
#    if changed_flags[k_index] and old_eigenvalue == eigenvalues[k_index]:
#       changed_flags[k_index] = False
#       return -1
#   
#    elif (not changed_flags[k_index]) and old_eigenvalue != eigenvalues[k_index]:
#       changed_flags[k_index] = True
#       return +1
#   
#    return 0

def jacobi_update(eigenvalues, changed_flags, k_index, t_value):
    old_eigenvalue = eigenvalues[k_index]
    eigenvalues[k_index] = old_eigenvalue + t_value
    unchanged = abs(t_value) < 1e-15 * max(1.0, abs(old_eigenvalue))
    if changed_flags[k_index] and unchanged:
        changed_flags[k_index] = False
        return -1
    elif (not changed_flags[k_index]) and (not unchanged):
        changed_flags[k_index] = True
        return +1
    return 0


# slop
def jacobi_rotate(working_matrix, k_index, l_index, i_index, j_index,
                  cosine_value, sine_value):
    # ! perform rotation of Sij, Skl
    # [ Skl ]   [ c  -s ] [ Skl ]
    # [ Sij ] = [ s   c ] [ Sij ]
    # NOTE: this updates ONLY the two cells (Skl, Sij). The three rotate loops
    # in jacobi() already cover every upper-triangle cell exactly once, so
    # mirroring here would double-write those cells. Do NOT mirror.
    old_kl_value = working_matrix[k_index][l_index]
    old_ij_value = working_matrix[i_index][j_index]
    working_matrix[k_index][l_index] = cosine_value * old_kl_value - sine_value * old_ij_value
    working_matrix[i_index][j_index] = sine_value * old_kl_value + cosine_value * old_ij_value

# slop
def jacobi_restore_symmetric(matrix):
    # for k := 1 to n-1 do ! restore matrix S
    #     for l := k+1 to n do
    #         Skl := Slk
    matrix_size = len(matrix)
    for k_index in range(matrix_size - 1):
       for l_index in range(k_index + 1, matrix_size):
          matrix[k_index][l_index] = matrix[l_index][k_index]
          
    return matrix

# slop
def jacobi_sort_descending(eigenvalues, eigenvectors):
   # for k := 1 to n-1 do
   #     m := k
   #     for l := k+1 to n do
   #         if el > em then
   #             m := l
   #     if k != m then
   #         swap em, ek
   #         swap Em, Ek
   matrix_size = len(eigenvalues)
   for k_index in range(matrix_size - 1):
      best_index = k_index
      for l_index in range(k_index + 1, matrix_size):
         if eigenvalues[l_index] > eigenvalues[best_index]:
            best_index = l_index
      
      if k_index != best_index:
         eigenvalues[k_index], eigenvalues[best_index] = eigenvalues[best_index], eigenvalues[k_index]
         # swap columns k and m of E (swap Em, Ek)
         for row_index in range(matrix_size):
            eigenvectors[row_index][k_index], eigenvectors[row_index][best_index] = eigenvectors[row_index][best_index], eigenvectors[row_index][k_index]
            
   return eigenvalues, eigenvectors

# slop
def jacobi(S):
   matrix_size = len(S)
   working_matrix = [row[:] for row in S]
   eigenvalues = [0.0] * matrix_size
   eigenvectors = [[1.0 if i == j else 0.0 for j in range(matrix_size)] for i in range(matrix_size)]
   largest_offdiagonal_indices = [0] * matrix_size
   changed_flags = [True] * matrix_size
   changed_count = matrix_size

   # ! init e, E, and arrays ind, changed
   # E := I; state := n
   for k_index in range(matrix_size):
      largest_offdiagonal_indices[k_index] = jacobi_maxind(working_matrix, k_index, matrix_size)
      eigenvalues[k_index] = working_matrix[k_index][k_index]
      changed_flags[k_index] = True

   jacobi_iteration = 0

   # Scale-aware early stop: for image compression, off-diagonals below
   # 1e-4 × the original diagonal scale contribute nothing visible.
   initial_scale = max(abs(working_matrix[i][i]) for i in range(matrix_size))
   stop_threshold = 1e-4 * max(initial_scale, 1.0)
   while changed_count != 0:
   #while changed_count != 0:
      # ! next rotation
      # m := 1  ! find index (k,l) of pivot p
      best_row_index = 0
      for k_index in range(1, matrix_size - 1):
         if abs(working_matrix[k_index][largest_offdiagonal_indices[k_index]]) > abs(working_matrix[best_row_index][largest_offdiagonal_indices[best_row_index]]):
            best_row_index = k_index

      pivot_row_index = best_row_index
      pivot_column_index = largest_offdiagonal_indices[best_row_index]
      pivot_value = working_matrix[pivot_row_index][pivot_column_index]
      
      # hard stop when nothing off-diagonal matters anymore
      # TODO: this should be optional?
      #       changes run time about x4 on a 100x100 img
      largest_now = abs(pivot_value)
      if largest_now < stop_threshold:
         print(f"jacobi: converged by threshold at iter={jacobi_iteration}, "
               f"largest={largest_now:.3e} < {stop_threshold:.3e}")
         changed_count = 0
         break

      jacobi_iteration += 1
      if jacobi_iteration % 50 == 0:
         largest_offdiag = max(
            abs(working_matrix[i][j])
            for i in range(matrix_size)
            for j in range(i + 1, matrix_size)
         )
         print(f"jacobi: iter={jacobi_iteration} "
               f"pivot={abs(pivot_value):.3e} "
               f"largest_offdiag={largest_offdiag:.3e} "
               f"state={changed_count}")

      # fix (note 6): diagonal matrix / independent subspace -> terminate
      if pivot_value == 0.0:
         changed_count = 0
         break

      # safety cap; 100x100 needs ~10000-50000, not 500.
      if jacobi_iteration > 50000:
         print(f"jacobi: ABORT at {jacobi_iteration} iterations, state={changed_count}")
         break

      # ! calculate c = cos phi, s = sin phi
      # half_difference MUST read `eigenvalues` (the running approximation
      # updated by jacobi_update), NOT the matrix diagonal.
      half_difference = (eigenvalues[pivot_column_index] - eigenvalues[pivot_row_index]) / 2.0
      distance_value = abs(half_difference) + sqrt(pivot_value * pivot_value + half_difference * half_difference)
      radius_value = sqrt(pivot_value * pivot_value + distance_value * distance_value)
      cosine_value = distance_value / radius_value
      sine_value = pivot_value / radius_value
      # BUG FIX: tangent_value is the EIGENVALUE correction, and per the
      # Wikipedia pseudocode `t := p²/d`, not p/d. The squared form is what
      # makes eigenvalues actually move to track the true diagonal. With p/d
      # the correction is ~1 (vs. diagonal ~1e6), eigenvalues never change,
      # changed_flags never flip, state stays frozen, and half_difference
      # stays ~0 so every rotation is a non-optimal 45°.
      tangent_value = (pivot_value * pivot_value) / distance_value
      if half_difference < 0:
         sine_value = -sine_value
         tangent_value = -tangent_value

      working_matrix[pivot_row_index][pivot_column_index] = 0.0
      changed_count += jacobi_update(eigenvalues, changed_flags, pivot_row_index, -tangent_value)
      changed_count += jacobi_update(eigenvalues, changed_flags, pivot_column_index, tangent_value)

      # ! rotate rows and columns k and l
      for i_index in range(0, pivot_row_index):
         jacobi_rotate(working_matrix, i_index, pivot_row_index, i_index, pivot_column_index, cosine_value, sine_value)

      for i_index in range(pivot_row_index + 1, pivot_column_index):
          jacobi_rotate(working_matrix, pivot_row_index, i_index, i_index, pivot_column_index, cosine_value, sine_value)

      for i_index in range(pivot_column_index + 1, matrix_size):
            jacobi_rotate(working_matrix, pivot_row_index, i_index, pivot_column_index, i_index, cosine_value, sine_value)

      # ! rotate eigenvectors
      for i_index in range(matrix_size):
          # [ Eik ]   [ c  -s ] [ Eik ]
          # [ Eil ] = [ s   c ] [ Eil ]
          old_eigenvector_k_value = eigenvectors[i_index][pivot_row_index]
          old_eigenvector_l_value = eigenvectors[i_index][pivot_column_index]
          eigenvectors[i_index][pivot_row_index] = cosine_value * old_eigenvector_k_value - sine_value * old_eigenvector_l_value
          eigenvectors[i_index][pivot_column_index] = sine_value * old_eigenvector_k_value + cosine_value * old_eigenvector_l_value

      # ! update all potentially changed indi
      for i_index in range(matrix_size):
         largest_offdiagonal_indices[i_index] = jacobi_maxind(working_matrix, i_index, matrix_size)

   print(f"jacobi: finished after {jacobi_iteration} iterations, state={changed_count}")

   return eigenvalues, eigenvectors
 
# slop
def jacobi_check(A, eigenvalues, eigenvectors, verbose=True):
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





