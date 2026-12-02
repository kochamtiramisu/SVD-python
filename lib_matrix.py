


# "Norm" is not "Normalize"
# Returns a single value
# non-slop
def matrix_norm(matrix):
   sum = 0
   for row in matrix:
      for value in row:
         sum += value ** 2
   return sum ** 0.5
   
   
   
# slop
def matrix_multiply(M1,M2):
    if not M1 or not M2:
       raise ValueError("both matrices must be non-empty")
    if not M1[0] or not M2[0]:
       raise ValueError("matrices must have at least one column")
    
    rows_M1 = len(M1)
    shared = len(M1[0])
    cols_M2 = len(M2[0])
    
    # every row of M1 must have exactly `shared` entries:
    for row_index, row in enumerate(M1): 
        if len(row) != shared:
            raise ValueError(f"M1 row {row_index} has {len(row)} entries, expected {shared}")
    # every row of M2 must have exactly `cols_M2` entries:
    for row_index, row in enumerate(M2):
        if len(row) != cols_M2:
            raise ValueError(f"M2 row {row_index} has {len(row)} entries, expected {cols_M2}")
    # the shared dimension must actually match:
    if len(M2) != shared:
        raise ValueError(f"cannot multiply: M1 has {shared} columns but M2 has {len(M2)} rows")
     
    result = matrix_of_zeros(rows_M1,cols_M2) # Placeholder
    for row in range(rows_M1):
        for col in range(cols_M2):
            for step in range(shared):
                result[row][col] += M1[row][step] * M2[step][col]
    return result
 
 
# For creating placeholder matrices.
# non-slop
def matrix_of_zeros(n_rows,n_cols):
   result = []
   for i in range(n_rows):
      row = []
      for j in range(n_cols):
         row.append(0)
      result.append(row)
   return result
   
# slop
def matrix_transpose(matrix):
    row_count = len(matrix)
    col_count = len(matrix[0])
#    transposed = matrix_of_zeros(row_count,col_count)
    transposed = [[0] * row_count for _ in range(col_count)]
    for row in range(row_count):
        for col in range(col_count):
            transposed[col][row] = matrix[row][col]
    return transposed
 
# slop
def matrix_determinant(matrix):
    size = len(matrix)
    if size == 1:
        return matrix[0][0]
    if size == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    total = 0
    for col in range(size):
        minor = [row[:col] + row[col + 1:] for row in matrix[1:]]
        sign = 1 if col % 2 == 0 else -1
        total += sign * matrix[0][col] * determinant(minor)
    return total

# non-slop
def matrix_dot_multiplication(M1,M2):
   if len(M1) != len(M2) or len(M1[0]) != len(M2[0]):
      raise ValueError("matrix dimensions do not match")
   if len(M1) == 0 or len(M1[0]) == 0:
      raise ValueError("invalid matrix dimensions")
   rows = len(M1)
   cols = len(M1[0])
   result = matrix_of_zeros(rows,cols)
   for i in range(rows):
      for j in range(cols):
         result[i][j] = M1[i][j]*M2[i][j]
   return result
         

# pl.wikipedia.org/wiki/Dopelnienie_algebraiczne
# pl.wikipedia.org/wiki/Macierz_odwrotna
# slop
def matrix_inverse(matrix):
    size = len(matrix)
    if any(len(row) != size for row in matrix):
        raise ValueError("matrix must be square")
    det = matrix_determinant(matrix)
    if det == 0:
        raise ValueError("matrix is not invertible")
    cofactors = [[0] * size for _ in range(size)]
    for row in range(size):
        for col in range(size):
            minor = [r[:col] + r[col + 1:] for i, r in enumerate(matrix) if i != row]
            sign = 1 if (row + col) % 2 == 0 else -1
            cofactors[row][col] = sign * matrix_determinant(minor)
    inverse = [[cofactors[col][row] / det for col in range(size)] for row in range(size)]
    return inverse

# non-slop
def matrix_dot_division(M1,divisor):
   if divisor == 0:
      raise ValueError("cannot divide by 0")
   rows = len(M1)
   cols = len(M1[0])
   result = matrix_of_zeros(rows,cols)
   if rows == 0 or cols == 0:
      raise ValueError("matrix must be non-empty")
   for row in range(rows):
      for column in range(cols):
         result[row][column] = M1[row][column]/divisor
   return result

# slop
def matrix_normalize(matrix):
    values = [entry for row in matrix for entry in row] # Unfold the matrix
    largest = max(values)
    return matrix_dot_division(matrix,largest)
 
 

# aka `eye` aka `unit` aka `identity`
# non-slop
def matrix_identity(size):
   M = matrix_of_zeros(size,size)
   for i in range(size):
      M[i][i] = 1;
   return M;
 
# non-slop
def matrix_diagonal(values):
    size = len(values)
    result = matrix_of_zeros(size,size)
    for i in range(size):
        result[i][i] = values[i]
    return result


# Multiplies each matrix row by the same vector
# For each column there is only 1 multiplier
# slop
def matrix_matvec(matrix, vector):
    if not matrix or not vector:
        raise ValueError("matrix and vector must be non-empty")
    
    rows = len(matrix)
    cols = len(matrix[0])
    if cols != len(vector):
        raise ValueError(f"cannot multiply: matrix has {cols} columns but vector has {len(vector)} entries")
    
    for row_index, row in enumerate(matrix):
        if len(row) != cols:
            raise ValueError(f"matrix row {row_index} has {len(row)} entries, expected {cols}")

    return [sum(row[j] * vector[j] for j in range(cols)) for row in matrix]


 
 
 
 
 
