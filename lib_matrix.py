


# "Norm" is not "Normalize"
# Returns a single value
# non-slop
def matrix_norm(matrix: list[list[float]]) -> float:
   sum = 0
   for row in matrix:
      for value in row:
         sum += value ** 2
   return sum ** 0.5
   
   
   
# non-slop
def matrix_multiply(M1: list[list[float]], M2: list[list[float]]) -> list[list[float]]:
   if not M1 or not M2:
      raise ValueError("both matrices must be non-empty")
   if not M1[0] or not M2[0]:
      raise ValueError("matrices must have at least one column")
    
   rows_M1 = len(M1)
   cols_M1 = len(M1[0])
   rows_M2 = len(M2)
   cols_M2 = len(M2[0])
               
   if rows_M2 != cols_M1:
      raise ValueError(f"M1 has {cols_M1} columns but M2 has {rows_M2} rows")
     
   # Transpose M2 once so each column is a row we can zip against
   # (22.45ns -> 19.22ns)
   M2_columns = list(zip(*M2))
   return [[sum(a * b for a, b in zip(row, col)) for col in M2_columns] for row in M1]

   #result = matrix_of_zeros(rows_M1,cols_M2) # Placeholder
   #for row in range(rows_M1):
   #   for col in range(cols_M2):
   #      for i in range(cols_M1):
   #         result[row][col] += M1[row][i] * M2[i][col]
   #return result
 
 
 
# Used for creating placeholder matrices to index into.
# non-slop
def matrix_of_zeros(n_rows:int, n_cols:int) -> list[list[int]]:
   result = []
   for i in range(n_rows):
      row = []
      for j in range(n_cols):
         row.append(0)
      result.append(row)
   return result

   
   
# non-slop
def matrix_transpose(matrix:list[list[float]]) -> list[list[float]]:
    # inversely assigned rows and cols:
    cols_t = len(matrix)
    rows_t = len(matrix[0])
    transposed = matrix_of_zeros(rows_t,cols_t)
    for row in range(rows_t):
        for col in range(cols_t):
            transposed[row][col] = matrix[col][row]
    return transposed
 
 
 
# slop
def matrix_determinant(M:list[list[float]]) -> float:
   rows = len(M)
   cols = len(M[0])
   if rows != cols or rows == 0 or cols == 0:
      raise ValueError("invalid dimensions for determinant") 
   
   # Simple cases
   if rows == 1:
      return M[0][0]
   if rows == 2:
      return M[0][0]*M[1][1] - M[0][1]*M[1][0]
  
   total = 0
   # ????????????????????????????????????????????????????????????????????????????????????
   # can be done using .pop
   for col in range(cols):
      minor = []
      for row in matrix[1:]:                # skip the first row
         minor.append(row[:col] + row[col+1:])  # grab left and right of the column
        
      if col % 2 == 0:
         sign = 1
      else:
         sign = -1
            
      total += sign * M[0][col] * matrix_determinant(minor)
   return total


# not to be confused with 'matrix_scalar_multiply()'
# non-slop 
def matrix_dot_multiplication(M1:list[list[float]], M2:list[list[float]]) -> list[list[float]]:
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
def matrix_inverse(matrix:list[list[float]]) -> list[list[float]]:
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
def matrix_dot_division(M1:list[list[float]], divisor:float) -> list[list[float]]:
   if divisor == 0:
      raise ValueError("cannot divide by 0")
   rows = len(M1)
   cols = len(M1[0])
   result = matrix_of_zeros(rows,cols)
   multiplier = 1/divisor # cache the division for speed
   if rows == 0 or cols == 0:
      raise ValueError("matrix must be non-empty")
   for row in range(rows):
      for column in range(cols):
         result[row][column] = M1[row][column]*multiplier
   return result




# slop
def matrix_normalize(matrix:list[list[float]]) -> list[list[float]]:
    values = [entry for row in matrix for entry in row] # Unfold the matrix
    largest = max(values)
    return matrix_dot_division(matrix,largest)
 
 

# aka `matrix_eye()` aka `matrix_unit()` aka `matrix_identity()`
# non-slop
def matrix_identity(size:int) -> list[list[bool]]:
   M = matrix_of_zeros(size,size)
   for i in range(size):
      M[i][i] = 1;
   return M;
 
 
 
# non-slop
def matrix_diagonal(values:list[float]) -> list[list[float]]:
    size = len(values)
    result = matrix_of_zeros(size,size)
    for i in range(size):
        result[i][i] = values[i]
    return result



# Multiplies each matrix row by the same vector, so for each column there is only 1 multiplier.
# slop
def matrix_matvec(matrix:list[list[float]], vector:list[float]) -> list[list[float]]:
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



# semi-slop
# Applies the sigmoid function: 1 / (1 + e^(-x)) to every element.
def matrix_sigmoid(matrix:list[list[float]]) -> list[list[float]]:
    result = []
    for row in matrix:
        new_row = []
        for value in row:
            # Use 'if' to prevent numerical overflow (e.g., e^1000 is too big).
            if value >= 0:
                # If x is positive, e^(-x) is small and safe.
                sigmoid_value = 1.0 / (1.0 + exp(-value))
            else:
                # If x is negative, e^(x) is small and safe.
                # Mathematically identical to 1 / (1 + e^(-x)).
                sigmoid_value = exp(value) / (1.0 + exp(value))
            new_row.append(sigmoid_value)
        result.append(new_row)
    return result
 
 
 
# slop
# TODO: rename to matrix_scale()
# Multiplies every element in the matrix by a single float
def matrix_scalar_multiply(matrix:list[list[float]], scalar:float) -> list[list[float]]:
    result = []
    for row in matrix:
        new_row = []
        for value in row:
            new_row.append(value * scalar)
        result.append(new_row)
    return result
 

 
# slop
def vector_sigmoid(vector:list[float]) -> list[float]:
    result = []
    for row in vector:
        result.append([sigmoid(row[0])])
    return result



# slop
def vector_sigmoid_prime(vector:list[float]) -> list[float]:
    result = []
    for row in vector:
        result.append([sigmoid_prime(row[0])])
    return result



# slop
def vector_add(v1:list[float], v2:list[float]) -> list[float]:
    result = []
    for i in range(len(v1)):
        result.append([v1[i][0] + v2[i][0]])
    return result



# slop
def vector_subtract(v1:list[float], v2:list[float]) -> list[float]:
    result = []
    for i in range(len(v1)):
        result.append([v1[i][0] - v2[i][0]])
    return result



# slop
def vector_hadamard(v1:list[float], v2:list[float]) -> list[float]:
    result = []
    for i in range(len(v1)):
        result.append([v1[i][0] * v2[i][0]])
    return result



# slop
def vector_scalar_multiply(v:list[float], scalar:list[float]) -> list[float]:
    result = []
    for i in range(len(v)):
        result.append([v[i][0] * scalar])
    return result



# slop
def outer_product(vec1:list[float], vec2:list[float]) -> list[list[float]]:
    result = []
    for i in range(len(vec1)):
        row = []
        for j in range(len(vec2)):
            row.append(vec1[i] * vec2[j])
        result.append(row)
    return result



# slop
def matrix_subtract(m1:list[list[float]], m2:list[list[float]]) -> list[list[float]]:
    result = []
    for i in range(len(m1)):
        row = []
        for j in range(len(m1[0])):
            row.append(m1[i][j] - m2[i][j])
        result.append(row)
    return result
 
