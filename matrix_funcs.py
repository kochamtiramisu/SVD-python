import math # TODO: remove

def matrix_transpose(matrix):
    row_count = len(matrix)
    col_count = len(matrix[0])
    transposed = [[0] * row_count for _ in range(col_count)]
    for row in range(row_count):
        for col in range(col_count):
            transposed[col][row] = matrix[row][col]
    return transposed


# "Norm" is not "Normalize"
# Returns a single value
def matrix_norm(matrix):
   total = 0
   for row in matrix:
      for entry in row:
         total += entry * entry
   return total ** 0.5
   # '**' does not need import python.math
   
   
   

def matrix_multiply(M1,M2):
    # TODO: add safety checks
    rows_M1 = len(M1)
    shared = len(M1[0])        # cols of M1 == rows of M2
    cols_M2 = len(M2[0])
    result = matrix_of_zeros(rows_M1,cols_M2)
    for row in range(rows_M1):
        for col in range(cols_M2):
            for step in range(shared):
                result[row][col] += M1[row][step] * M2[step][col]
    return result
 
 
# For creating placeholder matrices.
def matrix_of_zeros(n_rows,n_cols):
   result = []
   for i in range(n_rows):
      row = []
      for j in range(n_cols):
         row.append(0)
      result.append(row)
   return result
   
 
 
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




# pl.wikipedia.org/wiki/Dopelnienie_algebraiczne
# pl.wikipedia.org/wiki/Macierz_odwrotna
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

def matrix_dot_division(M1,divisor):
   if divisor == 0:
      return M1
   # TODO: raise error
   rows = len(M1)
   cols = len(M1[0])
   result = matrix_of_zeros(rows,cols)
   if rows == 0 or cols == 0:
      return M1
   # TODO: raise error
   for i in range(rows):
      for j in range(cols):
         result[i][j] = M1[i][j]/divisor
   return result


def matrix_normalize(matrix):
    values = [entry for row in matrix for entry in row] # Unfold the matrix
    largest = max(values)
    return matrix_dot_division(matrix,largest)
 
#TODO: diagonal







# Returns a pseudorandom integer from 0 to random_mask (0-4'294'967'295)
# Uses the xorshift algorythm
random_state = 74238189423894; # initial seed
random_mask = 0xFFFFFFFF # max range
def random():
   global random_state
   random_state ^= random_state << 13
   random_state ^= random_state >> 17
   random_state ^= random_state << 5
   return random_state & random_mask;
   # Integers in python do not overflow, the masks '& 0xFFFFFFFF' trim the value. 
   
# Returns a pseudorandom float ranged (0,1] based on random().
# (Box-Muller needs ln(...) and we cannot do ln(0))
def random_uniform():
   return (random()+1)/(random_mask+1)
   # +0/+1 makes the range [0,1)
   # +1/+1 makes the range (0,1]
   # +1/+2 makes the range (0,1)
   # +1/+0 may return >1
   
# Returns a float value randomly distributed around 0
# Not perfect due to pseudorandom random() used.
def random_gaussian():
    global random_state
    u1 = random_uniform()
    u2 = random_uniform()
    radius = math.sqrt(-2.0 * math.log(u1))
    angle = 2.0 * math.pi * u2
    return radius * math.cos(angle)
 
 
 
 
 
 
 
 
# testing:
M1=[[1,2],[3,4]]
M2=[[5,6],[7,8]]
M3=[[0,0],[0,0]]
print("zeros 2x4: ",matrix_of_zeros(2,4))
print("mult: ",matrix_multiply(M1,M2))
print("inverse: ",matrix_inverse(M1))
print("det: ",matrix_determinant(M1))
print("transp: ",matrix_transpose(M1))
print("division: ",matrix_dot_division(M1,4))
print("norm: ",matrix_norm(M1))
print("normalize: ",matrix_normalize(M1))

for i in range(10):
   print("random(): ",random())
for i in range(10):
   print("random_uniform():",random_uniform())
for i in range(100):
   print("random_gaussian():",random_gaussian())

# TODO: na MNIST pokaz jak dziala klasyfikator
