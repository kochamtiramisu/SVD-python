def matrix_transpose(matrix):
    row_count = len(matrix)
    col_count = len(matrix[0])
    transposed = [[0] * row_count for _ in range(col_count)]
    for row in range(row_count):
        for col in range(col_count):
            transposed[col][row] = matrix[row][col]
    return transposed




def matrix_multiply(M1,M2):
    # TODO: add safety checks
    rows_M1 = len(M1)
    shared = len(M1[0])        # cols of M1 == rows of M2
    cols_M2 = len(M2[0])
    result = [[0] * cols_M2 for _ in range(rows_M1)] # set dimensions
    for row in range(rows_M1):
        for col in range(cols_M2):
            for step in range(shared):
                result[row][col] += M1[row][step] * M2[step][col]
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





# testing:
M1=[[1,2],[3,4]]
M2=[[5,6],[7,8]]
M3=[[0,0],[0,0]]
print(matrix_multiply(M1,M2))
print(matrix_inverse(M1))
print(matrix_determinant(M1))
print(matrix_transpose(M1))
