import math
from lib_matrix import *

M1 = [[1, 2], [3, 4]]
M2 = [[5, 6], [7, 8]]
T = 1e-8 # tollerance

def run_tests():
    res = matrix_of_zeros(2, 4)
    expected = [[0, 0, 0, 0], [0, 0, 0, 0]]
    if res == expected:
        print("Matrix_of_zeros() OK")
    else:
        print("Matrix_of_zeros() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_multiply(M1, M2)
    expected = [[19, 22], [43, 50]]
    if res == expected:
        print("Matrix_multiply() OK")
    else:
        print("Matrix_multiply() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_inverse(M1)
    expected = [[-2.0, 1.0], [1.5, -0.5]]
    if res == expected:
        print("Matrix_inverse() OK")
    else:
        print("Matrix_inverse() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_determinant(M1)
    expected = -2
    if res == expected:
        print("Matrix_determinant() OK")
    else:
        print("Matrix_determinant() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_transpose(M1)
    expected = [[1, 3], [2, 4]]
    if res == expected:
        print("Matrix_transpose() OK")
    else:
        print("Matrix_transpose() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_dot_division(M1, 4)
    expected = [[0.25, 0.5], [0.75, 1.0]]
    if res == expected:
        print("Matrix_dot_division() OK")
    else:
        print("Matrix_dot_division() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_norm(M1)
    expected = math.sqrt(30)
    if res == expected:
        print("Matrix_norm() OK")
    else:
        print("Matrix_norm() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_normalize(M1)
    expected = [
        [1 / math.sqrt(30), 2 / math.sqrt(30)],
        [3 / math.sqrt(30), 4 / math.sqrt(30)],
    ]
    if res == expected:
        print("Matrix_normalize() OK")
    else:
        print("Matrix_normalize() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_dot_multiplication(M1, M1)
    expected = [[1, 4], [9, 16]]
    if res == expected:
        print("Matrix_dot_multiplication() OK")
    else:
        print("Matrix_dot_multiplication() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_identity(5)
    expected = [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ]
    if res == expected:
        print("Matrix_identity() OK")
    else:
        print("Matrix_identity() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")

    res = matrix_diagonal([1, 2, 3, 4])
    expected = [
        [1, 0, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 3, 0],
        [0, 0, 0, 4],
    ]
    if res == expected:
        print("Matrix_diagonal() OK")
    else:
        print("Matrix_diagonal() BAD:")
        print(f"Expected {expected}")
        print(f"Result {res}")
        raise AssertionError("Invalid results")


if __name__ == "__main__":
    run_tests()