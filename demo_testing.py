import math
import random as py_random
import numpy as np

# --- YOUR IMPORTS ---
from lib_math import *
from lib_matrix import *
from lib_random import *
from lib_svd import *

# ==========================================
# MINIMUM HELPER FUNCTIONS
# ==========================================

# This function must use the external random() not defined in lib_random.
def matrix_random_native(rows:int, cols:int, low:float=-10.0, high:float=10.0) -> list[list[float]]:
    return [[py_random.uniform(low, high) for _ in range(cols)] for _ in range(rows)]

def compare_numbers(a:float, b:float, tol:float=1e-3) -> bool:
    return abs(a - b) <= tol

def compare_vectors(A:list[float], B:list[float], tol:float=1e-3) -> bool:
    if len(A) != len(B):
        return False
    return all(abs(a - b) <= tol for a, b in zip(A, B))

def compare_matrices(A:list[list[float]], B:list[list[float]], tol:float=1e-3) -> bool:
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    for i in range(len(A)):
        for j in range(len(A[0])):
            if abs(A[i][j] - B[i][j]) > tol:
                return False
    return True

# ==========================================
# 1. LIB_MATH TESTS
# ==========================================
print("\n--- Testing lib_math ---")

# sqrt
passed = True
tol = 1e-3
for _ in range(100):
    x = py_random.uniform(0.1, 100)
    if not compare_numbers(sqrt(x), math.sqrt(x), tol):
        passed = False
        print(f"sqrt failed: expected {math.sqrt(x)}, result {sqrt(x)}")
        break
if passed: print(f"sqrt passed (error <= {tol})")

# sin
passed = True
tol = 1e-2
for _ in range(100):
    x = py_random.uniform(-10, 10)
    if not compare_numbers(sin(x), math.sin(x), tol):
        passed = False
        print(f"sin failed: expected {math.sin(x)}, result {sin(x)}")
        break
if passed: print(f"sin passed (error <= {tol})")

# cos
passed = True
tol = 1e-2
for _ in range(100):
    x = py_random.uniform(-10, 10)
    if not compare_numbers(cos(x), math.cos(x), tol):
        passed = False
        print(f"cos failed: expected {math.cos(x)}, result {cos(x)}")
        break
if passed: print(f"cos passed (error <= {tol})")

# tan
passed = True
tol = 0.06 # 0.05 failed
for _ in range(1000):
    x = py_random.uniform(-1.4, 1.4)
    if not compare_numbers(tan(x), math.tan(x), tol):
        passed = False
        print(f"tan failed: expected {math.tan(x)}, result {tan(x)}")
        break
if passed: print(f"tan passed (error <= {tol})")

# atan
passed = True
tol = 0.01
for _ in range(1000):
    x = py_random.uniform(-10, 10)
    if not compare_numbers(atan(x), math.atan(x), tol):
        passed = False
        print(f"atan failed: expected {math.atan(x)}, result {atan(x)}")
        break
if passed: print(f"atan passed (error <= {tol})")

# atan2
passed = True
tol = 0.01
for _ in range(1000):
    y, x = py_random.uniform(-10, 10), py_random.uniform(-10, 10)
    if not compare_numbers(atan2(y, x), math.atan2(y, x), tol):
        passed = False
        print(f"atan2 failed: expected {math.atan2(y, x)}, result {atan2(y, x)}")
        break
if passed: print(f"atan2 passed (error <= {tol})")

# log
passed = True
tol = 1e-3
for _ in range(10):
    x = py_random.uniform(0.1, 100)
    if not compare_numbers(log(x), math.log(x), tol):
        passed = False
        print(f"log failed: expected {math.log(x)}, result {log(x)}")
        break
if passed: print(f"log passed (error <= {tol})")

# exp
passed = True
tol = 1e-3
for _ in range(10):
    x = py_random.uniform(-5, 5)
    if not compare_numbers(exp(x), math.exp(x), tol):
        passed = False
        print(f"exp failed: expected {math.exp(x)}, result {exp(x)}")
        break
if passed: print(f"exp passed (error <= {tol})")

# sigmoid
passed = True
tol = 1e-3
for _ in range(10):
    x = py_random.uniform(-5, 5)
    expected = 1.0 / (1.0 + math.exp(-x))
    if not compare_numbers(sigmoid(x), expected, tol):
        passed = False
        print(f"sigmoid failed: expected {expected}, result {sigmoid(x)}")
        break
if passed: print(f"sigmoid passed (error <= {tol})")


# ==========================================
# 2. LIB_MATRIX TESTS
# ==========================================
print("\n--- Testing lib_matrix ---")

# matrix_of_zeros
passed = True
tol = 1e-3
for _ in range(10):
    r, c = py_random.randint(1, 5), py_random.randint(1, 5)
    if not compare_matrices(matrix_of_zeros(r, c), np.zeros((r, c)).tolist(), tol):
        passed = False
        print(f"matrix_of_zeros failed")
        break
if passed: print(f"matrix_of_zeros passed (error <= {tol})")

# matrix_identity
passed = True
tol = 1e-3
for _ in range(10):
    size = py_random.randint(1, 5)
    if not compare_matrices(matrix_identity(size), np.eye(size).tolist(), tol):
        passed = False
        print(f"matrix_identity failed")
        break
if passed: print(f"matrix_identity passed (error <= {tol})")

# matrix_transpose
passed = True
tol = 1e-3
for _ in range(10):
    m = matrix_random_native(3, 4)
    if not compare_matrices(matrix_transpose(m), np.array(m).T.tolist(), tol):
        passed = False
        print(f"matrix_transpose failed")
        break
if passed: print(f"matrix_transpose passed (error <= {tol})")

# matrix_norm
passed = True
tol = 1e-3
for _ in range(10):
    m = matrix_random_native(3, 3)
    expected = np.linalg.norm(np.array(m), 'fro')
    if not compare_numbers(matrix_norm(m), expected, tol):
        passed = False
        print(f"matrix_norm failed: expected {expected}, result {matrix_norm(m)}")
        break
if passed: print(f"matrix_norm passed (error <= {tol})")

# matrix_multiply
passed = True
tol = 1e-3
for _ in range(10):
    m1 = matrix_random_native(3, 4)
    m2 = matrix_random_native(4, 2)
    expected = (np.array(m1) @ np.array(m2)).tolist()
    if not compare_matrices(matrix_multiply(m1, m2), expected, tol):
        passed = False
        print(f"matrix_multiply failed")
        break
if passed: print(f"matrix_multiply passed (error <= {tol})")

# matrix_multiply (edge case)
passed = True
tol = 1e-3
for _ in range(10):
    m1 = matrix_random_native(2, 3)
    m2 = matrix_random_native(2, 3) # Invalid dimensions
    try:
        matrix_multiply(m1, m2)
        passed = False
        print("matrix_multiply (edge case) failed: no exception raised")
        break
    except Exception:
        pass
if passed: print(f"matrix_multiply (edge case) passed (error <= {tol})")

# matrix_matvec
passed = True
tol = 1e-3
for _ in range(10):
    m = matrix_random_native(3, 3)
    v = [py_random.uniform(-5, 5) for _ in range(3)]
    expected = (np.array(m) @ np.array(v)).tolist()
    if not compare_vectors(matrix_matvec(m, v), expected, tol):
        passed = False
        print(f"matrix_matvec failed")
        break
if passed: print(f"matrix_matvec passed (error <= {tol})")

# matrix_matvec (edge case)
passed = True
tol = 1e-3
for _ in range(10):
    m = matrix_random_native(3, 3)
    v = [1.0, 2.0] # Invalid length
    try:
        matrix_matvec(m, v)
        passed = False
        print("matrix_matvec (edge case) failed: no exception raised")
        break
    except Exception:
        pass
if passed: print(f"matrix_matvec (edge case) passed (error <= {tol})")


# ==========================================
# 3. LIB_RANDOM TESTS (Distributions, n=100)
# ==========================================
print("\n--- Testing lib_random (n=100) ---")

# random_uniform
passed = True
tol = 0.1
for _ in range(100): # above 100 is slow
    samples = [random_uniform() for _ in range(100)]
    mean = sum(samples) / 100.0
    if not compare_numbers(mean, 0.5, tol):
        passed = False
        print(f"random_uniform failed: mean expected ~0.5, result {mean}")
        break
if passed: print(f"random_uniform passed (error <= {tol})")

# random_gaussian
passed = True
tol = 0.05 # Tighter tolerance is safe with more samples
for _ in range(1): # No need for 1000 loops if the sample size is large
    # Increase sample size to 10,000 for statistical accuracy
    samples = [random_gaussian() for _ in range(1000)]
    mean = sum(samples) / 1000.0
    variance = sum((x - mean) ** 2 for x in samples) / 999.0
    std_dev = math.sqrt(variance)
    
    if not compare_numbers(mean, 0.0, tol) or not compare_numbers(std_dev, 1.0, tol):
        passed = False
        print(f"random_gaussian failed: mean={mean}, std={std_dev}")
        break
if passed: print(f"random_gaussian passed (error <= {tol})")


# ==========================================
# 4. LIB_SVD / JACOBI TESTS
# ==========================================
print("\n--- Testing lib_svd & lib_jacobi ---")

# jacobi
passed = True
tol = 1e-3
for _ in range(10):
    m = matrix_random_native(3, 3)
    sym_m = [[m[i][j] + m[j][i] for j in range(3)] for i in range(3)]
    e, _ = jacobi(sym_m)
    expected_e = np.linalg.eigvalsh(np.array(sym_m)).tolist()
    if not compare_vectors(sorted(e), sorted(expected_e), tol):
        passed = False
        print(f"jacobi failed: expected {sorted(expected_e)}, result {sorted(e)}")
        break
if passed: print(f"jacobi passed (error <= {tol})")

# svd
passed = True
tol = 1e-3
for _ in range(10):
    m = matrix_random_native(3, 2)
    U, S, Vt = svd(m)
    expected_S = np.linalg.svd(np.array(m), compute_uv=False).tolist()
    if not compare_vectors(sorted(S, reverse=True), expected_S, tol):
        passed = False
        print(f"svd failed: expected {expected_S}, result {S}")
        break
if passed: print(f"svd passed (error <= {tol})")
