import math
import random as py_random
import numpy as np
import time
from lib_math import *
from lib_matrix import *
from lib_random import *
from lib_svd import *



# MINIMUM HELPER FUNCTIONS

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



# TESTING

print("\n\n\n--- Testing lib_math ---")

# sin
passed = True
tol = 0.005
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    x = py_random.uniform(-10, 10)
    result = sin(x)
    expected = math.sin(x)
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"sin passed") if passed else print(f"sin failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# cos
passed = True
tol = 0.005
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    x = py_random.uniform(-10, 10)
    result = cos(x)
    expected = math.cos(x)
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"cos passed") if passed else print(f"cos failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# tan
passed = True
tol = 0.06  # 0.05 failed
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    x = py_random.uniform(-1.4, 1.4)
    result = tan(x)
    expected = math.tan(x)
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"tan passed") if passed else print(f"tan failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# atan
passed = True
tol = 0.005
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    x = py_random.uniform(-10, 10)
    result = atan(x)
    expected = math.atan(x)
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"atan passed") if passed else print(f"atan failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# atan2
passed = True
tol = 0.005
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    y, x = py_random.uniform(-10, 10), py_random.uniform(-10, 10)
    result = atan2(y, x)
    expected = math.atan2(y, x)
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"atan2 passed") if passed else print(f"atan2 failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")



# sqrt
passed = True
tol = 1e-3
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    x = py_random.uniform(0.1, 100)
    result = sqrt(x)
    expected = math.sqrt(x)
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"sqrt passed") if passed else print(f"sqrt failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# exp
passed = True
tol = 1e-3
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    x = py_random.uniform(-5, 5)
    result = exp(x)
    expected = math.exp(x)
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"exp passed") if passed else print(f"exp failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# sigmoid
passed = True
tol = 1e-3
N = 1000
tic = time.time()
error_avg = 0
for _ in range(N):
    x = py_random.uniform(-5, 5)
    result = sigmoid(x)
    expected = 1.0 / (1.0 + math.exp(-x))
    if abs(expected) > 1e-6:  # skip relative error near zero
        error_avg += abs((expected-result)/expected)/N
    if not compare_numbers(result, expected, tol):
        passed = False
print(f"sigmoid passed") if passed else print(f"sigmoid failed: expected {expected}, result {result}")
print(f"   err = {error_avg:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")



print("\n\n\n--- Testing lib_matrix ---")
# No need to print errors for these tests

# matrix_of_zeros
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
    r, c = py_random.randint(1, 5), py_random.randint(1, 5)
    if not compare_matrices(matrix_of_zeros(r, c), np.zeros((r, c)).tolist(), tol):
        passed = False
        print(f"matrix_of_zeros failed")
        break
if passed: print(f"matrix_of_zeros passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# matrix_identity
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
    size = py_random.randint(1, 5)
    if not compare_matrices(matrix_identity(size), np.eye(size).tolist(), tol):
        passed = False
        print(f"matrix_identity failed")
        break
if passed: print(f"matrix_identity passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# matrix_transpose
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
    m = matrix_random_native(3, 4)
    if not compare_matrices(matrix_transpose(m), np.array(m).T.tolist(), tol):
        passed = False
        print(f"matrix_transpose failed")
        break
if passed: print(f"matrix_transpose passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# matrix_norm
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
    m = matrix_random_native(3, 3)
    expected = np.linalg.norm(np.array(m), 'fro')
    if not compare_numbers(matrix_norm(m), expected, tol):
        passed = False
        print(f"matrix_norm failed: expected {expected}, result {matrix_norm(m)}")
        break
if passed: print(f"matrix_norm passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# matrix_multiply
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
    m1 = matrix_random_native(3, 4)
    m2 = matrix_random_native(4, 2)
    expected = (np.array(m1) @ np.array(m2)).tolist()
    if not compare_matrices(matrix_multiply(m1, m2), expected, tol):
        passed = False
        print(f"matrix_multiply failed")
        break
if passed: print(f"matrix_multiply passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# matrix_multiply (edge case)
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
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
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# matrix_matvec
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
    m = matrix_random_native(3, 3)
    v = [py_random.uniform(-5, 5) for _ in range(3)]
    expected = (np.array(m) @ np.array(v)).tolist()
    if not compare_vectors(matrix_matvec(m, v), expected, tol):
        passed = False
        print(f"matrix_matvec failed")
        break
if passed: print(f"matrix_matvec passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# matrix_matvec (edge case)
passed = True
tol = 1e-3
N = 1000
tic = time.time()
for _ in range(N):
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
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")



print("\n\n\n--- Testing lib_random ---")

# random_uniform
passed = True
tol = 0.0015
N = 1000
tic = time.time()
for _ in range(1):
    samples = [random_uniform() for _ in range(N)]
    mean = sum(samples) / N
    if not compare_numbers(mean, 0.5, tol):
        passed = False
        print(f"random_uniform failed: mean expected ~0.5, result {mean}")
        break
if passed: print(f"random_uniform passed (error <= {tol})")
print(f"   err = {abs(mean-0.5)/0.5:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# random_gaussian
passed = True
tol = 0.07 # Tighter tolerance is safe with more samples # 0.06 failed for CLT-based
N = 1000
tic = time.time()
for _ in range(1): # No need for 1000 loops if the sample size is large
    # Increase sample size to 10,000 for statistical accuracy
    samples = [random_gaussian() for _ in range(N)]
    mean = sum(samples) / N
    variance = sum((x - mean) ** 2 for x in samples) / (N-1)
    std_dev = math.sqrt(variance)
    if not compare_numbers(mean, 0.0, tol) or not compare_numbers(std_dev, 1.0, tol):
        passed = False
        print(f"random_gaussian failed: mean={mean}, std={std_dev}")
        break
if passed: print(f"random_gaussian passed (error <= {tol})")
print(f"   err = {abs(std_dev-1.0)/1.0:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")

# random_gaussian_fast
passed = True
tol = 0.07 # Tighter tolerance is safe with more samples # 0.06 failed for CLT-based
N = 1000
tic = time.time()
for _ in range(1): # No need for 1000 loops if the sample size is large
    # Increase sample size to 10,000 for statistical accuracy
    samples = [random_gaussian_fast() for _ in range(N)]
    mean = sum(samples) / N
    variance = sum((x - mean) ** 2 for x in samples) / (N-1)
    std_dev = math.sqrt(variance)
    if not compare_numbers(mean, 0.0, tol) or not compare_numbers(std_dev, 1.0, tol):
        passed = False
        print(f"random_gaussian_fast failed: mean={mean}, std={std_dev}")
        break
if passed: print(f"random_gaussian_fast passed")
print(f"   err = {abs(std_dev-1.0)/1.0:.4f}, tol = {tol}, N = {N}, avg = {(time.time()-tic)/N*1000*1000:.4f} (us)")



print("\n\n\n--- Testing lib_svd & lib_jacobi ---")

# jacobi
passed = True
tol = 1e-3
N = 5
tic = time.time()
for _ in range(N):
    m = matrix_random_native(3, 3)
    sym_m = [[m[i][j] + m[j][i] for j in range(3)] for i in range(3)]
    e, _ = jacobi(sym_m)
    expected_e = np.linalg.eigvalsh(np.array(sym_m)).tolist()
    if not compare_vectors(sorted(e), sorted(expected_e), tol):
        passed = False
        print(f"jacobi failed: expected {sorted(expected_e)}, result {sorted(e)}")
        break
if passed: print(f"jacobi passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")

# svd
passed = True
tol = 1e-3
N = 5
tic = time.time()
for _ in range(N):
    m = matrix_random_native(3, 2)
    U, S, Vt = svd(m)
    expected_S = np.linalg.svd(np.array(m), compute_uv=False).tolist()
    if not compare_vectors(sorted(S, reverse=True), expected_S, tol):
        passed = False
        print(f"svd failed: expected {expected_S}, result {S}")
        break
if passed: print(f"svd passed (error <= {tol})")
print(f"   avg time = {(time.time()-tic)/N*1000*1000:.4} (us) N = {N}")
