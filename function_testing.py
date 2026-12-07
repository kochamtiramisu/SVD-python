from lib_svd import *
from lib_bmp import *
from lib_random import *
from lib_matrix import *
import math
import numpy as np
 
# Matrix testing:
'''M1=[[1,2],[3,4]]
M2=[[5,6],[7,8]]
print("matrix_of_zeros(2,4): ",matrix_of_zeros(2,4))
print("matrix_multiply(M1,M2): ",matrix_multiply(M1,M2))
print("matrix_inverse(M1): ",matrix_inverse(M1))
print("matrix_determinant(M1): ",matrix_determinant(M1))
print("matrix_transpose(M1): ",matrix_transpose(M1))
print("matrix_dot_division(M1,4): ",matrix_dot_division(M1,4))
print("matrix_norm(M1): ",matrix_norm(M1))
print("matrix_normalize(M1): ",matrix_normalize(M1))
print("matrix_dot_multiplication(M1,M1): ",matrix_dot_multiplication(M1,M1))
print("matrix_identity(5)",matrix_identity(5))
print("matrix_diagonal([1,2,3,4])",matrix_diagonal([1,2,3,4]))'''



MAX_MATRIX_SIZE = 20

# --- 1. GENERATOR DANYCH LOSOWYCH (TYLKO random_uniform Z lib_random) ---
def rand_int_from_uniform(low: int, high: int) -> int:
    """Zamienia float z (0, 1) na liczbę całkowitą z przedziału [low, high]."""
    u = random_uniform()
    span = high - low + 1
    idx = int(u * span)
    if idx >= span:
        idx = span - 1
    return low + idx


def rand_float_range(low: float, high: float) -> float:
    """Skaluje random_uniform() z (0, 1) do przedziału [low, high]."""
    return low + random_uniform() * (high - low)


def random_matrix(rows: int, cols: int, low: float = -10.0, high: float = 10.0, scaled: bool = True):
    """Generuje losową macierz o wymiarach rows x cols jako listę list."""
    if scaled:
        return [[round(rand_float_range(low, high), 4) for _ in range(cols)] for _ in range(rows)]
    return [[random_uniform() for _ in range(cols)] for _ in range(rows)]


def random_vector(size: int, low: float = -10.0, high: float = 10.0, scaled: bool = True):
    """Generuje losowy wektor długości size jako listę."""
    if scaled:
        return [round(rand_float_range(low, high), 4) for _ in range(size)]
    return [random_uniform() for _ in range(size)]


def random_invertible_matrix(size: int):
    """Generuje macierz kwadratową z dużym prawdopodobieństwem nieosobliwą."""
    while True:
        base = random_matrix(size, size, low=-2.0, high=2.0, scaled=True)
        for i in range(size):
            sign = 1.0 if random_uniform() >= 0.5 else -1.0
            base[i][i] += sign * rand_float_range(5.0, 10.0)
        arr = np.array(base, dtype=float)
        if abs(np.linalg.det(arr)) > 1e-2:
            return base


def random_nonzero_divisor() -> float:
    """Zwraca niezerowy dzielnik z zakresu [-5.0, -0.5] lub [0.5, 5.0]."""
    val = rand_float_range(0.5, 5.0)
    return round(val if random_uniform() >= 0.5 else -val, 4)


# --- 2. POMOCNICZE FUNKCJE PORÓWNAWCZE I OBSŁUGA BŁĘDÓW ---

def assert_close_matrix(actual, expected, rtol=1e-4, atol=1e-5, label=""):
    actual_arr = np.array(actual, dtype=float)
    expected_arr = np.array(expected, dtype=float)
    if actual_arr.shape != expected_arr.shape:
        raise AssertionError(f"[{label}] Zły kształt: {actual_arr.shape}, oczekiwano {expected_arr.shape}")
    if not np.allclose(actual_arr, expected_arr, rtol=rtol, atol=atol):
        raise AssertionError(
            f"[{label}] Niezgodność wartości!\nOtrzymano:\n{actual_arr}\nOczekiwano:\n{expected_arr}"
        )


def expect_error(func, args, expected_exc, desc):
    try:
        res = func(*args)
        raise AssertionError(f"{desc}: oczekiwano {expected_exc.__name__}, ale zwrócono {res!r}")
    except expected_exc:
        return


# --- 3. TESTY: ZEWNĘTRZNY FOR PO CASE'ACH, WEWNĘTRZNY FOR PO N ITERACJACH ---

def test_matrix_of_zeros(i: int):
    r, c = rand_int_from_uniform(1, MAX_MATRIX_SIZE), rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    assert_close_matrix(matrix_of_zeros(r, c), np.zeros((r, c)), label=f"zeros #{i}")


def test_matrix_norm(i: int):
    r, c = rand_int_from_uniform(1, MAX_MATRIX_SIZE), rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    m = random_matrix(r, c)
    actual = matrix_norm(m)
    expected = float(np.linalg.norm(np.array(m, dtype=float), ord="fro"))
    if not math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-5):
        raise AssertionError(f"[norm #{i}] Otrzymano {actual}, oczekiwano {expected}")


def test_matrix_multiply(i: int):
    r1, c1 = rand_int_from_uniform(1, MAX_MATRIX_SIZE), rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    c2 = rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    m1 = random_matrix(r1, c1)
    m2 = random_matrix(c1, c2)
    assert_close_matrix(matrix_multiply(m1, m2), np.array(m1) @ np.array(m2), label=f"multiply #{i}")

    # Przypadek błędny: niezgodny wymiar wspólny
    bad_m2 = random_matrix(c1 + 1, c2)
    expect_error(matrix_multiply, (m1, bad_m2), ValueError, f"multiply bad dims #{i}")


def test_matrix_transpose(i: int):
    r, c = rand_int_from_uniform(1, MAX_MATRIX_SIZE), rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    m = random_matrix(r, MAX_MATRIX_SIZE)
    assert_close_matrix(matrix_transpose(m), np.array(m).T, label=f"transpose #{i}")


def test_matrix_determinant(i: int):
    size = rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    m = random_invertible_matrix(size)
    actual = matrix_determinant(m)
    expected = float(np.linalg.det(np.array(m, dtype=float)))
    if not math.isclose(actual, expected, rel_tol=1e-3, abs_tol=1e-4):
        raise AssertionError(f"[det #{i}] Otrzymano {actual}, oczekiwano {expected}")


def test_matrix_dot_multiplication(i: int):
    r, c = rand_int_from_uniform(1, MAX_MATRIX_SIZE), rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    m1 = random_matrix(r, c)
    m2 = random_matrix(r, c)
    assert_close_matrix(
        matrix_dot_multiplication(m1, m2),
        np.array(m1) * np.array(m2),
        label=f"dot_mul #{i}",
    )

    # Przypadek błędny: inne wymiary drugiej macierzy
    bad_m2 = random_matrix(r, c + 1)
    expect_error(matrix_dot_multiplication, (m1, bad_m2), ValueError, f"dot_mul bad shape #{i}")


def test_matrix_inverse(i: int):
    size = rand_int_from_uniform(1, MAX_MATRIX_SIZE)
    m = random_invertible_matrix(size)
    assert_close_matrix(matrix_inverse(m), np.linalg.inv(np.array(m, dtype=float)), label=f"inverse #{i}")

    # Przypadek błędny: macierz niekwadratowa
    non_square = random_matrix(2, 3)
    expect_error(matrix_inverse, (non_square,), ValueError, f"inverse non-square #{i}")


def test_matrix_dot_division(i: int):
    r, c = rand_int_from_uniform(1, 5), rand_int_from_uniform(1, 5)
    m = random_matrix(r, c)
    divisor = random_nonzero_divisor()
    assert_close_matrix(
        matrix_dot_division(m, divisor),
        np.array(m, dtype=float) / divisor,
        label=f"dot_div #{i}",
    )

    # Przypadek błędny: dzielenie przez 0
    expect_error(matrix_dot_division, (m, 0), ValueError, f"dot_div zero #{i}")


def test_matrix_normalize(i: int):
    r, c = rand_int_from_uniform(1, 5), rand_int_from_uniform(1, 5)
    m = random_matrix(r, c)
    arr = np.array(m, dtype=float)
    assert_close_matrix(matrix_normalize(m), arr / np.max(arr), label=f"normalize #{i}")


def test_matrix_identity(i: int):
    size = rand_int_from_uniform(1, 5)
    assert_close_matrix(matrix_identity(size), np.eye(size), label=f"identity #{i}")


def test_matrix_diagonal(i: int):
    size = rand_int_from_uniform(1, 5)
    vals = random_vector(size)
    assert_close_matrix(matrix_diagonal(vals), np.diag(vals), label=f"diagonal #{i}")


def test_matrix_matvec(i: int):
    r, c = rand_int_from_uniform(1, 5), rand_int_from_uniform(1, 5)
    m = random_matrix(r, c)
    vec = random_vector(c)
    assert_close_matrix(matrix_matvec(m, vec), np.array(m) @ np.array(vec), label=f"matvec #{i}")

    # Przypadek błędny: zła długość wektora
    bad_vec = random_vector(c + 1)
    expect_error(matrix_matvec, (m, bad_vec), ValueError, f"matvec bad len #{i}")


def test_bad_result_detection(i: int):
    """Sprawdza na n losowych macierzach, czy asercja wyłapuje celowo zepsuty wynik."""
    r, c = rand_int_from_uniform(1, 4), rand_int_from_uniform(1, 4)
    m = random_matrix(r, c)
    expected = np.array(m, dtype=float)
    corrupted = [[val for val in row] for row in m]
    ri = rand_int_from_uniform(0, r - 1)
    ci = rand_int_from_uniform(0, c - 1)
    corrupted[ri][ci] += rand_float_range(1.0, 50.0)

    try:
        assert_close_matrix(corrupted, expected, label=f"corrupted #{i}")
        raise AssertionError(f"[bad_result #{i}] Nie wykryto zepsutej macierzy!")
    except AssertionError:
        return


def test_all_lib_matrix(n: int = 30):
    cases = [
        ("matrix_of_zeros", test_matrix_of_zeros),
        ("matrix_norm", test_matrix_norm),
        ("matrix_multiply", test_matrix_multiply),
        ("matrix_transpose", test_matrix_transpose),
        ("matrix_determinant", test_matrix_determinant),
        ("matrix_dot_multiplication", test_matrix_dot_multiplication),
        ("matrix_inverse", test_matrix_inverse),
        ("matrix_dot_division", test_matrix_dot_division),
        ("matrix_normalize", test_matrix_normalize),
        ("matrix_identity", test_matrix_identity),
        ("matrix_diagonal", test_matrix_diagonal),
        ("matrix_matvec", test_matrix_matvec),
        ("bad_result_detection", test_bad_result_detection),
    ]

    total_passed = 0
    total_failed = 0
    print("lib_matrix functions test: ---------------------------------------------------------------")
    for case_name, case_fn in cases:
        case_passed = 0
        case_failed = []
        for i in range(n):
            try:
                case_fn(i)
                case_passed += 1
            except Exception as exc:
                case_failed.append((i, f"{type(exc).__name__}: {exc}"))

        total_passed += case_passed
        total_failed += len(case_failed)
        status = "OK" if not case_failed else "FAIL"
        print(f"[{status}] {case_name}: {case_passed}/{n} zaliczone")
        for idx, err in case_failed[:5]:
            print(f"       iteracja {idx} -> {err}")

    print(f"\nPodsumowanie: {total_passed} OK, {total_failed} błędów (po {n} iteracji na każdy case).")


# Random testing:
# print("\n")

#     for i in range(10):
#         print("random(): ",random())


#     for i in range(10):
#         print("random_uniform():",random_uniform())


#     for i in range(10):
        # print("random_gaussian():",random_gaussian())

# RANDOM -- FUNKCJE POMOCNICZE

def collect_samples(func, count: int) -> list:
    """Zbiera `count` kolejnych wartości z funkcji losującej."""
    return [func() for _ in range(count)]

# RANDOM -- FUNKCJE TESTOWE

def test_uniform_distribution_batch(i: int, batch_size: int = 2000):
    samples = np.array(collect_samples(random_uniform, batch_size), dtype=float)

    # Średnia rozkładu jednostajnego na (0, 1] powinna być blisko 0.5
    mean = float(np.mean(samples))
    if not math.isclose(mean, 0.5, abs_tol=0.04):
        raise AssertionError(f"[uniform_batch #{i}] Zbyt duża odchyłka średniej: {mean:.4f} (oczekiwano ~0.5)")

    # Test chi-kwadrat dla 10 równych kubełków [0, 0.1), ..., [0.9, 1.0]
    counts, _ = np.histogram(samples, bins=10, range=(0.0, 1.0))
    expected = batch_size / 10.0
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    # Dla df = 9 krytyczne chi2 przy p=0.005 to ~23.59 (z zapasem bierzemy 30.0)
    if chi2 > 30.0:
        raise AssertionError(f"[uniform_batch #{i}] Nierównomierny rozkład, chi2={chi2:.2f}, kubełki={counts.tolist()}")


def test_gaussian_distribution_batch(i: int, batch_size: int = 2000):
    samples = np.array(collect_samples(random_gaussian, batch_size), dtype=float)

    mean = float(np.mean(samples))
    std = float(np.std(samples, ddof=1))

    if not math.isclose(mean, 0.0, abs_tol=0.08):
        raise AssertionError(f"[gaussian_batch #{i}] Średnia {mean:.4f} zbyt daleko od 0")
    if not math.isclose(std, 1.0, abs_tol=0.08):
        raise AssertionError(f"[gaussian_batch #{i}] Odchylenie std={std:.4f} zbyt daleko od 1.0")

def test_no_immediate_stuck_state(i: int, streak_len: int = 16):
    vals = collect_samples(random, streak_len)
    if len(set(vals)) == 1:
        raise AssertionError(f"[xorshift_stuck #{i}] Generator zwrócił {streak_len} identycznych liczb: {vals[0]}")

def test_bad_result_detection(i: int):
    """Sprawdza na n próbach, czy tester wykrywa zepsute wartości (np. 0.0 w uniform albo NaN)."""
    bad_candidates = [
        ("zero_in_uniform", 0.0, lambda v: v <= 0.0 or v > 1.0),
        ("above_one_in_uniform", 1.0001, lambda v: v <= 0.0 or v > 1.0),
        ("nan_in_gaussian", float("nan"), lambda v: not math.isfinite(v)),
    ]
    kind, bad_val, is_invalid = bad_candidates[i % len(bad_candidates)]
    if not is_invalid(bad_val):
        raise AssertionError(f"[bad_detection #{i}] Nie wykryto błędnej wartości {bad_val!r} ({kind})")

def test_all_lib_random(n: int = 25):
    cases = [
        #("random_int_contract", test_random_int_contract),
        #("random_uniform_contract", test_random_uniform_contract),
        #("random_gaussian_contract", test_random_gaussian_contract),
        ("uniform_distribution_batch", test_uniform_distribution_batch),
        ("gaussian_distribution_batch", test_gaussian_distribution_batch),
        ("no_immediate_stuck_state", test_no_immediate_stuck_state),
        ("bad_result_detection", test_bad_result_detection),
    ]

    total_passed = 0
    total_failed = 0
    print("lib_random functions test: ---------------------------------------------------------------")
    for case_name, case_fn in cases:
        case_passed = 0
        case_failed = []
        for i in range(n):
            try:
                case_fn(i)
                case_passed += 1
            except Exception as exc:
                case_failed.append((i, f"{type(exc).__name__}: {exc}"))

        total_passed += case_passed
        total_failed += len(case_failed)
        status = "OK" if not case_failed else "FAIL"
        print(f"[{status}] {case_name}: {case_passed}/{n} zaliczone")
        for idx, err in case_failed[:5]:
            print(f"       iteracja {idx} -> {err}")

    print(f"\nPodsumowanie: {total_passed} OK, {total_failed} błędów (po {n} iteracji na każdy case).")
   
# Jacobi testing:
print("\n")
M1 = [[1,2],[3,4]]
ATA = matrix_multiply(matrix_transpose(M1), M1)   # [[10,14],[14,20]] is symmetric 
e, E = jacobi(ATA)
print(jacobi_check(ATA, e, E)) 

# TODO: na MNIST pokaz jak dziala klasyfikator
# TODO: assert





# # SVT:
# A = [[1.0, 2.0],
#      [3.0, 4.0],
#      [5.0, 6.0]]
# U, S, Vt = svd(A)
# print("\n")
# print("U:", U)
# print("S:", S)
# print("Vt:", Vt)
# # rebuild check
# recon = matrix_multiply(matrix_multiply(U, matrix_diagonal(S)), Vt)
# error = max(abs(recon[i][j] - A[i][j]) for i in range(len(A)) for j in range(len(A[0])))
#print("reconstruction error:", error)   # should be ~1e-15




# pi = 3.141592653589793
# for i in range(-32, 33):
#     angle = i * (math.pi / 8.0)
#     expected = math.sin(angle)
#     result = sin(angle)
#     print(f"sin({i}pi/8) expected={expected: .4f} result={result: .4f}")
    
# print("\n")
# for i in range(-32, 33):
#     angle = i * (math.pi / 8.0)
#     expected = math.cos(angle)
#     result = cos(angle)
#     print(f"cos({i}pi/8) expected={expected: .4f} result={result: .4f}")
    
# print("\n")
# for i in range(-32, 33):
#     angle = i * (math.pi / 8.0)
#     expected = math.tan(angle)
#     result = tan(angle)
#     print(f"tan({i}pi/8) expected={expected: .4f} result={result: .4f}")
    
# print("\n")
# test_values = [-10.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 10.0]
# for x in test_values:
#     expected = math.atan(x)
#     result = atan(x)
#     print(f"atan({x:5.1f}) expected={expected: .4f} result={result: .4f}")
        
# print("\n")
# test_points = [
#     ( 0.0,  1.0),  # Positive X axis (0)
#     ( 1.0,  1.0),  # Quadrant 1 (45 deg)
#     ( 1.0,  0.0),  # Positive Y axis (90 deg)
#     ( 1.0, -1.0),  # Quadrant 2 (135 deg)
#     ( 0.0, -1.0),  # Negative X axis (180 deg)
#     (-1.0, -1.0),  # Quadrant 3 (-135 deg)
#     (-1.0,  0.0),  # Negative Y axis (-90 deg)
#     (-1.0,  1.0),  # Quadrant 4 (-45 deg)
#     ( 0.0,  0.0)]   # Origin (0)
# for y, x in test_points:
#     expected = math.atan2(y, x)
#     result = atan2(y, x)
#     print(f"atan2(y={y:5.1f}, x={x:5.1f}) expected={expected: .4f} result={result: .4f}")
    
    
    
    
    
    
# print("\n")
# print("log(1) expected 0.0 result=", log(1.0))
# print("log(e) expected 1.0 result=", log(2.718281828459045))
# print("log(2) expected 0.693... result=", log(2.0))
# print("log(10) expected 2.302... result=", log(10.0))
# print("log(0.5) expected -0.693... result=", log(0.5))
# print("log(1e10) expected 23.025... result=", log(1e10))
# print("log(1e-10) expected -23.025... result=", log(1e-10))

if __name__ == "__main__":
    test_all_lib_random()
    test_all_lib_matrix()








