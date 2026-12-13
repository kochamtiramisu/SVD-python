from lib_svd import *
from lib_bmp import *
from lib_random import *
 
# Matrix testing:
M1=[[1,2],[3,4]]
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
print("matrix_diagonal([1,2,3,4])",matrix_diagonal([1,2,3,4]))

# Random testing:
print("\n")
for i in range(10):
   print("random(): ",random())
for i in range(10):
   print("random_uniform():",random_uniform())
for i in range(10):
   print("random_gaussian():",random_gaussian())
   
# Jacobi testing:
print("\n")
M1 = [[1,2],[3,4]]
ATA = matrix_multiply(matrix_transpose(M1), M1)   # [[10,14],[14,20]] is symmetric 
e, E = jacobi(ATA)
print(jacobi_check(ATA, e, E)) 

# TODO: na MNIST pokaz jak dziala klasyfikator
# TODO: assert





# SVT:
A = [[1.0, 2.0],
     [3.0, 4.0],
     [5.0, 6.0]]
U, S, Vt = svd(A)
print("\n")
print("U:", U)
print("S:", S)
print("Vt:", Vt)
# rebuild check
recon = matrix_multiply(matrix_multiply(U, matrix_diagonal(S)), Vt)
error = max(abs(recon[i][j] - A[i][j]) for i in range(len(A)) for j in range(len(A[0])))
print("reconstruction error:", error)   # should be ~1e-15




import math
pi = 3.141592653589793
for i in range(-32, 33):
    angle = i * (math.pi / 8.0)
    expected = math.sin(angle)
    result = sin(angle)
    print(f"sin({i}pi/8) expected={expected: .4f} result={result: .4f}")
    
print("\n")
for i in range(-32, 33):
    angle = i * (math.pi / 8.0)
    expected = math.cos(angle)
    result = cos(angle)
    print(f"cos({i}pi/8) expected={expected: .4f} result={result: .4f}")
    
print("\n")
for i in range(-32, 33):
    angle = i * (math.pi / 8.0)
    expected = math.tan(angle)
    result = tan(angle)
    print(f"tan({i}pi/8) expected={expected: .4f} result={result: .4f}")
    
print("\n")
test_values = [-10.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 10.0]
for x in test_values:
    expected = math.atan(x)
    result = atan(x)
    print(f"atan({x:5.1f}) expected={expected: .4f} result={result: .4f}")
        
print("\n")
test_points = [
    ( 0.0,  1.0),  # Positive X axis (0)
    ( 1.0,  1.0),  # Quadrant 1 (45 deg)
    ( 1.0,  0.0),  # Positive Y axis (90 deg)
    ( 1.0, -1.0),  # Quadrant 2 (135 deg)
    ( 0.0, -1.0),  # Negative X axis (180 deg)
    (-1.0, -1.0),  # Quadrant 3 (-135 deg)
    (-1.0,  0.0),  # Negative Y axis (-90 deg)
    (-1.0,  1.0),  # Quadrant 4 (-45 deg)
    ( 0.0,  0.0)]   # Origin (0)
for y, x in test_points:
    expected = math.atan2(y, x)
    result = atan2(y, x)
    print(f"atan2(y={y:5.1f}, x={x:5.1f}) expected={expected: .4f} result={result: .4f}")
    
    
    
    
    
    
print("\n")
print("log(1) expected 0.0 result=", log(1.0))
print("log(e) expected 1.0 result=", log(2.718281828459045))
print("log(2) expected 0.693... result=", log(2.0))
print("log(10) expected 2.302... result=", log(10.0))
print("log(0.5) expected -0.693... result=", log(0.5))
print("log(1e10) expected 23.025... result=", log(1e10))
print("log(1e-10) expected -23.025... result=", log(1e-10))










