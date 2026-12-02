from lib_svd import *
from lib_bmp import *
 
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

pi = 3.141592653589793
print("\n")
print("sin(0) expected 0.0 result=", sin(0.0))
print("sin(pi/2) expected 1.0 result=", sin(pi / 2))
print("sin(pi) expected 0.0 result=", sin(pi))
print("sin(-pi/2) expected -1.0 result=", sin(-pi / 2))
print("sin(3pi/2) expected -1.0 result=", sin(3 * pi / 2))
print("sin(2pi) expected 0.0 result=", sin(2 * pi))
print("cos(0) expected 1.0 result=", cos(0.0))
print("cos(pi/2) expected 0.0 result=", cos(pi / 2))
print("cos(pi) expected -1.0 result=", cos(pi))
print("cos(-pi/2) expected 0.0 result=", cos(-pi / 2))
print("cos(3pi/2) expected 0.0 result=", cos(3 * pi / 2))
print("cos(2pi) expected 1.0 result=", cos(2 * pi))
print("tan(0) expected 0.0 result=", tan(0.0))
print("tan(pi/4) expected 1.0 result=", tan(pi / 4))
print("tan(-pi/4) expected -1.0 result=", tan(-pi / 4))
print("tan(pi) expected 0.0 result=", tan(pi))
print("atan(0) expected 0.0 result=", atan(0.0))
print("atan(1) expected 0.785... result=", atan(1.0))
print("atan(-1) expected -0.785... result=", atan(-1.0))
print("atan(1e10) expected 1.570... result=", atan(1e10))
print("atan2(1,1) expected 0.785... result=", atan2(1.0, 1.0))
print("atan2(1,-1) expected 2.356... result=", atan2(1.0, -1.0))
print("atan2(-1,-1) expected -2.356... result=", atan2(-1.0, -1.0))
print("atan2(-1,1) expected -0.785... result=", atan2(-1.0, 1.0))
print("atan2(1,0) expected 1.570... result=", atan2(1.0, 0.0))
print("atan2(-1,0) expected -1.570... result=", atan2(-1.0, 0.0))
print("log(1) expected 0.0 result=", log(1.0))
print("log(e) expected 1.0 result=", log(2.718281828459045))
print("log(2) expected 0.693... result=", log(2.0))
print("log(10) expected 2.302... result=", log(10.0))
print("log(0.5) expected -0.693... result=", log(0.5))
print("log(1e10) expected 23.025... result=", log(1e10))
print("log(1e-10) expected -23.025... result=", log(1e-10))










