# `import *` may cause issues later
from lib_matrix import * 
from lib_random import *
from lib_jacobi import *
 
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

# Random testing:
for i in range(10):
   print("random(): ",random())
for i in range(10):
   print("random_uniform():",random_uniform())
for i in range(10):
   print("random_gaussian():",random_gaussian())
   
# Jacobi testing:
M1 = [[1,2],[3,4]]
ATA = matrix_multiply(matrix_transpose(M1), M1)   # [[10,14],[14,20]] is symmetric 
e, E = jacobi(ATA)
print(jacobi_check(ATA, e, E)) 

# TODO: na MNIST pokaz jak dziala klasyfikator
# TODO: assert















