from lib_network import *
from lib_csv import *

print("Loading MNIST Data...")
# Using a subset (5000 train, 1000 test) to keep pure-Python runtime reasonable
training_data = load_csv('mnist_train.csv')[:5000]
test_data = load_csv('mnist_test.csv')[:1000]
print(f"Loaded {len(training_data)} training and {len(test_data)} test images.")

# Network: 784 inputs (28x28), 30 hidden neurons, 10 outputs (digits 0-9)
network = network_initialize([784, 30, 10])

print("Starting training...")
sgd(
    network, 
    training_data, 
    epochs=3, 
    mini_batch_size=10, 
    learning_rate=3.0, 
    test_data=test_data
)
