from lib_math import *
from lib_matrix import *
from lib_random import *
# Nielsen book based 

# all slop btw
def network_initialize(sizes):
    network = {}
    biases = []
    for layer_size in sizes[1:]:
        layer_bias = []
        for _ in range(layer_size):
            layer_bias.append([random_gaussian()])
        biases.append(layer_bias)
        
    weights = []
    for i in range(len(sizes) - 1):
        current_layer_size = sizes[i + 1]  # e.g., 30
        previous_layer_size = sizes[i]     # e.g., 784
        
        weight_matrix = []
        for _ in range(current_layer_size):      # 30 rows
            row = []
            for _ in range(previous_layer_size): # 784 columns
                row.append(random_gaussian())
            weight_matrix.append(row)
        weights.append(weight_matrix)
        
    network["sizes"] = sizes
    network["biases"] = biases
    network["weights"] = weights
    return network


def feedforward(network, input_vector):
    activation = input_vector
    for b, w in zip(network["biases"], network["weights"]):
        # USE LIB_MATH FOR MATRIX MATH AND SIGMOID
        weighted_input = matrix_matvec(w, activation)
        z = vector_add(weighted_input, b)
        activation = vector_sigmoid(z)
    return activation


def backprop(network, input_vector, target_vector):
    # Returns a tuple of gradient vectors and gradient matrices
    nabla_b = []
    for b in network["biases"]:
        nabla_b.append([[0.0] for _ in range(len(b))])
        
    nabla_w = []
    for w in network["weights"]:
        zeros_matrix = []
        for _ in range(len(w)):
            zeros_matrix.append([0.0 for _ in range(len(w[0]))])
        nabla_w.append(zeros_matrix)

    # 1. FEEDFORWARD
    activation = input_vector
    activations = [input_vector]
    zs = []
    
    for b, w in zip(network["biases"], network["weights"]):
        ### Add these two lines to debug:
        ###print("Weight matrix shape:", len(w), "rows x", len(w[0]), "columns")
        ###print("Activation vector length:", len(activation))
        
        z = vector_add(matrix_matvec(w, activation), b)
        zs.append(z)
        activation = vector_sigmoid(z)
        activations.append(activation)

    # 2. BACKWARD PASS
    # Calculate output error
    delta = vector_hadamard(
        vector_subtract(activations[-1], target_vector),
        vector_sigmoid_prime(zs[-1])
    )
    nabla_b[-1] = delta
    nabla_w[-1] = outer_product(delta, activations[-2])

    # Propagate error backward
    for layer_index in range(2, len(network["sizes"])):
        z = zs[-layer_index]
        sp = vector_sigmoid_prime(z)
        
        w_transpose = matrix_transpose(network["weights"][-layer_index + 1])
        delta = vector_hadamard(matrix_matvec(w_transpose, delta), sp)
        
        nabla_b[-layer_index] = delta
        nabla_w[-layer_index] = outer_product(delta, activations[-layer_index - 1])

    return nabla_b, nabla_w


def update_mini_batch(network, mini_batch, learning_rate):
    nabla_b = []
    for b in network["biases"]:
        nabla_b.append([[0.0] for _ in range(len(b))])
        
    nabla_w = []
    for w in network["weights"]:
        zeros_matrix = []
        for _ in range(len(w)):
            zeros_matrix.append([0.0 for _ in range(len(w[0]))])
        nabla_w.append(zeros_matrix)

    # Accumulate gradients
    for input_vector, target_vector in mini_batch:
        delta_nabla_b, delta_nabla_w = backprop(network, input_vector, target_vector)
        
        for i in range(len(nabla_b)):
            nabla_b[i] = vector_add(nabla_b[i], delta_nabla_b[i])
            for row in range(len(nabla_w[i])):
                for col in range(len(nabla_w[i][0])):
                    nabla_w[i][row][col] += delta_nabla_w[i][row][col]

    # Apply gradient descent
    step = learning_rate / len(mini_batch)
    for i in range(len(network["weights"])):
        # FIX: Use matrix_sub for weights (they are matrices)
        network["weights"][i] = matrix_subtract(
            network["weights"][i],
            matrix_scalar_multiply(nabla_w[i], step)
        )
        # Use vector_sub for biases (they are column vectors)
        network["biases"][i] = vector_subtract(
            network["biases"][i],
            vector_scalar_multiply(nabla_b[i], step)
        )


def evaluate(network, test_data):
    correct = 0
    for input_vector, target_vector in test_data:
        output = feedforward(network, input_vector)
        
        predicted_digit = 0
        max_output = output[0][0]
        for i in range(1, len(output)):
            if output[i][0] > max_output:
                max_output = output[i][0]
                predicted_digit = i
                
        actual_digit = target_vector.index([1.0])
        
        if predicted_digit == actual_digit:
            correct += 1
    return correct


def sgd(network, training_data, epochs, mini_batch_size, learning_rate, test_data=None):
    for epoch in range(epochs):
        
        # MANUAL SHUFFLE USING LIB_RANDOM
        for i in range(len(training_data) - 1, 0, -1):
            j = random_ranged(0, i)
            training_data[i], training_data[j] = training_data[j], training_data[i]
        
        mini_batches = []
        for i in range(0, len(training_data), mini_batch_size):
            mini_batches.append(training_data[i:i + mini_batch_size])
            
        for mini_batch in mini_batches:
            update_mini_batch(network, mini_batch, learning_rate)
            
        if test_data:
            score = evaluate(network, test_data)
            print(f"Epoch {epoch}: {score} / {len(test_data)}")
        else:
            print(f"Epoch {epoch} complete")
