# This code is based on Nielsen's book:
# https://nielsensdeeplearningbook.org/book/chap2

from lib_math import *
from lib_matrix import *
from lib_random import *



# slop 
def network_initialize(sizes):
    network = {}

    # Biases: standard for sigmoid nets is 0.0 (not random)
    biases = []
    for layer_size in sizes[1:]:
        biases.append([0.0] * layer_size)

    weights = []
    for i in range(len(sizes) - 1):
        # 'current_layer_size' is now 'fan_out'
        # 'previous_layer_size' is now 'fan_in'
        fan_in  = sizes[i]
        fan_out = sizes[i + 1]
        
        # https://en.wikipedia.org/wiki/Weight_initialization:
        # "Xavier initialization" σ = sqrt(2/(fan_in+fan_out)):
        sigma = (2.0 / (fan_in + fan_out)) ** 0.5

        weight_matrix = []
        for _ in range(fan_out):
            row = []
            for _ in range(fan_in):
                row.append(random_gaussian_fast(sigma))
            weight_matrix.append(row)
        weights.append(weight_matrix)

    network["sizes"] = sizes
    network["biases"] = biases
    network["weights"] = weights
    return network

# slop
def feedforward(network, input_vector):
    activation = input_vector
    for b, w in zip(network["biases"], network["weights"]):
        # matrix_matvec returns a flat 1D list
        weighted_input = matrix_matvec(w, activation)
        
        # Add bias (flat list addition)
        z = []
        for i in range(len(weighted_input)):
            z.append(weighted_input[i] + b[i])
            
        # Apply sigmoid
        activation = []
        for val in z:
            activation.append(sigmoid(val))
            
    return activation

# slop
def backprop(network, input_vector, target_vector):
    nabla_b = []
    for b in network["biases"]:
        nabla_b.append([0.0 for _ in range(len(b))])
        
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
        weighted_input = matrix_matvec(w, activation)
        z = []
        for i in range(len(weighted_input)):
            z.append(weighted_input[i] + b[i])
        zs.append(z)
        
        activation = []
        for val in z:
            activation.append(sigmoid(val))
        activations.append(activation)

    # 2. BACKWARD PASS
    delta = []
    for i in range(len(activations[-1])):
        error = activations[-1][i] - target_vector[i]
        delta.append(error * sigmoid_prime(zs[-1][i]))
        
    nabla_b[-1] = delta
    nabla_w[-1] = outer_product(delta, activations[-2])

    for layer_index in range(2, len(network["sizes"])):
        z = zs[-layer_index]
        sp = [sigmoid_prime(val) for val in z]
        
        w_transpose = matrix_transpose(network["weights"][-layer_index + 1])
        delta_next = matrix_matvec(w_transpose, delta)
        
        delta = []
        for i in range(len(delta_next)):
            delta.append(delta_next[i] * sp[i])
            
        nabla_b[-layer_index] = delta
        nabla_w[-layer_index] = outer_product(delta, activations[-layer_index - 1])

    return nabla_b, nabla_w






def update_mini_batch(network, mini_batch, learning_rate):
    nabla_b = []
    for b in network["biases"]:
        nabla_b.append([0.0 for _ in range(len(b))])
        
    nabla_w = []
    for w in network["weights"]:
        zeros_matrix = []
        for _ in range(len(w)):
            zeros_matrix.append([0.0 for _ in range(len(w[0]))])
        nabla_w.append(zeros_matrix)

    for input_vector, target_vector in mini_batch:
        delta_nabla_b, delta_nabla_w = backprop(network, input_vector, target_vector)
        
        for i in range(len(nabla_b)):
            for j in range(len(nabla_b[i])):
                nabla_b[i][j] += delta_nabla_b[i][j]
            for j in range(len(nabla_w[i])):
                for k in range(len(nabla_w[i][j])):
                    nabla_w[i][j][k] += delta_nabla_w[i][j][k]

    step = learning_rate / len(mini_batch)
    for i in range(len(network["weights"])):
        for j in range(len(network["weights"][i])):
            for k in range(len(network["weights"][i][j])):
                network["weights"][i][j][k] -= step * nabla_w[i][j][k]
                
        for j in range(len(network["biases"][i])):
            network["biases"][i][j] -= step * nabla_b[i][j]






def evaluate(network, test_data):
    correct = 0
    for input_vector, target_vector in test_data:
        output = feedforward(network, input_vector)
        
        predicted_digit = 0
        max_output = output[0]
        for i in range(1, len(output)):
            if output[i] > max_output:
                max_output = output[i]
                predicted_digit = i
                
        actual_digit = target_vector.index(1.0)
        
        if predicted_digit == actual_digit:
            correct += 1
    return correct

def sgd(network, training_data, epochs, mini_batch_size, learning_rate, test_data=None):
    for epoch in range(epochs):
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
