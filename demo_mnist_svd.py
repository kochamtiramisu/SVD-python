# This demo script runs SVD on the mnist_train.csv then reconstructs the data using a limited KEEP number.
# Then a 3 layer MLP network is trained on the reconstructed data.

from lib_csv import *
from lib_svd import *
from lib_matrix import *
from lib_network import *
from lib_bmp import *

N_TRAIN = 100 # training samples to load eg. 300
N_TEST = 1000 # test samples used for final accuracy eg. 1000
KEEP = 30 # number of singular values kept in reconstruction eg. 30

print("Loading MNIST Data...")
train_raw = load_csv('mnist_train.csv')[:N_TRAIN]
test_data = load_csv('mnist_test.csv')[:N_TEST]
print(f"Loaded {len(train_raw)} train, {len(test_data)} test images.")

# Split inputs (data) and targets (labels)
train_inputs = [x for x, y in train_raw]
train_targets = [y for x, y in train_raw]

print(f"\nRunning SVD on {N_TRAIN} training images...")
U, S, Vt = svd(train_inputs)

# Keep top-KEEP components
U_kept = [row[:KEEP] for row in U]
S_kept = S[:KEEP]
Vt_kept = Vt[:KEEP]

print(f"Reconstructing training images from top {KEEP} components...")
reconstructed = matrix_multiply(matrix_multiply(U_kept, matrix_diagonal(S_kept)),Vt_kept)

# We do not store 'U_k' 'S_k' 'Vt_k' as we reconstruct the matrix.
# The compression report shows what the stored data would take up if it was stored.
svd_report_compression(N_TRAIN, 784, KEEP, channel_count=1)



# Convert back to the original CSV format: label + 0-255px ints.
print(f"\nWriting reconstructed training set to mnist_train_reconstructed.csv...")
rows_to_write = []
for i in range(len(reconstructed)):
    label = train_targets[i].index(1.0)
    pixel_strings = []
    for value in reconstructed[i]:
        clipped = max(0, min(255, int(round(value * 255))))
        pixel_strings.append(str(clipped))
    rows_to_write.append([str(label)] + pixel_strings)
    
write_csv('mnist_train_reconstructed.csv', rows_to_write)
print(f"Wrote {len(rows_to_write)} rows.")




# Create 2 images showing the compression graphically

print("\nBuilding a 10x10 image to show compression artifacts...")
GRID_COLS = 10
GRID_ROWS = 10
IMG_SIZE = 28
IMAGE_GRID_W = GRID_COLS * IMG_SIZE   # 280
IMAGE_GRID_H = GRID_ROWS * IMG_SIZE   # 280
# Load first 100 entries from both CSVs
original_raw = load_csv('mnist_train.csv')[:GRID_COLS*GRID_ROWS]
reconstructed_raw = load_csv('mnist_train_reconstructed.csv')[:GRID_COLS*GRID_ROWS]
# Build the two image_grids
original_image_grid = bmp_stitch_image_grid(original_raw, IMAGE_GRID_W, IMAGE_GRID_H)
reconstructed_image_grid = bmp_stitch_image_grid(reconstructed_raw, IMAGE_GRID_W, IMAGE_GRID_H)

red_o, green_o, blue_o = image_grid_to_rgb_channels(original_image_grid)
red_r, green_r, blue_r = image_grid_to_rgb_channels(reconstructed_image_grid)

bmp_save('mnist_train.bmp', red_o, green_o, blue_o, IMAGE_GRID_W, IMAGE_GRID_H)
bmp_save('mnist_train_reconstructed.bmp', red_r, green_r, blue_r, IMAGE_GRID_W, IMAGE_GRID_H)
print("Saved mnist_train.bmp and mnist_train_reconstructed.bmp ({IMAGE_GRID_W}x{IMAGE_GRID_H})")




# TRAIN ON RECONSTRUCTED, TEST ON ORIGINAL

print("\nLoading reconstructed training data for network training...")
training_data = load_csv('mnist_train_reconstructed.csv')
print(f"Loaded {len(training_data)} reconstructed training and {len(test_data)} test images.")

network = network_initialize([784, 30, 10])

print("Starting training...")
sgd(
    network,
    training_data,
    epochs=30,
    mini_batch_size=10,
    learning_rate=3.0,
    test_data=test_data
)
