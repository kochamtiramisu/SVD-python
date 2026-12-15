# SVD-python

A 100% pure Python implementation of the **Singular Value Decomposition (SVD)** algorithm, with no libraries. This project focuses on compressing images from the **MNIST** dataset and evaluating how information loss affects the classification accuracy of a custom-built AI model.

## What is this?

The goal of this project is to build a complete, end-to-end data processing and evaluation pipeline from the ground up:
1. **Custom Linear Algebra:** A matrix decomposition engine implementing SVD via the **Jacobi method**.
2. **Data Compression:** Dimensionality reduction of digit images stored in CSV format while preserving their core visual features.
3. **Custom AI Evaluation:** A comparative benchmark measuring the prediction accuracy of a custom-built AI model on original (uncompressed) data versus SVD-compressed data.

## How does it work?

The program executes the following pipeline:

1. **Data Ingestion (CSV):** The application parses CSV files containing flattened pixel matrices from the MNIST dataset.
2. **SVD Decomposition (Jacobi Method):**
   * Eigenvalues and eigenvectors are computed for the input matrices using the iterative **Jacobi rotation method**.
   * Based on these results, the program constructs the $U$, $\Sigma$ (singular values), and $V^T$ matrices.
3. **Compression (Low-Rank Approximation):** The program discards the smallest singular values (retaining only the top $k$ components) to generate and output a compressed representation of the data.
4. **Testing & Benchmarking on Custom AI:**
   * A custom AI model (also written without external ML libraries) is trained and evaluated on both the uncompressed and compressed datasets.
   * The system outputs a comparison (e.g., prediction accuracy vs. compression ratio) demonstrating how aggressively the data can be compressed before degrading pattern recognition performance.

## Tech Stack & Constraints

* **Language:** Python 3.x
* **Dependencies:** None (used only for function testing).
* **Dataset:** MNIST (in CSV format).

## Project Structure

All mathematical and matrix operations were built from scratch and organized into modular libraries:
```text
├── lib_math.py          # Low-level scalar math operations (pure Python)
├── lib_matrix.py        # Matrix operations built on custom math routines
├── lib_jacobi.py        # Jacobi-based decomposition / SVD compression logic
├── lib_network.py       # Custom neural network implementation
├── lib_random.py        # Custom pseudo-random number utilities
├── lib_csv.py           # CSV dataset parsing and output handling
├── lib_bmp.py           # BMP image handling utilities
├── demo_mnist.py        # Demo running the pipeline/AI workflow on MNIST data
├── demo_mnist_svd.py    # Demo focused on SVD compression on MNIST and AI comparison
├── demo_testing.py      # Verification script using external libraries (not required to run demos)
└── mnist_main.zip       # Directory for MNIST CSV files (and optional BMP assets)
```

## Getting Started

1. Clone the repository:
   ```bash
   git clone [https://github.com/kochamtiramisu/SVD-python.git](https://github.com/kochamtiramisu/SVD-python.git)
   cd SVD_python
