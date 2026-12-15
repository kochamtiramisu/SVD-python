# SVD-python

A 100% pure Python implementation of the **Singular Value Decomposition (SVD)** algorithm, with no libraries. This project focuses on compressing images from the **MNIST** dataset and evaluating how information loss affects the classification accuracy of a written from scratch neural network.

![Comparison](COMPARISON.png)   

## What is this?

The goal of this project is to build a complete, end-to-end data processing and evaluation pipeline from the ground up:
1. **Custom Linear Algebra:** A matrix decomposition engine implementing SVD via the **Jacobi method**.
2. **Data Compression:** Dimensionality reduction of digit images stored in CSV format while preserving their core visual features.
3. **AI Evaluation:** A comparative benchmark measuring the prediction accuracy of an neural network on original (uncompressed) data versus SVD-compressed data.

## SVD (Singular Value Decomposition)

SVD factors any matrix into three simpler matrices multiplied together:

    A = U · Σ · Vᵀ

- **U** — left directions: how rows vary
- **Σ** — singular values: how important each direction is, sorted largest → smallest
- **Vᵀ** — right directions: how columns vary

The first singular value + its two directions capture the strongest pattern in the
matrix; the second captures the next strongest, and so on. Most real data has far
fewer meaningful directions than rows or columns, so keeping only the top `k` and
discarding the rest yields the closest possible smaller-rank approximation to the
original matrix.

**In one sentence:** SVD finds the directions of greatest variation in a matrix,
ranked by importance — letting you compress, denoise, or analyze the data by
keeping only the most significant ones

## Neural Network

A from-scratch implementation of a **Multi-Layer Perceptron (MLP)**, following the
architecture and derivation in Michael Nielsen's *Neural Networks and Deep Learning*
(Chapter 2: "How the backpropagation algorithm works").

**Architecture** — 3 layers, fully connected:

    784 inputs  →  30 hidden neurons  →  10 outputs
    (28×28 pixels)    (sigmoid)           (one per digit 0–9)

**Forward propagation** — the network makes a guess by pushing the input through
the layers. Each neuron computes a weighted sum of its inputs, adds a bias, and
applies the sigmoid activation:

    z = W·a + b
    a = σ(z)

The 10 output values are the network's confidence that the image is each digit.

**Backpropagation** — the network learns by assigning blame for its mistakes.
Using Nielsen's four fundamental equations, the error at the output layer is
propagated backward through the network via the chain rule. Each weight and bias
receives a **gradient** — a number saying how much changing it would affect the
error. Backprop computes all of these in one backward pass.

**Training** — stochastic gradient descent (SGD) with mini-batches. The gradients
are averaged over a small batch of images, and every parameter is nudged slightly
in the direction that reduces the error:

    w ← w − η · ∇w

**Weight initialization** — Xavier normal: `σ = sqrt(2 / (fan_in + fan_out))` per
layer, keeping pre-activations in the linear region of the sigmoid so gradients
flow from the first step. Biases start at 0.

**Inputs** — MNIST digits as flat 784-element vectors (pixel values normalized to
[0, 1]), one-hot 10-element target vectors.

**Implemented here from scratch** in pure Python (no numpy): matrix operations,
sigmoid, forward pass, backprop, SGD, and weight initialization — all using the
hand-written math library (`lib_math`, `lib_matrix`, `lib_random`).

## Tech Stack & Constraints

* **Language:** Python 3.x
* **Dependencies:** None (used only for function testing).
* **Dataset:** MNIST (in CSV format).

## Project Structure

All mathematical and matrix operations were built from scratch and organized into modular libraries:
```text
├── lib_math.py          # Math apprimations
├── lib_matrix.py        # Matrix operations
├── lib_jacobi.py        # Jacobi-based decomposition
├── lib_svd.py           # SVD
├── lib_network.py       # Custom neural network implementation
├── lib_random.py        # Custom pseudo-random number utilities
├── lib_csv.py           # CSV I/O
├── lib_bmp.py           # BMP image handling utilities
├── demo_mnist.py        # 
├── demo_mnist_svd.py    # 
└── demo_testing.py      # Verification script using external libraries as a benchmark.
```


# Fixes and optimizations

A running log of bugs caught, design mistakes corrected, and performance work applied across `lib_math`, `lib_matrix`, `lib_random`, `lib_svd`, and `lib_network`.

---

## Jacobi eigensolver

### Correctness

- **`tangent_value` formula was wrong — `p/d` instead of `p²/d`.** The eigenvalue correction per the Wikipedia pseudocode is `t := p²/d`, not `p/d`. With `p/d` the correction was ~1 (vs. diagonal entries ~10⁶), so `e[k]` never moved, `changed` flags never flipped, `state` stayed frozen at `n`, and every rotation was a non-optimal 45°. This was the primary cause of the "runs forever, never converges" symptom.
- **`half_difference` must read `eigenvalues`, not the matrix diagonal.** The matrix diagonal `A[k][k]` is set once at init and never updated — `jacobi_update` only updates the `eigenvalues` array. Reading the matrix diagonal gave a constant `half_difference`, so the rotation angle never adapted.
- **`jacobi_rotate` mirror writes removed.** A mid-debugging iteration added symmetric mirroring (`A[l][k] = new_kl`, `A[j][i] = new_ij`) inside `rotate`. The three rotate loops in the main loop already cover every upper-triangle cell exactly once; the mirror writes double-wrote lower-triangle cells and re-broke convergence. Reverted to the 2-cell version.
- **Tolerance-based settling in `jacobi_update`.** Original check `old == old + t` never triggers for meaningful `t`. Replaced with `tol = 1e-8 * max(1.0, abs(old))` so "no change" is decided relative to the eigenvalue magnitude. Without this, `state` never drops to 0 for small eigenvalues (`e ≈ 0.01` requires `t < 2e-18` — unreachable).
- **`p == 0.0` termination guard** (Wikipedia Note 6). The original algorithm loops forever on diagonal matrices because no eigenvalue ever changes. Early-exit when the largest off-diagonal is exactly zero.
- **`maxind` last-row guard.** Original `m := k+1` is out of range when `k == n-1`. Returns `k` (sentinel) for the last row.
- **Size-scaled iteration cap.** Was hardcoded at 500 — hopeless for 300×300 (needs ~135k). Replaced with `max(50000, 3 * n*(n-1)//2)`.
- **Pivot-based early exit.** Exit when `abs(p) < 1e-8 * max(abs(e))` — skips the denormal-scale spinning (p went down to `6.5e-318` in one observed run) and catches pathological cases where `state` never drops.

### Performance

- **`ind` recompute optimization.** The main loop recomputed `maxind(i)` for all `n` rows every iteration — `O(n²)` per rotation, dominating the cost. Changed to recompute only rows `k` and `l` (the only rows whose maxind pointer could have been disturbed). **14 min → 6 min** on 300×300.
- **Adaptive progress frequency** `print_every = max(500, (n*n)//50)` — big matrices print rarely, small matrices not at all. Avoids drowning the log.

### Structure

- **De-nested the helpers.** `maxind`, `update`, `rotate` moved out of `jacobi` to top level (`jacobi_maxind`, `jacobi_update`, `jacobi_rotate`). `changed_count` updates now use the return value of `jacobi_update` (returns −1/0/+1) instead of `nonlocal state`. Matches the Wikipedia pseudocode's procedure structure.
- **Verbose variable names.** `A → working_matrix`, `ind → largest_offdiagonal_indices`, `changed → changed_flags`, `state → changed_count`, `m → best_row_index`, `p → pivot_value`, `y → half_difference`, `d → distance_value`, `r → radius_value`, `c → cosine_value`, `s → sine_value`, `t → tangent_value`.

---

## SVD

- **Small-matrix branch.** For an `m × n` matrix with `m < n` (e.g. `20 × 784`), the original code computed `AᵀA` which is `784 × 784` — 96% of the decomposition was on rank-deficient garbage. Switched to `AAᵀ` (small) when `m ≤ n`. Jacobi matrix went from **784×784 to 20×20** — a ~24-billion-op reduction.
  - `AAᵀ` branch: eigenvectors give `U` directly; `Vt = diag(S)⁻¹ · Uᵀ · A` (cheap derivation).
  - `AᵀA` branch: eigenvectors give `V`; `U = A · V · diag(S)⁻¹` (original path, unchanged for `m > n`).
- **`jacobi_sort_descending` removed.** Sorting is now inlined into `svd` using the Wikipedia Note 3 selection sort — sorts eigenvalues descending and reorders eigenvector columns to match.
- **`sqrt_safe` clamping.** Rounding can make zero eigenvalues come out as `-1e-16`; `sqrt` crashes. `sqrt_safe` clamps negatives to 0 before square-rooting.

---

## Matrix operations

- **`matrix_multiply` — removed ragged-row check.** The `for row in M1: if len(row) != cols` scan was `O(rows)` per call, dominating the actual multiply cost for small matrices. Removed on the assumption that all internally-produced matrices are well-formed. Also precomputed `rows_M1 / cols_M1 / rows_M2 / cols_M2` instead of re-reading `len()` at loop edges.
- **`matrix_matvec` — reverted column-vector change.** A mid-debugging iteration changed `matrix_matvec` to expect column vectors `[[x]]` and return them — fixing the neural network but breaking SVD (which passes flat `[x]` lists). Reverted to flat-list semantics; rewrote the neural network to use flat vectors instead.
- **`matrix_transpose` — dimension order was swapped.** `matrix_of_zeros(row_count, col_count)` creates `row_count × col_count`, but `transposed[col][row]` indexes it as `col_count × row_count`. Fixed by swapping the arguments to `matrix_of_zeros(col_count, row_count)`.
- **`matrix_dot_multiplication` ≠ `matrix_scalar_multiply`.** Conflating these caused a `TypeError` during network training. `dot_multiplication` is element-wise between two matrices; `scalar_multiply` takes one matrix and one float. They cannot substitute for each other.
- **`matrix_sub` added** to `lib_matrix` — weight updates were using `vector_sub`, which stripped `30 × 784` weight matrices down to `30 × 1` (dropping 783 columns per update). This was silently shrinking the weight matrices every batch.

---

## PRNG (`lib_random`)

- **`random_uniform` — precomputed reciprocal.** Was `(random() + 1) / (random_mask + 1)` — a division every call, plus `random_mask + 1` recomputed every call. Changed to `(random() + 1) * INV_MASK` with `INV_MASK = 1.0 / (random_mask + 1)` at module level. Multiplication replaces division.
- **32-bit → 64-bit mask — free accuracy gain.** In Python, all ints are heap-allocated BigInt objects; `& 0xFFFF` and `& 0xFFFFFFFFFFFFFFFF` take the same time. Larger mask = longer PRNG period (2⁶⁴−1 vs 2³²−1), which matters for neural network weight initialization (500,000+ weights per epoch). 500,000 weights with 2¹⁶ period → repeats 7× per epoch → gradient descent fails to converge. **No speed cost, significant accuracy gain.**
- **`random_gaussian` → `random_gaussian_fast`.** The 12-sum Irwin-Hall version (12 `random()` calls + 12-term loop) was replaced with 4-byte extraction (1 `random()` call + 4 shifts/masks, sum of 4 uniform bytes, kurtosis 2.7). **266–411 μs → 44–67 μs per call.**
  - `-510` offset: mean of 4 uniform bytes (0..255) is `4 × 127.5 = 510`. Subtracting centers the distribution at 0.
  - `SCALE = sqrt(3) / 256` normalizes to std = 1.
- **`random_gaussian_fast(sigma=1.0)` — sigma parameter added.** Multiplies the normalized output by `sigma`. Used with Xavier scaling: `sigma = sqrt(2 / (fan_in + fan_out))` per layer.

---

## Neural network

- **Xavier initialization.** Weights were initialized with `σ = 1.0`. For a `784 → 30` layer, pre-activations have magnitude `~√784 · 1 = 28`, pushing sigmoid into saturation (`σ'(z) ≈ 0`) and killing gradients. Xavier: `σ = sqrt(2 / (fan_in + fan_out)) = 0.05` for the input layer, `0.22` for the hidden layer. Pre-activations now `~1.4` → sigmoid in linear region → gradients flow.
  - **Result:** 30 epochs at 610/1000 → **5 epochs at 659/1000**. Epoch 1 jumped from 381 to 531.
- **Biases initialized to 0.** Was calling `random_gaussian()` for biases too. Standard for sigmoid networks; random biases add noise to pre-activations that Xavier is specifically trying to control.
- **Flat 1D vectors throughout.** Rewrote the entire network after discovering column-vector vs flat-list mismatch with `matrix_matvec`. All vectors (activations, biases, deltas, targets) are now `list[float]`, not `list[list[float]]`.
- **`update_mini_batch` uses `matrix_sub` for weights.** Was using `vector_sub`, which treats its second operand as a column vector and strips the matrix to its first column. Silent corruption of weight shapes every batch.
- **Weight init speed.** After switching to `random_gaussian_fast` (1 call instead of 12), network initialization went from minutes to ~4 seconds.

---

## Math library

- **`log` removed.
- **`sin`/`cos` quadrant dispatch — four tags instead of two.** The `[−π, π] → [−π/2, π/2]` fold with a single `reflected` flag lost the sign flip for `cos` (`cos(π − x) = −cos(x)`, but `sin(π − x) = sin(x)` — different signs, different kernels). Fixed by restoring the `[−π/4, π/4]` fold with **four** quadrant tags:
  - 0: no fold (sin→sin, cos→cos)
  - 1: `π − x` fold (sin→sin, cos→−cos)
  - 2: `π/2 − x` fold (sin→cos, cos→sin)
  - 3: `−π − x` fold (sin→−sin, cos→−cos)
  - 4: `−π/2 − x` fold (sin→−cos, cos→sin)
- **`tan` — reduced to `sin(angle) / cos(angle)`.** The separate quadrant table for `tan` did not match the `sin`/`cos` tables (quadrant 1 swapped kernels incorrectly, computing `cot` instead of `tan`). At `tan(π)` this caused `1/0` → `ValueError`. Delegating to `sin`/`cos` guarantees consistency.
- **`exp` — Taylor series replaced with `E ** x`.** 30-iteration Taylor loop was unnecessary; Python's `**` calls C-level `pow()`. For negative arguments, overflow guards still needed (`x < -700 → 0.0`, `x > 700 → 1.0`).
- **`sqrt_safe`** — clamps negative inputs (rounding residuals from zero eigenvalues) to 0 before square-rooting.

---

## Code structure

- **Nested functions extracted.** `jacobi`'s inner `maxind`, `update`, `rotate` moved to module-level `jacobi_maxind`, `jacobi_update`, `jacobi_rotate`. State threading via return values instead of `nonlocal`.
- **`jacobi_sort_descending` inlined into `svd`.** One caller, one use — no need for a separate function.
- **Verbose naming throughout.** `M1/M2 → left/right` in multiply checks, `e/E → eigenvalues/eigenvectors`, `ind/changed/state → largest_offdiagonal_indices/changed_flags/changed_count`, `M → matrix`, `A → working_matrix` (in Jacobi, to avoid conflict with the input `S`).
- **Naming: `montage` → `image_grid`.** "Montage" is a photography term; `image_grid` is self-explanatory.
- **Naming: `to_byte_channels` → `image_grid_to_rgb_channels`.** The old name implied something generic; the new name states input (`image_grid`) and output (`rgb_channels`) explicitly.
- **Header comments preserved.** When non-nested refactoring was applied, all original Wikipedia-pseudocode comments (`# ! init e, E, ...`, `# ! calculate c = cos phi, s = sin phi`, `# ! rotate eigenvectors`, matrix diagrams) were retained and moved to the corresponding code.

---

## What was tried and reverted

- **`jacobi_rotate` mirror writes** — added to fix suspected asymmetry, removed after determining the three rotate loops already cover all cells exactly once. Mirror writes double-wrote.
- **`half_difference` from matrix diagonal** — tried as a fix for stale eigenvalues, reverted after realizing the matrix diagonal is never updated past init (only `eigenvalues` is).
- **`matrix_matvec` columnvec-tor interface** — tried to fix the network, reverted after breaking SVD. Solution was to fix the network (flat vectors) instead of the library.
- **`ind[i] = maxind(i)` for all `i`** — removed in favor of `ind[k]`/`ind[l]` only. Full recompute is correct but 50–300× slower.
- **8-byte Gaussian extraction** — tested for full 64-bit utilization, reverted to 4-byte. Same speed cost as 4-byte (shifts dominate) for a marginal kurtosis gain (2.85 vs 2.70).
- **2-term `0xFFFF` Gaussian** — tested for 2× speedup (2 shifts instead of 4), reverted to 4-term. Triangular distribution (kurtosis 2.4) gave worse accuracy than 4-term Gaussian-like (kurtosis 2.7).

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/kochamtiramisu/SVD-python
   cd SVD-python
   python3 demo_mnist_svd.py
   ``` 
