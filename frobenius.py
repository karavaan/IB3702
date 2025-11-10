"""Illustrative Non-negative Matrix Factorization (NMF) with masked Frobenius error.

This script demonstrates the multiplicative update algorithm for NMF:
    V ≈ W @ H,  with V (m×n), W (m×r), H (r×n), and r the target rank.

Key points documented for report inclusion:
1. Data Matrix (V):
   - A 9×9 non-negative matrix with zeros denoting "unknown" / missing entries.
   - Zeros are excluded from the reconstruction error metric.
2. Initialization:
   - W and H are initialized randomly (uniform in [0,1)).
   - A fixed random seed ensures reproducible results.
3. Update Rules (Lee & Seung, 2001):
       H <- H * (Wᵀ V) / (Wᵀ W H + ε)
       W <- W * (V Hᵀ) / (W H Hᵀ + ε)
   - ε is a tiny constant (1e-10) preventing division by zero.
   - These updates maintain non-negativity provided W, H ≥ 0 initially.
4. Masked Error:
   - Standard Frobenius error: ||V - W H||_F.
   - Masked: compute only over known (non-zero) entries of V.
     Implemented by elementwise multiplying the residual with a binary mask.
5. Stopping Criterion:
   - Here we keep a fixed max_iter for simplicity; an improvement-based early
     stopping (tolerance + patience) could be added for efficiency.
6. Reporting:
   - Every 5 iterations we print W, H, and the masked error for monitoring.
"""

from __future__ import annotations

import numpy as np
import csv 

# 1. Data matrix V (zeros = unknown ratings to ignore in error computation)
V = np.array([
    [9, 9, 9, 9, 1, 1, 1, 1, 9],
    [9, 9, 9, 9, 1, 1, 1, 1, 0],
    [9, 9, 9, 9, 1, 1, 1, 1, 0],
    [9, 9, 9, 9, 1, 1, 1, 1, 0],
    [1, 1, 1, 1, 9, 9, 9, 9, 0],
    [1, 1, 1, 1, 9, 9, 9, 9, 0],
    [1, 1, 1, 1, 9, 9, 9, 9, 0],
    [1, 1, 1, 1, 9, 9, 9, 9, 0]
], dtype=float)

# 2. Target rank r (latent feature dimension)
r = 2
max_iter = 20  # Fixed iteration count (could be replaced with adaptive stopping)

# 3. Known entry mask (1 for known, 0 for unknown)
known_mask = (V != 0).astype(float)

# 4. Random initialization of W and H (reproducible)
np.random.seed(0)
m, n = V.shape
W = np.random.rand(m, r)
H = np.random.rand(r, n)

# Containers to store errors per iteration for plotting later
masked_errors: list[float] = []  # error over known (non-zero) entries only
full_errors: list[float] = []    # standard Frobenius error over all entries

# 5. Iterative multiplicative updates
for i in range(1, max_iter + 1):
   # Update H: adjust components explaining columns of V
   H *= (W.T @ V) / (W.T @ W @ H + 1e-10)
   # Update W: adjust components explaining rows of V
   W *= (V @ H.T) / (W @ H @ H.T + 1e-10)

   # Reconstruction
   V_approx = W @ H

   # Masked Frobenius error over known entries only
   residual_masked = (V - V_approx) * known_mask
   masked_error = np.linalg.norm(residual_masked, 'fro')
   masked_errors.append(masked_error)

   # Full (unmasked) Frobenius error for comparison
   residual_full = V - V_approx
   full_error = np.linalg.norm(residual_full, 'fro')
   full_errors.append(full_error)

   # Print lightweight CSV-style line including both errors
   print(f"iter={i},masked_error={masked_error:.6f},full_error={full_error:.6f}")

   # Periodic reporting for the log / report
   if i % 5 == 0 or i == 1:
      print(f"Iteration {i}")
      print("W:\n", np.array2string(W, precision=3, suppress_small=True, floatmode='fixed'))
      print("H:\n", np.array2string(H, precision=3, suppress_small=True, floatmode='fixed'))
      print("Masked Frobenius error (known entries):", round(masked_error, 6), "\n")

# 6. Final approximation and error summary
print("Final V_approx:\n", np.array2string(V_approx, precision=3, suppress_small=True, floatmode='fixed'))
final_masked_error = np.linalg.norm((V - V_approx) * known_mask, 'fro')
final_full_error = np.linalg.norm(V - V_approx, 'fro')
print("Final masked error:", round(final_masked_error, 6))
print("Final full error:", round(final_full_error, 6))

# Write error trace to a CSV file for plotting externally (e.g., in pandas, Excel, matplotlib)
with open("nmf_errors.csv", "w", newline="") as f:
   writer = csv.writer(f)
   writer.writerow(["iteration", "masked_error", "full_error"])
   for idx, (m_err, f_err) in enumerate(zip(masked_errors, full_errors), start=1):
      writer.writerow([idx, m_err, f_err])
print("Saved per-iteration masked and full errors to nmf_errors.csv")